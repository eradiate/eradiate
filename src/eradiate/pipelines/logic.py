"""
Basic components of post-processing pipeline assembly.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pint
import pinttrs
import xarray as xr
from pinttrs.util import always_iterable

from .._mode import Mode
from ..exceptions import UnsupportedModeError
from ..kernel import bitmap_to_dataarray
from ..quad import Quad
from ..scenes.illumination import (
    AbstractDirectionalIllumination,
    ConstantIllumination,
    Illumination,
    IsotropicPatchIllumination,
)
from ..scenes.spectra import Spectrum
from ..spectral import BandSRF, SpectralResponseFunction
from ..spectral._spp import spectral_response_weights
from ..spectral.grid import SpectralGrid
from ..units import symbol
from ..units import unit_context_config as ucc
from ..units import unit_context_kernel as uck
from ..units import unit_registry as ureg


def _spectral_dims(mode: Mode | str) -> tuple[tuple[str, dict], ...]:
    """
    Return spectral dimension names and associated metadata depending on the
    passed mode.
    """
    # Note: This is a callable because of dynamic unit symbol evaluation
    w = (
        "w",
        {
            "standard_name": "radiation_wavelength",
            "long_name": "wavelength",
            "units": symbol(ucc.get("wavelength")),
        },
    )
    g = (
        "g",
        {
            "standard_name": "g",
            "long_name": "g",
            "units": symbol(ucc.get("dimensionless")),
        },
    )
    if mode == "mono" or (isinstance(mode, Mode) and mode.is_mono):
        return (w,)
    elif mode == "ckd" or (isinstance(mode, Mode) and mode.is_ckd):
        return w, g
    else:
        raise UnsupportedModeError(supported=["mono", "ckd"])


def aggregate_ckd_quad(
    mode_id: str,
    raw_data: xr.DataArray,
    spectral_grid: SpectralGrid,
    ckd_quads: list[Quad],
    is_variance: bool,
) -> xr.DataArray:
    """
    Compute CKD quadrature.

    In CKD modes, this pipeline step aggregates spectral data and
    evaluates the selected quadrature rule. The following updates to the input
    data are expected:

    * the ``g`` dimension is dropped;
    * a ``bin_wmin`` (resp. ``bin_wmax``) coordinate is created and contains the
      lower (resp. upper) spectral bound of each bin;
    * the dataset is reordered by ascending ``w`` values.

    Parameters
    ----------
    mode_id : str
        Eradiate mode for which this pipeline step is configured. If set to
        "ckd", CKD quadrature computation is performed; otherwise, it is a
        no-op.

    raw_data : DataArray
        A data array holding raw bitmap data indexed against pixel indices.

    spectral_grid : .CKDSpectralGrid
        Spectral set for which the CKD quadrature is computed.

    ckd_quads : list of .Quad
        List of quadrature rules matching the spectral bins held by
        ``spectral_grid``.

    is_variance : bool
        Flag that specifies whether the raw_data is a variance value.

    Returns
    -------
    DataArray
        A data array indexed against spectral coordinates associated with each
        spectral bin.

    Notes
    -----
    * In non-CKD modes, this step is a no-op.
    * During pipeline assembly, this node expands as a single node named
      ``<var>``.
    """
    mode = Mode.new(mode_id)
    result_name = raw_data.name.removesuffix("_raw")

    if not mode.is_ckd:
        return raw_data.rename(result_name)

    for dim in ["w", "g"]:
        if dim not in raw_data.dims:
            raise ValueError(
                f"CKD quadrature computation requires dimension {dim}, missing "
                "from input data"
            )

    # -- Collect wavelengths associated with each bin
    wavelength_units = ucc.get("wavelength")
    bin_wmins = spectral_grid.wmins.m_as(wavelength_units)
    bin_wmaxs = spectral_grid.wmaxs.m_as(wavelength_units)

    # -- Proceed with actual storage initialization
    result = xr.full_like(raw_data, np.nan).isel(g=0, drop=True)

    # For each bin, compute the quadrature for all pixels at once
    for w, quad in zip(spectral_grid.wcenters, ckd_quads):
        # g leads; other dimensions keep their order in raw_data, as in result
        values_at_nodes = raw_data.sel(w=w).transpose("g", ...).values
        weights = 0.5 * quad.weights  # Scaling from [-1, 1] to g in [0, 1]
        if is_variance:
            weights = weights**2
        result.loc[{"w": w}] = np.tensordot(weights, values_at_nodes, axes=(0, 0))

    if is_variance:  # At the moment, we do not populate metadata for variance
        result.attrs.clear()
    else:
        result.attrs = raw_data.attrs.copy()
    result.name = result_name

    # Add spectral coordinates
    result = result.assign_coords(
        {
            "bin_wmin": (
                "w",
                bin_wmins,
                {
                    "standard_name": "bin_wmin",
                    "long_name": "spectral bin lower bound",
                    "units": symbol(wavelength_units),
                },
            ),
            "bin_wmax": (
                "w",
                bin_wmaxs,
                {
                    "standard_name": "bin_wmax",
                    "long_name": "spectral bin upper bound",
                    "units": symbol(wavelength_units),
                },
            ),
        }
    )

    # Reorder by ascending "w"
    result = result.sortby("w")

    return result


def apply_spectral_response(
    spectral_data: xr.DataArray,
    srf: SpectralResponseFunction,
    is_variance: bool = False,
) -> xr.DataArray:
    """
    Apply SRF weighting (a.k.a. convolution) to spectral data and turn it into
    a band aggregate.

    Parameters
    ----------
    spectral_data : DataArray
        Spectral data to process.

    srf : SpectralResponseFunction
        Spectral response function to apply.

    is_variance : bool, default: False
        Flag that specifies whether `spectral_data` holds variance values. If
        ``True``, the weights are squared, which propagates the variance
        through the SRF weighting instead of averaging it. Per-bin estimates
        are assumed to be uncorrelated, which holds for the independent Monte
        Carlo estimates the pipeline produces. A NaN (undefined) per-bin
        variance with a nonzero weight makes the result NaN.

    Returns
    -------
    DataArray or None
        A data array where the spectral dimension is removed after applying
        SRF weighting, or ``None`` if the SRF is a :class:`.DeltaSRF`.
    """
    weights = spectral_response_weights(spectral_data, srf)

    # Initialize storage (we want to keep all coordinate variables)
    result = xr.full_like(spectral_data, np.nan).isel(w=0, drop=True)

    # Apply SRF to variable and store result
    # Variance: do not skip NaN, an undefined per-bin variance would otherwise
    # silently bias the band variance low
    band_values = (spectral_data * (weights**2 if is_variance else weights)).sum(
        "w", skipna=False if is_variance else None
    )
    result.values = band_values.transpose(*result.dims).values

    if isinstance(srf, BandSRF):
        # Add SRF central wavelength as a scalar coordinate
        w_srf = srf.central_wavelength()
        result = result.assign_coords(
            {
                "w_srf": (
                    [],
                    w_srf.m,
                    {
                        "standard_name": "central_wavelength",
                        "long_name": "SRF central wavelength",
                        "units": symbol(w_srf.u),
                        "comment": "Relevant only for SRF-weighted variables",
                    },
                )
            }
        )

    try:
        name = (
            spectral_data.name.removesuffix("_var") + "_srf_var"
            if is_variance
            else spectral_data.name + "_srf"
        )
    except (AttributeError, TypeError) as e:
        raise TypeError("expected a DataArray with a name") from e

    # Apply metadata (as in aggregate_ckd_quad, variances carry none)
    if is_variance:
        attrs = {}
    else:
        attrs = spectral_data.attrs.copy()
        if "standard_name" in attrs:
            attrs["standard_name"] += "_srf"
        if "long_name" in attrs:
            attrs["long_name"] += " (SRF-weighted)"

    result.attrs = attrs
    result.name = name

    return result


def compute_albedo(
    radiosity_data: xr.DataArray, irradiance_data: xr.DataArray
) -> xr.DataArray:
    """
    Compute the bi-hemispherical reflectance (a.k.a surface albedo) from
    radiosity and irradiance records.

    Parameters
    ----------
    radiosity_data : DataArray
        Radiosity record.

    irradiance_data : DataArray
        Irradiance record.

    Returns
    -------
    dict
        A dictionary with the following content:

        ``albedo`` : :class:`xarray.DataArray`
            An albedo data array.
    """

    # We assume that all quantities are stored in kernel units
    result = radiosity_data / irradiance_data
    result.name = "albedo"
    result.attrs = {
        "standard_name": "albedo",
        "long_name": "surface albedo",
        "units": "",
    }

    return result


def compute_bidirectional_reflectance(
    radiance_data: xr.DataArray, irradiance_data: xr.DataArray, calculate_stokes: bool
) -> dict[str, xr.DataArray]:
    """
    Compute the spectral bidirectional reflectance distribution function
    (BRDF) and bidirectional reflectance factor (BRF) from radiance and
    irradiance records.

    Parameters
    ----------
    radiance_data : DataArray
        Radiance record.

    irradiance_data : DataArray
        Irradiance record.

    calculate_stokes : bool
        Specifies whether the radiance is a Stokes vector

    Returns
    -------
    dict
        A dictionary with the following content:

        ``brdf`` : :class:`xarray.DataArray`
            A BRDF data array.
        ``brf`` : :class:`xarray.DataArray`
            A BRF data array.

    Notes
    -----
    This function is expanded to ``brdf`` and ``brf`` nodes during pipeline
    assembly.
    """
    # We assume that all quantities are stored in kernel units

    radiance = radiance_data
    if calculate_stokes:
        radiance = radiance_data.sel(stokes="I")

    brdf_data = radiance / irradiance_data
    brdf_data.attrs = {
        "standard_name": "brdf",
        "long_name": "bi-directional reflection distribution function",
        "units": symbol("1/sr"),
    }
    brdf_data.name = "brdf"

    brf_data = brdf_data * np.pi
    brf_data.attrs = {
        "standard_name": "brf",
        "long_name": "bi-directional reflectance factor",
        "units": symbol("dimensionless"),
    }
    brf_data.name = "brf"

    return {"brdf": brdf_data, "brf": brf_data}


def extract_irradiance(
    mode_id: str, illumination: Illumination, spectral_grid: SpectralGrid
) -> dict:
    """
    Derive an irradiance dataset from the irradiance spectrum of an illuminant,
    as well as solar angles.

    Parameters
    ----------
    mode_id : str
        Eradiate mode for which this pipeline step is to be configured.

    illumination : Illumination
        The illuminant whose irradiance is to be evaluated.

    spectral_grid : .SpectralGrid
        Spectral grid driving the simulation.

    Returns
    -------
    dict
        A dictionary with the following content:

        ``irradiance`` : :class:`xarray.DataArray`
          A spectral irradiance data array compatible with processed spectral
          radiance records and suitable for deriving BRDF data.
        ``solar_angles`` : :class:`xarray.Dataset` or ``None``
          If relevant, a dataset holding solar angles.

    Notes
    -----
    This function is expanded into ``irradiance`` and ``solar_angles`` nodes
    during pipeline assembly.
    """
    mode = Mode.new(mode_id)
    k_irradiance_units = uck.get("irradiance")
    wavelengths = spectral_grid.wavelengths
    wavelength_metadata = _spectral_dims("mono")[0][1]
    wavelength_units = wavelength_metadata["units"]

    def eval_illumination_spectrum(
        field_name: str, k_units: pint.Unit
    ) -> pint.Quantity:
        # Local helper function to evaluate the illumination spectrum

        spectrum: Spectrum = getattr(illumination, field_name)

        if mode.is_mono:
            return spectrum.eval_mono(wavelengths).m_as(k_units)

        elif mode.is_ckd:
            # Note: We pass here None to the g parameter because irradiance
            # spectrum data never have a g coordinate: the g parameter is simply
            # ignored.
            result = spectrum.eval_ckd(w=wavelengths, g=None).m_as(k_units)

            # Reorder data by ascending wavelengths
            indices = wavelengths.argsort()

            return result[indices]

        else:
            raise UnsupportedModeError(supported=["mono", "ckd"])

    # Now, proceed with actual spectrum evaluation
    solar_angles = None

    # Define spectral coordinates
    spectral_coords = {
        "w": ("w", wavelengths.m_as(wavelength_units), wavelength_metadata)
    }

    if mode.is_ckd:
        bin_wmins = spectral_grid.wmins.m_as(wavelength_units)
        bin_wmaxs = spectral_grid.wmaxs.m_as(wavelength_units)
        spectral_coords.update(
            {
                "bin_wmin": (
                    "w",
                    bin_wmins,
                    {
                        "standard_name": "bin_wmin",
                        "long_name": "spectral bin lower bound",
                        "units": symbol(wavelength_units),
                    },
                ),
                "bin_wmax": (
                    "w",
                    bin_wmaxs,
                    {
                        "standard_name": "bin_wmax",
                        "long_name": "spectral bin upper bound",
                        "units": symbol(wavelength_units),
                    },
                ),
            }
        )

    if isinstance(illumination, AbstractDirectionalIllumination):
        # Collect illumination angular data
        saa = illumination.azimuth.m_as(ureg.deg)
        sza = illumination.zenith.m_as(ureg.deg)
        cos_sza = np.cos(np.deg2rad(sza))

        # Package solar angles into a dataset
        solar_angles = xr.Dataset(
            {
                "sza": (
                    "sza",
                    [sza],
                    {
                        "standard_name": "solar_zenith_angle",
                        "long_name": "solar zenith angle",
                        "units": symbol("deg"),
                    },
                ),
                "saa": (
                    "saa",
                    [saa],
                    {
                        "standard_name": "solar_azimuth_angle",
                        "long_name": "solar azimuth angle",
                        "units": symbol("deg"),
                    },
                ),
            }
        )

        # Collect illumination spectral data
        irradiances = eval_illumination_spectrum("irradiance", k_irradiance_units)

        # Create irradiance variable
        irradiance = xr.DataArray(
            data=(irradiances * cos_sza).reshape((1, 1, len(irradiances))),
            dims=("sza", "saa", "w"),
            coords={
                "sza": solar_angles["sza"],
                "saa": solar_angles["saa"],
                **spectral_coords,
            },
            name="irradiance",
        )

    elif isinstance(illumination, (ConstantIllumination, IsotropicPatchIllumination)):
        # Collect illumination spectral data: Lambertian emitters, the
        # horizontal irradiance is pi times the radiance
        k_radiance_units = uck.get("radiance")
        radiances = eval_illumination_spectrum("radiance", k_radiance_units)

        # Create irradiance variable
        irradiance = xr.DataArray(
            data=np.pi * radiances.reshape((len(radiances),)),
            dims=("w",),
            coords=spectral_coords,
            name="irradiance",
        )

    else:
        raise TypeError(
            "field 'illumination' must be one of "
            "(DirectionalIllumination, ConstantIllumination, "
            "IsotropicPatchIllumination), got a "
            f"{illumination.__class__.__name__}"
        )

    irradiance.attrs = {
        "standard_name": "horizontal_solar_irradiance_per_unit_wavelength",
        "long_name": "horizontal spectral irradiance",
        "units": symbol(k_irradiance_units),
    }

    return {"irradiance": irradiance, "solar_angles": solar_angles}


def _stack_spectral(
    keys: list[tuple],
    arrays: list,
    spectral_dims: list[str],
    template: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Stack per-spectral-index arrays along spectral dimensions.

    The spectral grid is the outer product of the sorted unique coordinate
    values in each spectral dimension. Grid points without data are filled
    with NaN, promoting the data type to floating point if needed. This
    reproduces the output of :func:`xarray.combine_by_coords`, which is much
    slower when there are many spectral indexes.

    Parameters
    ----------
    keys : list of tuple
        Spectral coordinates of each array, in the order of ``spectral_dims``.

    arrays : list of array-like
        Arrays to stack, all with the same shape.

    spectral_dims : list of str
        Names of the spectral dimensions.

    template : DataArray, optional
        A data array holding the dimensions, coordinates and attributes of the
        stacked arrays. If unset, stacked arrays are scalars.

    Returns
    -------
    DataArray
    """
    spectral_coords = [np.unique(c) for c in zip(*keys)]
    shape = tuple(len(c) for c in spectral_coords)
    positions = tuple(
        np.searchsorted(c, k) for c, k in zip(spectral_coords, zip(*keys))
    )
    values = np.stack(arrays)

    if len(keys) == np.prod(shape):
        data = np.empty(shape + values.shape[1:], dtype=values.dtype)
    else:
        dtype = np.result_type(values.dtype, np.float16)
        data = np.full(shape + values.shape[1:], np.nan, dtype=dtype)
    data[positions] = values

    coords = dict(zip(spectral_dims, spectral_coords))
    if template is None:
        return xr.DataArray(data, dims=spectral_dims, coords=coords)
    else:
        return xr.DataArray(
            data,
            dims=[*spectral_dims, *template.dims],
            coords={**coords, **template.coords},
            attrs=template.attrs,
        )


def gather_bitmaps(
    mode_id: str,
    var_name: str,
    var_metadata: dict,
    gather_variance: bool,
    calculate_stokes: bool,
    bitmaps: dict,
    viewing_angles: xr.Dataset,
    solar_angles: xr.Dataset,
    lpe_names: list[str] = (),
) -> dict:
    """
    Gather a collection of Mitsuba bitmaps into xarray data arrays.

    Parameters
    ----------
    mode_id : str
        Eradiate mode from which this pipeline step is configured.

    var_name : str
        Name of the processed physical variable.

    var_metadata : dict
        A metadata dictionary to be attached to the data array holding the
        processed physical variable.

    calculate_stokes : bool
        Flag that specifies whether the variable is calculated as a Stokes
        vector or not.

    gather_variance : bool
        Flag that specifies whether second moment bitmaps (for variance
        computation) should be gathered as well.

    bitmaps : dict
        A dictionary mapping spectral loop indexes to the corresponding bitmap.
        Dictionary structure is as follows:

        .. code::

           {
               <loop_index_0>: {
                   "bitmap": <bitmap_0>,
                   "spp": <sample_count_0>,
               },
               <loop_index_1>: {
                   "bitmap": <bitmap_1>,
                   "spp": <sample_count_1>,
               },
               ...
           }

    viewing_angles : Dataset, optional
        A dataset holding the viewing angles associated with each pixel in the
        processed bitmaps.

    solar_angles : Dataset, optional
        A dataset holding the solar angles associated with the processed
        observation data.

    lpe_names : list of str, optional
        Names of the LPE bitmaps ("lpe" and "lpe_m2" entries). If set, output
        includes ``<var_name>_lpe_raw`` (and corresponding m2).

    Returns
    -------
    data_vars : dict[str, DataArray]
        A dictionary mapping data variable names to a corresponding data array.
        These can easily be aggregated into an xarray dataset, or scattered
        around other nodes of the post-processing pipeline.
    """
    mode = Mode.new(mode_id)

    # Set up spectral dimensions
    spectral_dims = []
    spectral_dim_metadata = {}

    for y in _spectral_dims(mode):
        if isinstance(y, str):
            spectral_dims.append(y)
            spectral_dim_metadata[y] = {}
        else:
            spectral_dims.append(y[0])
            spectral_dim_metadata[y[0]] = y[1]

    # Collect bitmap contents for all spectral indexes. Only the first bitmap
    # of each variable is converted to a data array, which serves as a template
    # for the dimensions and coordinates of the others.
    spectral_keys = [tuple(always_iterable(k)) for k in bitmaps]
    result_dicts = list(bitmaps.values())
    stokes_coords = {"stokes": ["I", "Q", "U", "V"]}

    def read(bmp, template):
        return np.reshape(np.array(bmp, dtype=template.dtype), template.shape)

    def stack_lpe(key):
        template = bitmap_to_dataarray(result_dicts[0][key][lpe_names[0]])
        arrays = [
            np.stack([read(d[key][name], template) for name in lpe_names])
            for d in result_dicts
        ]
        template = template.expand_dims({"lpe": lpe_names})
        return _stack_spectral(spectral_keys, arrays, spectral_dims, template)

    # Main variable
    if not calculate_stokes:
        template = bitmap_to_dataarray(result_dicts[0]["bitmap"])
        arrays = [read(d["bitmap"], template) for d in result_dicts]
    else:
        components = stokes_coords["stokes"]
        template = xr.concat(
            [bitmap_to_dataarray(result_dicts[0][c]) for c in components], "stokes"
        ).assign_coords(stokes_coords)
        pixel_template = template.isel(stokes=0)
        arrays = [
            np.stack([read(d[c], pixel_template) for c in components])
            for d in result_dicts
        ]

    result = {
        "spp": _stack_spectral(
            spectral_keys, [d["spp"] for d in result_dicts], spectral_dims
        ),
        "weights_raw": None,
        f"{var_name}_raw": _stack_spectral(
            spectral_keys, arrays, spectral_dims, template
        ),
        f"{var_name}_m2_raw": None,
    }

    # Second moment
    if gather_variance:
        template = bitmap_to_dataarray(result_dicts[0]["m2"])
        arrays = [read(d["m2"], template) for d in result_dicts]
        if calculate_stokes:
            # The second moment is broadcast along the Stokes dimension
            template = template.expand_dims(stokes_coords)
            arrays = [np.broadcast_to(x, template.shape) for x in arrays]
        result[f"{var_name}_m2_raw"] = _stack_spectral(
            spectral_keys, arrays, spectral_dims, template
        )

    keys = [f"{var_name}_raw"]
    if gather_variance:
        keys.append(f"{var_name}_m2_raw")

    # Light path expressions
    if lpe_names:
        result[f"{var_name}_lpe_raw"] = stack_lpe("lpe")
        keys.append(f"{var_name}_lpe_raw")
        if gather_variance:
            result[f"{var_name}_lpe_m2_raw"] = stack_lpe("lpe_m2")
            keys.append(f"{var_name}_lpe_m2_raw")

    for key in keys:
        # Add viewing angle coordinates to main data array
        if viewing_angles is not None:
            result[key] = result[key].assign_coords(viewing_angles)

        # Add solar angle coordinate to main data array
        if solar_angles is not None:
            result[key] = result[key].expand_dims(
                {k: solar_angles[k].values for k in ["sza", "saa"]}, axis=(-1, -2)
            )

    # Drop "channel" dimension when using a monochromatic Mitsuba variant
    if mode.check(mi_color_mode="mono"):
        for k, v in result.items():
            if v is not None and "channel" in v.dims:
                result[k] = v.squeeze("channel", drop=True)

    # Apply spectral metadata
    for da in result.values():
        if da is not None:
            for spectral_dim in spectral_dims:
                da[spectral_dim].attrs = spectral_dim_metadata[spectral_dim]

    # Update name of all variables
    for name, da in result.items():
        if da is not None:
            da.name = name

    # Apply metadata to data variables
    result[f"{var_name}_raw"].attrs.update(var_metadata)
    if lpe_names:
        result[f"{var_name}_lpe_raw"].attrs.update(var_metadata)

    return result


def gather_tensors(
    mode_id: str,
    var_name: str,
    var_metadata: dict,
    tensors: dict,
    tensor_to_dataarray: dict | Callable[[np.ndarray], xr.DataArray] | None,
    solar_angles: xr.Dataset,
) -> dict:
    """
    Gather a collection of accumulator results into xarray data arrays.

    Parameters
    ----------
    mode_id : str
        Eradiate mode from which this pipeline step is configured.

    var_name : str
        Name of the processed physical variable.

    var_metadata : dict
        A metadata dictionary to be attached to the data array holding the
        processed physical variable.

    tensors : dict
        A dictionary mapping spectral loop indexes to the corresponding data.
        Dictionary structure is as follows:

        .. code::

           {
               <loop_index_0>: {"data": <array_0>, "spp": <sample_count_0>},
               <loop_index_1>: {"data": <array_1>, "spp": <sample_count_1>},
               ...
           }

    tensor_to_dataarray : dict or callable or None
        Coordinates used to convert a Numpy array to a data array, or function
        performing that conversion.

    solar_angles : Dataset, optional
        A dataset holding the solar angles associated with the processed
        observation data.

    Returns
    -------
    data_vars : dict[str, DataArray]
        A dictionary mapping data variable names to a corresponding data array.
        These can easily be aggregated into an xarray dataset, or scattered
        around other nodes of the post-processing pipeline.
    """
    mode = Mode.new(mode_id)

    # Set up spectral dimensions
    spectral_dims = []
    spectral_dim_metadata = {}

    for y in _spectral_dims(mode):
        if isinstance(y, str):
            spectral_dims.append(y)
            spectral_dim_metadata[y] = {}
        else:
            spectral_dims.append(y[0])
            spectral_dim_metadata[y[0]] = y[1]

    # Loop on spectral indexes and collect all bitmap contents in data arrays
    sensor_data = {
        "spp": [],
        f"{var_name}_raw": [],
    }

    for spectral_index_hashable, result_dict in tensors.items():
        spectral_index = spectral_index_hashable

        # Set spectral coordinates
        all_coords = {
            spectral_dim: [spectral_coord]
            for spectral_dim, spectral_coord in zip(
                spectral_dims, always_iterable(spectral_index)
            )
        }
        spp = result_dict["spp"]

        # Package spp in a data array
        all_dims = list(all_coords.keys())
        spp_shape = [1 for _ in all_dims]
        sensor_data["spp"].append(
            xr.DataArray(np.reshape(spp, spp_shape), coords=all_coords)
        )

        name = "data"
        if isinstance(tensor_to_dataarray, dict) or tensor_to_dataarray is None:
            sensor_data[f"{var_name}_raw"].append(
                xr.DataArray(result_dict[name], coords=tensor_to_dataarray).expand_dims(
                    dim=all_coords
                )
            )
        elif isinstance(tensor_to_dataarray, Callable):
            sensor_data[f"{var_name}_raw"].append(
                tensor_to_dataarray(result_dict[name]).expand_dims(dim=all_coords)
            )
        else:
            raise ValueError(
                "`tensor_to_dataarray` should either be a `Dict`, `Callable` or `None`"
            )

    # Combine all the data
    result = {k: xr.combine_by_coords(v) if v else None for k, v in sensor_data.items()}
    keys = [f"{var_name}_raw"]

    for key in keys:
        # Add solar angle coordinate to main data array
        if solar_angles is not None:
            result[key] = result[key].expand_dims(
                {k: solar_angles[k].values for k in ["sza", "saa"]}, axis=(-1, -2)
            )

    # Drop "channel" dimension when using a monochromatic Mitsuba variant
    if mode.check(mi_color_mode="mono"):
        for k, v in result.items():
            if v is not None and "channel" in v.dims:
                result[k] = v.squeeze("channel", drop=True)

    # Apply spectral metadata
    for da in result.values():
        if da is not None:
            for spectral_dim in spectral_dims:
                da[spectral_dim].attrs = spectral_dim_metadata[spectral_dim]

    # Update name of all variables
    for name, da in result.items():
        if da is not None:
            da.name = name

    # Apply metadata to data variables
    result[f"{var_name}_raw"].attrs.update(var_metadata)
    return result


def radiosity(sector_radiosity: xr.DataArray) -> xr.DataArray:
    """
    Aggregate sector radiosity into a full-hemisphere radiosity dataset.

    Parameters
    ----------
    sector_radiosity : DataArray
        Radiosity values for the hemisphere sector corresponding to each film
        pixel. This quantity is expressed in spectral flux units
        (typically W/m²/nm) and, when summed over the entire film, aggregates
        into a spectral radiosity (W/m²/nm).

    Returns
    -------
    DataArray
        A global radiosity record, with no film pixel / viewing angle indexing
        left.
    """
    result = sector_radiosity.sum(dim=("x_index", "y_index"))
    result.attrs = {
        "standard_name": "toa_outgoing_flux_density_per_unit_wavelength",
        "long_name": "top-of-atmosphere outgoing spectral flux density",
        "units": symbol(uck.get("irradiance")),
    }

    return result


def spectral_response(srf: SpectralResponseFunction) -> xr.DataArray:
    """
    Evaluate a spectral response function as a data array.

    Parameters
    ----------
    srf : Spectrum
        The spectral function to be evaluated.

    Returns
    -------
    DataArray
        A data array mapping SRF values against the wavelength. To avoid
        confusion with the spectral coordinate, the wavelength dimension is here
        named ``srf_w``.
    """
    # Evaluate SRF
    w_units = ucc.get("wavelength")

    if isinstance(srf, BandSRF):
        srf_w = srf.wavelengths
        srf_values = pinttrs.util.ensure_units(
            srf.values, default_units=ureg.dimensionless
        )

    else:
        raise TypeError(f"unsupported SRF type '{srf.__class__.__name__}'")

    result = xr.DataArray(
        data=srf_values.m,
        dims=("srf_w",),
        coords={
            "srf_w": (
                "srf_w",
                srf_w.m_as(w_units),
                {
                    "standard_name": "radiation_wavelength",
                    "long_name": "wavelength",
                    "units": symbol(w_units),
                },
            )
        },
        attrs={
            "standard_name": "spectral_response_function",
            "long_name": "spectral response function",
            "units": "",
        },
    )

    return result


def viewing_angles(angles: np.ndarray) -> xr.Dataset:
    """
    Collect viewing angles associated with each film pixel from the measure, if
    relevant.

    Parameters
    ----------
    angles : ndarray
        An array with shape (m, n, 2) containing the processed measure's viewing
        angles in degree. Typically obtained by calling
        :meth:`.DistantMeasure.viewing_angles`.

    Returns
    -------
    Dataset
        An xarray dataset holding viewing angle values indexed by film
        coordinates.
    """
    theta = angles[:, :, 0]
    phi = angles[:, :, 1]

    return xr.Dataset(
        {
            "vza": xr.DataArray(
                theta,
                coords={
                    "x_index": list(range(theta.shape[0])),
                    "y_index": list(range(theta.shape[1])),
                },
                dims=("x_index", "y_index"),
                attrs={
                    "standard_name": "viewing_zenith_angle",
                    "long_name": "viewing zenith angle",
                    "units": symbol("deg"),
                },
            ),
            "vaa": xr.DataArray(
                phi,
                coords={
                    "x_index": list(range(phi.shape[0])),
                    "y_index": list(range(phi.shape[1])),
                },
                dims=("x_index", "y_index"),
                attrs={
                    "standard_name": "viewing_azimuth_angle",
                    "long_name": "viewing azimuth angle",
                    "units": symbol("deg"),
                },
            ),
        }
    )


def valid_mask(valid: np.ndarray) -> xr.DataArray:
    """
    Index a measure's valid-pixel mask by film coordinates.

    Parameters
    ----------
    valid : ndarray
        A boolean (height, width) array, ``True`` where the pixel images a
        direction. Typically obtained from
        :attr:`.FisheyeCameraMeasure.valid_mask`, which reports it in bitmap
        layout so that it overlays the processed variable without transposing.

    Returns
    -------
    DataArray
        A boolean array indexed by film coordinates, ``True`` where the pixel
        images a direction.
    """
    return xr.DataArray(
        valid,
        coords={
            "y_index": np.arange(valid.shape[0]),
            "x_index": np.arange(valid.shape[1]),
        },
        dims=("y_index", "x_index"),
        attrs={"long_name": "valid pixel mask"},
    )


def moment2_to_variance(
    expectation: xr.DataArray,
    m2: xr.DataArray,
    spp: xr.DataArray,
    calculate_stokes: bool,
) -> xr.DataArray:
    r"""
    Calculate the variance (central 2nd moment) from the raw 2nd moment and
    expected value.

    Parameters
    ----------
    expectation : DataArray
        The data expected value. For Monte Carlo integration, this is the output
        of the estimator.

    m2 : DataArray
        The data's raw 2nd moment.

    spp : DataArray
        The number of samples per pixels used during the Monte Carlo integration.

    calculate_stokes : bool
        Specifies whether the expectation is a Stokes vector.

    Returns
    -------
    DataArray
        The variance (central 2nd moment) of the data. The DataArray has the
        same shape as the expectation or m2.

    Raises
    ------
    RuntimeError
        If the ``expectation`` and ``m2`` arrays have different dimensions (we
        don't want unexpected broadcasting to happen).

    Notes
    -----
    This function calculates the variance of the Monte Carlo estimate (the
    sample mean), *i.e.* the unbiased per-sample variance estimate
    :math:`\frac{n}{n-1} (m_2 - E^2)` divided by the sample count :math:`n`,
    which simplifies to :math:`(m_2 - E^2) / (n - 1)`. The variance is
    undefined (NaN) where fewer than 2 samples were taken, and a
    :class:`UserWarning` is emitted if this happens (see
    :attr:`.Measure.spp_min`).
    """

    dims_m2 = set(m2.dims)
    dims_expectation = set(expectation.dims)
    if dims_m2 != dims_expectation:
        raise ValueError(
            "expectation and m2 must have the same dimensions, got "
            f"{expectation.dims = } and {m2.dims = }"
        )

    # NaN spp (missing spectral entries) compares False and is not counted
    n_single = int((spp < 2).sum())
    if n_single:
        warnings.warn(
            f"{n_single} spectral loop iteration(s) rendered with a single "
            "sample: their variance is undefined (NaN), and so are SRF-weighted "
            "variances including them. Set Measure.spp_min >= 2 or increase "
            "Measure.spp.",
            UserWarning,
            stacklevel=2,
        )

    # Clamp at zero: when the per-sample variance is (close to) zero,
    # cancellation in m2 - E² leaves a round-off residual of either sign
    variance = (m2 - expectation * expectation).clip(min=0.0) / (spp - 1).where(spp > 1)
    variance.name = m2.name.replace("m2", "var")
    return variance


def degree_of_linear_polarization(stokes_vec: xr.DataArray):
    """
    Calculate the degree of linear polarization from a Stokes vector.

    Parameters
    ----------
    stokes_vec : DataArray
        The data's Stokes vector ([I,Q,U,V]).

    Returns
    -------
    DataArray
        Degree of linear polarization (:math:`\\sqrt{Q^2+U^2}/I`).
    """
    return np.sqrt(
        stokes_vec.sel(stokes="Q") ** 2 + stokes_vec.sel(stokes="U") ** 2
    ) / stokes_vec.sel(stokes="I")
