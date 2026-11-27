from __future__ import annotations

from abc import ABC, abstractmethod
from functools import singledispatchmethod
from typing import Any, Literal

import attrs
import numpy as np
import pint
import scipy.interpolate
import xarray as xr

import eradiate

from ..attrs import define, documented
from ..grid import CartesianGrid, SpatialGrid
from ..spectral.index import CKDSpectralIndex, MonoSpectralIndex, SpectralIndex
from ..units import to_quantity
from ..units import unit_registry as ureg
from ..util.misc import get_utcnow


@ureg.wraps(
    ret=None, args=("nm", "km", "km", "km^-1", "km^-1", "km^-1", ""), strict=False
)
def make_dataset(
    wavelength: pint.Quantity | float,
    z_level: pint.Quantity | float,
    z_layer: pint.Quantity | float | None = None,
    sigma_a: pint.Quantity | float | None = None,
    sigma_s: pint.Quantity | float | None = None,
    sigma_t: pint.Quantity | float | None = None,
    albedo: pint.Quantity | float | None = None,
) -> xr.Dataset:
    """
    Makes an atmospheric radiative properties data set.

    Parameters
    ----------
    wavelength : float
        Wavelength [nm].

    z_level : array
        Level altitudes [km].

    z_layer : array
        Layer altitudes [km].

        If ``None``, the layer altitudes are computed automatically, so that
        they are halfway between the adjacent altitude levels.

    sigma_a : array
        Absorption coefficient values [km^-1].

    sigma_s : array
        Scattering coefficient values [km^-1].

    sigma_t : array
        Extinction coefficient values [km^-1].

    albedo : array
        Albedo values [/].

    Returns
    -------
    Dataset
        Atmosphere radiative properties data set.
    """
    if z_layer is None:
        z_layer = 0.5 * (z_level[1:] + z_level[:-1])

    if sigma_a is not None and sigma_s is not None:
        sigma_t = sigma_a + sigma_s
        albedo = np.divide(
            sigma_s, sigma_t, where=sigma_t != 0.0, out=np.zeros_like(sigma_s)
        )
    elif sigma_t is not None and albedo is not None:
        sigma_s = albedo * sigma_t
        sigma_a = sigma_t - sigma_s
    else:
        raise ValueError(
            "You must provide either one of the two pairs of arguments "
            "('sigma_a', 'sigma_s') or ('sigma_t', 'albedo')."
        )

    # sigma_a/sigma_s/sigma_t/albedo are shaped either (z_layer,) or, for a
    # 3D atmosphere, (x, y, z_layer)
    horizontal_shape = np.shape(sigma_a)[:-1]
    dims = ("w",) + (("x", "y") if horizontal_shape else ()) + ("z_layer",)
    shape = (1, *horizontal_shape, z_layer.size)

    coords = {
        "z_level": (
            "z_level",
            z_level,
            {
                "standard_name": "level_altitude",
                "units": "km",
                "long_name": "level altitude",
            },
        ),
        "z_layer": (
            "z_layer",
            z_layer,
            {
                "standard_name": "layer_altitude",
                "units": "km",
                "long_name": "layer altitude",
            },
        ),
        "w": (
            "w",
            [wavelength],
            {
                "standard_name": "radiation_wavelength",
                "units": "nm",
                "long_name": "wavelength",
            },
        ),
    }
    if horizontal_shape:
        coords["x"] = ("x", np.arange(horizontal_shape[0]))
        coords["y"] = ("y", np.arange(horizontal_shape[1]))

    return xr.Dataset(
        data_vars={
            "sigma_a": (
                dims,
                sigma_a.reshape(shape),
                {
                    "standard_name": "absorption_coefficient",
                    "units": "km^-1",
                    "long_name": "absorption coefficient",
                },
            ),
            "sigma_s": (
                dims,
                sigma_s.reshape(shape),
                {
                    "standard_name": "scattering_coefficient",
                    "units": "km^-1",
                    "long_name": "scattering coefficient",
                },
            ),
            "sigma_t": (
                dims,
                sigma_t.reshape(shape),
                {
                    "standard_name": "extinction_coefficient",
                    "units": "km^-1",
                    "long_name": "extinction coefficient",
                },
            ),
            "albedo": (
                dims,
                albedo.reshape(shape),
                {
                    "standard_name": "albedo",
                    "units": "",
                    "long_name": "albedo",
                },
            ),
        },
        coords=coords,
        attrs={
            "convention": "CF-1.8",
            "title": "Atmospheric monochromatic radiative properties",
            "history": f"{get_utcnow().replace(microsecond=0)} - "
            f"data set creation - "
            f"{__name__}.make_dataset",
            "source": f"eradiate, version {eradiate.__version__}",
            "references": "",
        },
    )


@attrs.define(eq=False)
class RadProfile(ABC):
    """
    An abstract base class for radiative property profiles. Classes deriving
    from this one must implement methods which return the albedo and collision
    coefficients as Pint-wrapped Numpy arrays.
    """

    @property
    @abstractmethod
    def zbounds(self) -> tuple[pint.Quantity, pint.Quantity]:
        """
        Bounds of the z profile.
        """

    @property
    @abstractmethod
    def grid(self) -> SpatialGrid:
        """
        Default altitude grid used for profile evaluation.
        """

    @singledispatchmethod
    def eval_albedo(
        self,
        si: SpectralIndex,
        grid: SpatialGrid | None = None,
    ) -> pint.Quantity:
        """
        Evaluate albedo at given spectral index.

        Parameters
        ----------
        si : :class:`.SpectralIndex`
            Spectral index.

        grid : .SpatialGrid, optional
            The altitude grid for which the albedo is evaluated. If unset, a
            profile-specific default is used.

        Returns
        -------
        quantity
            Evaluated spectrum as an array with length equal to the number of
            layers.
        """
        raise NotImplementedError

    @eval_albedo.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_albedo_mono(w=si.w, grid=grid)

    @eval_albedo.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_albedo_ckd(w=si.w, g=si.g, grid=grid)

    def eval_albedo_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        raise NotImplementedError

    def eval_albedo_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> pint.Quantity:
        raise NotImplementedError

    @singledispatchmethod
    def eval_sigma_t(
        self,
        si: SpectralIndex,
        grid: SpatialGrid | None = None,
    ) -> pint.Quantity:
        """
        Evaluate extinction coefficient at given spectral index.

        Parameters
        ----------
        si : :class:`.SpectralIndex`
            Spectral index.

        grid : .SpatialGrid, optional
            The altitude grid for which the extinction coefficient is evaluated.
            If unset, a profile-specific default is used.

        Returns
        -------
        quantity
            Evaluated spectrum as an array with length equal to the number of
            layers.
        """
        raise NotImplementedError

    @eval_sigma_t.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_t_mono(w=si.w, grid=grid)

    @eval_sigma_t.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_t_ckd(w=si.w, g=si.g, grid=grid)

    def eval_sigma_t_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        raise NotImplementedError

    def eval_sigma_t_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> pint.Quantity:
        raise NotImplementedError

    @singledispatchmethod
    def eval_sigma_a(
        self,
        si: SpectralIndex,
        grid: SpatialGrid | None = None,
    ) -> pint.Quantity:
        """
        Evaluate absorption coefficient at given spectral index.

        Parameters
        ----------
        si : .SpectralIndex
            Spectral index.

        grid : .SpatialGrid, optional
            The altitude grid for which the absorption coefficient is evaluated.
            If unset, a profile-specific default is used.

        Returns
        -------
        quantity
            Evaluated spectrum as an array with length equal to the number of
            layers.
        """
        raise NotImplementedError

    @eval_sigma_a.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_a_mono(w=si.w, grid=grid)

    @eval_sigma_a.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_a_ckd(w=si.w, g=si.g, grid=grid)

    def eval_sigma_a_mono(
        self,
        w: pint.Quantity,
        grid: SpatialGrid,
    ) -> pint.Quantity:
        """
        Evaluate absorption coefficient spectrum in monochromatic mode.
        """
        raise NotImplementedError

    def eval_sigma_a_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> pint.Quantity:
        """
        Evaluate absorption coefficient spectrum in CKD modes.
        """
        raise NotImplementedError

    @singledispatchmethod
    def eval_sigma_s(
        self,
        si: SpectralIndex,
        grid: SpatialGrid | None = None,
    ) -> pint.Quantity:
        """
        Evaluate scattering coefficient at given spectral index.

        Parameters
        ----------
        si : .SpectralIndex
            Spectral index.

        grid : .SpatialGrid, optional
            The altitude grid for which the scattering coefficient is evaluated.
            If unset, a profile-specific default is used.

        Returns
        -------
        quantity
            Evaluated spectrum as an array with length equal to the number of
            layers.
        """
        raise NotImplementedError

    @eval_sigma_s.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_s_mono(w=si.w, grid=grid)

    @eval_sigma_s.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_s_ckd(w=si.w, g=si.g, grid=grid)

    def eval_sigma_s_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        raise NotImplementedError

    def eval_sigma_s_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        raise NotImplementedError

    @singledispatchmethod
    def eval_depolarization_factor(
        self,
        si: SpectralIndex,
        grid: SpatialGrid | None = None,
    ) -> pint.Quantity:
        """
        Evaluate depolarization factor at given spectral index.

        Parameters
        ----------
        si : .SpectralIndex
            Spectral index.

        grid : .SpatialGrid, optional
            The altitude grid for which the depolarization factor is evaluated.
            If unset, a profile-specific default is used.

        Returns
        -------
        quantity
            Evaluated depolarization factor as an array with length equal
            to the number of layers if it is parametrized over layers,
            otherwise as an array of length 1.
        """
        raise NotImplementedError

    @eval_depolarization_factor.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_depolarization_factor_mono(w=si.w, grid=grid)

    @eval_depolarization_factor.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_depolarization_factor_ckd(w=si.w, g=si.g, grid=grid)

    def eval_depolarization_factor_mono(
        self, w: pint.Quantity, grid: SpatialGrid
    ) -> pint.Quantity:
        raise NotImplementedError

    def eval_depolarization_factor_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        raise NotImplementedError

    @singledispatchmethod
    def eval_dataset(
        self,
        si: SpectralIndex,
        grid: SpatialGrid | None = None,
    ) -> xr.Dataset:
        """
        Evaluate radiative properties at given spectral index.

        Parameters
        ----------
        si : :class:`.SpectralIndex`
            Spectral index.

        grid : .SpatialGrid, optional
            The altitude grid for which the radiative profile is evaluated.
            If unset, a profile-specific default is used.

        Returns
        -------
        Dataset
            Radiative property dataset.
        """
        raise NotImplementedError

    @eval_dataset.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> xr.Dataset:
        return self.eval_dataset_mono(w=si.w, grid=grid)

    @eval_dataset.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid) -> xr.Dataset:
        return self.eval_dataset_ckd(w=si.w, g=si.g, grid=grid)

    def eval_dataset_mono(self, w: pint.Quantity, grid: SpatialGrid) -> xr.Dataset:
        raise NotImplementedError

    def eval_dataset_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> xr.Dataset:
        raise NotImplementedError


def _to_wxyz(value: Any) -> Any:
    if isinstance(value, xr.DataArray):
        return value.transpose("w", "x", "y", "z", ..., missing_dims="ignore")
    return value


def _drop_single_w(values: np.ndarray) -> np.ndarray:
    return values[0] if values.shape[0] == 1 else values


@define(eq=False)
class ScaProfile(RadProfile):
    """
    Array scattering profile

    This class provides a concrete, generic interface to profiles of
    atmospheric volume scattering properties (also sometimes referred to as
    collision coefficients), built from absorption and scattering
    coefficient data provided as input. Data may be purely vertical
    (dimensions ``{w, z}``) or spatially resolved (dimensions
    ``{w, x, y, z}``); ``x``/``y``, when present, are used as-is and are
    never interpolated. This can be useful for debugging and benchmarking,
    or as a building block for components that hold gridded radiative
    property data.
    """

    sigma_a: xr.DataArray | None = documented(
        attrs.field(default=None, converter=_to_wxyz),
        doc="``DataArray`` of absorption coefficients. "
        "The ``DataArray`` is composed of dimensions ``w`` (wavelength) and "
        "``z`` (altitude), plus, optionally, ``x``/``y`` (horizontal "
        "coordinates, used as-is and not interpolated). A single sample "
        "along ``w`` or ``z`` is treated as a constant along that "
        "dimension.",
        type="DataArray or None",
        init_type="DataArray or None",
        default="None",
    )

    sigma_s: xr.DataArray | None = documented(
        attrs.field(default=None, converter=_to_wxyz),
        doc="``DataArray`` of scattering coefficients. Same dimension "
        "convention as ``sigma_a``.",
        type="DataArray or None",
        init_type="DataArray or None",
        default="None",
    )

    @sigma_a.validator
    @sigma_s.validator
    def _dims_validator(self, attribute, value):
        if value is None:
            return
        dims = set(value.dims)
        extra = dims - {"w", "x", "y", "z"}
        missing = {"w", "z"} - dims
        if extra or missing:
            raise ValueError(
                f"while validating '{attribute.name}': dimensions must be a "
                "subset of 'w', 'x', 'y', 'z' and include at least 'w' and "
                f"'z' (got {value.dims})"
            )

        other_name = "sigma_s" if attribute.name == "sigma_a" else "sigma_a"
        other = getattr(self, other_name, None)
        if other is not None and value.sizes != other.sizes:
            raise ValueError(
                "while validating sigma_a/sigma_s: sizes must match (got "
                f"{dict(value.sizes)} and {dict(other.sizes)})"
            )

    @sigma_a.validator
    @sigma_s.validator
    def _nonneg_validator(self, attribute, value):
        if value is not None and np.any(value.values < 0.0):
            raise ValueError(
                f"while validating '{attribute.name}': values must be non-negative"
            )

    has_absorption: bool = documented(
        attrs.field(
            default=True,
            converter=bool,
            validator=attrs.validators.instance_of(bool),
        ),
        doc="Absorption switch. If ``True``, the absorption coefficient is "
        "computed. Else, the absorption coefficient is not computed and "
        "instead set to zero.",
        type="bool",
        default="True",
    )

    has_scattering: bool = documented(
        attrs.field(
            default=True,
            converter=bool,
            validator=attrs.validators.instance_of(bool),
        ),
        doc="Scattering switch. If ``True``, the scattering coefficient is "
        "computed. Else, the scattering coefficient is not computed and "
        "instead set to zero.",
        type="bool",
        default="True",
    )

    interpolation_method: Literal["nearest", "linear"] = documented(
        attrs.field(
            default="nearest",
            converter=str,
            validator=attrs.validators.in_(["nearest", "linear"]),
        ),
        doc="Method of interpolation of the absorption and scattering "
        "coefficients, used whenever the interpolated axis (``w`` or ``z``) "
        "has more than one sample.",
        type="str",
        init_type="{'nearest', 'linear'}",
        default="nearest",
    )

    interpolation_kwargs: dict[str, Any] = documented(
        attrs.field(
            factory=dict,
            converter=dict,
            validator=attrs.validators.instance_of(dict),
        ),
        doc="Keyword arguments passed to :class:`scipy.interpolate.interp1d`, "
        "on top of ``bounds_error=False``.",
        type="dict",
        init_type="dict, optional",
    )

    _sigma_a_q: pint.Quantity | None = attrs.field(default=None, init=False, repr=False)
    _sigma_s_q: pint.Quantity | None = attrs.field(default=None, init=False, repr=False)
    _w: pint.Quantity | None = attrs.field(default=None, init=False, repr=False)
    _z: pint.Quantity | None = attrs.field(default=None, init=False, repr=False)

    def __attrs_post_init__(self):
        self.update()

    def update(self) -> None:
        self._sigma_a_q = None if self.sigma_a is None else to_quantity(self.sigma_a)
        self._sigma_s_q = None if self.sigma_s is None else to_quantity(self.sigma_s)

        da = self.sigma_a if self.sigma_a is not None else self.sigma_s
        self._w = None if da is None else to_quantity(da.w)
        self._z = None if da is None else to_quantity(da.z)

    @property
    def zbounds(self) -> tuple[pint.Quantity, pint.Quantity]:
        z_max = np.inf
        z_min = -1.0
        if self.sigma_s is not None and self.has_scattering:
            z_sigma_s = to_quantity(self.sigma_s.z)
            z_max = pint.Quantity(z_max, z_sigma_s.units)
            z_min = pint.Quantity(z_min, z_sigma_s.units)
            z_max = min(z_max, z_sigma_s.max())
            z_min = max(z_min, z_sigma_s.min())

        if self.sigma_a is not None and self.has_absorption:
            z_sigma_a = to_quantity(self.sigma_a.z)
            z_max = pint.Quantity(z_max, z_sigma_a.units)
            z_min = pint.Quantity(z_min, z_sigma_a.units)
            z_max = min(z_max, z_sigma_a.max())
            z_min = max(z_min, z_sigma_a.min())

        return z_min, z_max

    def _z_source(self) -> xr.DataArray:
        if self.has_scattering and self.sigma_s is not None:
            return self.sigma_s
        if self.has_absorption and self.sigma_a is not None:
            return self.sigma_a
        raise NotImplementedError(
            "cannot infer a grid: no active sigma_a/sigma_s data is set"
        )

    @property
    def levels(self) -> pint.Quantity:
        z = to_quantity(self._z_source().z)
        centers = z.m
        if centers.size < 2:
            raise NotImplementedError(
                "cannot infer a grid from a single altitude sample"
            )
        interior = 0.5 * (centers[:-1] + centers[1:])
        first = 2.0 * centers[0] - interior[0]
        last = 2.0 * centers[-1] - interior[-1]
        return np.concatenate([[first], interior, [last]]) * z.units

    @property
    def grid(self) -> SpatialGrid:
        return CartesianGrid.from_levels(self.levels)

    def _interp_axis(
        self, values: np.ndarray, coords: np.ndarray, axis: int, query: np.ndarray
    ) -> np.ndarray:
        # A single-point axis is treated as uniform along that dimension
        # (e.g. a single wavelength sample applies at every wavelength):
        # broadcast rather than interpolate, since interp1d needs at least
        # 2 points.
        if values.shape[axis] == 1:
            shape = list(values.shape)
            shape[axis] = len(query)
            return np.broadcast_to(values, shape)

        kwargs = {"bounds_error": False}
        kwargs.update(self.interpolation_kwargs)
        f = scipy.interpolate.interp1d(
            coords, values, axis=axis, kind=self.interpolation_method, **kwargs
        )
        return f(query)

    def _eval_impl(
        self, values_q: pint.Quantity, w: pint.Quantity, grid: SpatialGrid
    ) -> pint.Quantity:
        values = self._interp_axis(values_q.m, self._w.m, 0, w.m_as(self._w.units))
        values = self._interp_axis(
            values, self._z.m, -1, grid.layers.m_as(self._z.units)
        )
        return ureg.Quantity(_drop_single_w(values), values_q.units)

    def _zeros(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        da = self.sigma_a if self.sigma_a is not None else self.sigma_s
        horizontal = () if da is None else da.shape[1:-1]
        zeros = np.zeros((w.size, *horizontal, grid.n_layers))
        return _drop_single_w(zeros) / ureg.km

    def eval_albedo_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        sigma_s = self.eval_sigma_s_mono(w, grid)
        sigma_t = self.eval_sigma_t_mono(w, grid)
        return np.divide(
            sigma_s, sigma_t, where=sigma_t != 0.0, out=np.zeros_like(sigma_s)
        ).to("dimensionless")

    def eval_albedo_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        sigma_s = self.eval_sigma_s_ckd(w=w, g=g, grid=grid)
        sigma_t = self.eval_sigma_t_ckd(w=w, g=g, grid=grid)
        return np.divide(
            sigma_s, sigma_t, where=sigma_t != 0.0, out=np.zeros_like(sigma_s)
        ).to("dimensionless")

    def eval_sigma_a_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        w = np.atleast_1d(w)
        if self.has_absorption and self.sigma_a is not None:
            return self._eval_impl(self._sigma_a_q, w, grid)
        return self._zeros(w, grid)

    def eval_sigma_a_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        return self.eval_sigma_a_mono(w=w, grid=grid)

    def eval_sigma_s_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        w = np.atleast_1d(w)
        if self.has_scattering and self.sigma_s is not None:
            return self._eval_impl(self._sigma_s_q, w, grid)
        return self._zeros(w, grid)

    def eval_sigma_s_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        return self.eval_sigma_s_mono(w=w, grid=grid)

    def eval_sigma_t_mono(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        sigma_a = self.eval_sigma_a_mono(w=w, grid=grid)
        sigma_s = self.eval_sigma_s_mono(w=w, grid=grid)
        return sigma_a + sigma_s

    def eval_sigma_t_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> pint.Quantity:
        sigma_a = self.eval_sigma_a_ckd(w=w, g=g, grid=grid)
        sigma_s = self.eval_sigma_s_ckd(w=w, g=g, grid=grid)
        return sigma_a + sigma_s

    def eval_depolarization_factor_mono(
        self, w: pint.Quantity, grid: SpatialGrid
    ) -> pint.Quantity:
        raise NotImplementedError(
            f"{type(self).__name__} has no depolarization factor; use "
            "ArrayRadProfile to set one"
        )

    def eval_depolarization_factor_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        return self.eval_depolarization_factor_mono(w=w, grid=grid)

    def eval_dataset_mono(self, w: pint.Quantity, grid: SpatialGrid) -> xr.Dataset:
        return make_dataset(
            wavelength=w,
            z_level=grid.levels,
            z_layer=grid.layers,
            sigma_a=self.eval_sigma_a_mono(w, grid),
            sigma_s=self.eval_sigma_s_mono(w, grid),
        ).squeeze()

    def eval_dataset_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> xr.Dataset:
        return make_dataset(
            wavelength=w,
            z_level=grid.levels,
            z_layer=grid.layers,
            sigma_a=self.eval_sigma_a_ckd(w=w, g=g, grid=grid),
            sigma_s=self.eval_sigma_s_ckd(w=w, g=g, grid=grid),
        ).squeeze()
