"""
Particle components.
"""

from __future__ import annotations

import warnings
from abc import ABC
from collections.abc import MutableMapping
from functools import singledispatchmethod
from typing import TYPE_CHECKING, Any

import attrs
import numpy as np
import pint
import pinttrs
import xarray as xr

from ._core import AbstractHeterogeneousAtmosphere, atmosphere_factory
from ._particle_dist import (
    ArrayParticleDistribution,
    ParticleDistribution,
    particle_distribution_factory,
)
from ..core import traverse
from ..phase import ParticlePhaseFunction, PhaseFunction, phase_function_factory
from ...attrs import define, documented
from ...grid import SpatialGrid
from ...kernel import SceneParameter
from ...radprops import ParticleProperties, ScaProfile
from ...spectral.index import CKDSpectralIndex, MonoSpectralIndex, SpectralIndex
from ...units import to_quantity
from ...units import unit_context_config as ucc
from ...units import unit_context_kernel as uck
from ...units import unit_registry as ureg
from ...util.deprecation import DeprecatedWarning
from ...util.misc import cache_by_id
from ...validators import all_positive, is_positive

if TYPE_CHECKING:
    from ._particle_state_component import ParticleMSComponent


def _particle_distribution_converter(value):
    if isinstance(value, str):
        if value == "uniform":
            return particle_distribution_factory.convert({"type": "uniform"})
        elif value == "gaussian":
            return particle_distribution_factory.convert({"type": "gaussian"})
        elif value == "exponential":
            return particle_distribution_factory.convert({"type": "exponential"})

    return particle_distribution_factory.convert(value)


@define(eq=False, slots=False)
class ParticleComponent(AbstractHeterogeneousAtmosphere, ABC):
    """Abstract base class for particulate media."""

    @classmethod
    def convert(cls, value: Any) -> ParticleComponent:
        """
        Conversion logic:

        * If value is a :class:`ParticleComponent` instance, return it unchanged.
        * If value is a dictionary, it is interpreted by
          :data:`.atmosphere_factory`; the ``"type"`` parameter may be
          omitted and will automatically be set to ``"particle_ot"``.
          Other types, *e.g.* ``"particle_ms"``, must set ``"type"``
          explicitly.
        * Otherwise, the value is returned unchanged.
        """
        if isinstance(value, MutableMapping) and "type" not in value:
            value = {**value, "type": "particle_ot"}
        return atmosphere_factory.convert(value, allowed_cls=cls)

    has_absorption: bool = documented(
        attrs.field(default=True, converter=bool),
        doc="Absorption bypass switch. If ``True``, the absorption coefficient "
        "is computed. Else, the absorption coefficient is not computed and "
        "instead set to zero.",
        type="bool",
        default="True",
    )

    has_scattering: bool = documented(
        attrs.field(default=True, converter=bool),
        doc="Scattering bypass switch. If ``True``, the scattering coefficient "
        "is computed. Else, the scattering coefficient is not computed and "
        "instead set to zero.",
        type="bool",
        default="True",
    )

    @has_absorption.validator
    @has_scattering.validator
    def _switch_validator(self, attribute, value):
        if not self.has_absorption and not self.has_scattering:
            raise ValueError(
                f"while validating {attribute.name}: at least one of "
                "'has_absorption' and 'has_scattering' must be True"
            )

    force_polarized_phase: bool = documented(
        attrs.field(default=False, converter=bool),
        doc="Force the use of a polarized phase function implementation, even "
        "when no polarization information is available.",
        type="bool",
        default="False",
    )


@define(eq=False, slots=False)
class ParticleOTComponent(ParticleComponent):
    """
    Particle component parametrized by an optical thickness value [``particle_ot``].

    This component represents a one-dimensional medium parametrized by a
    vertical extent (``bottom`` and ``top`` levels) and a total layer optical
    thickness (``tau_ref``). The optical thickness is distributed along the
    vertical dimension according to a density distribution (``distribution``).
    The radiative properties of the medium are specified by a
    :class:`ParticleProperties` instance (``particle_properties``).

    Notes
    -----
    If the optical property dataset contains only one spectral data point, the
    data is considered uniform throughout the entire spectrum.

    The medium density is evaluated on the vertical layers of the render grid
    (see ``geometry``) and normalized to meet the target optical thickness.

    The prescribed optical thickness is enforced at the reference wavelength
    (``tau_ref``) and scaled by the medium's extinction, normalized at that
    wavelength.

    See Also
    --------
    :mod:`~eradiate.scenes.atmosphere.particle_dist`: available distribution
    types and parametrizations.
    """

    bottom: pint.Quantity = documented(
        pinttrs.field(
            default=ureg.Quantity(0.0, ureg.km),
            validator=[all_positive, pinttrs.validators.has_compatible_units],
            units=ucc.deferred("length"),
        ),
        doc="Bottom altitude of the particle component. May be a scalar (the "
        "same altitude everywhere) or an ``(n_x, n_y)`` array matching the "
        "scene geometry's horizontal grid shape, for a bottom altitude that "
        "varies spatially.\n"
        "\n"
        "Unit-enabled field (default: ucc[length])",
        type="quantity",
        init_type="float or quantity",
        default="0 km",
    )

    top: pint.Quantity = documented(
        pinttrs.field(
            units=ucc.deferred("length"),
            default=ureg.Quantity(1.0, ureg.km),
            validator=[all_positive, pinttrs.validators.has_compatible_units],
        ),
        doc="Top altitude of the particle component. May be a scalar (the "
        "same altitude everywhere) or an ``(n_x, n_y)`` array matching the "
        "scene geometry's horizontal grid shape, for a top altitude that "
        "varies spatially.\n"
        "\n"
        "Unit-enabled field (default: ucc[length]).",
        type="quantity",
        init_type="float or quantity",
        default="1 km",
    )

    @bottom.validator
    @top.validator
    def _bottom_top_validator(self, attribute, value):
        if np.any(self.bottom >= self.top):
            raise ValueError(
                f"while validating '{attribute.name}': bottom altitude must be "
                "lower than top altitude "
                f"(got bottom={self.bottom}, top={self.top})"
            )

    distribution: ParticleDistribution = documented(
        attrs.field(
            default="uniform",
            converter=_particle_distribution_converter,
            validator=attrs.validators.instance_of(ParticleDistribution),
        ),
        doc="Particle distribution in the Z dimension of the coords grid. "
        "Simple defaults can be set using a string: "
        '``"uniform"`` (resp. ``"gaussian"``, ``"exponential"``) is converted to '
        ":class:`UniformParticleDistribution() <.UniformParticleDistribution>` "
        "(resp. :class:`GaussianParticleDistribution() <.GaussianParticleDistribution>`, "
        ":class:`ExponentialParticleDistribution() <.ExponentialParticleDistribution>`).",
        init_type=":class:`.ParticleDistribution` or dict or "
        '{"uniform", "gaussian", "exponential"}, optional',
        type=":class:`.ParticleDistribution`",
        default='"uniform"',
    )

    w_ref: pint.Quantity = documented(
        pinttrs.field(
            units=ucc.deferred("wavelength"),
            default=550.0 * ureg.nm,
            validator=[is_positive, pinttrs.validators.has_compatible_units],
        ),
        doc="Reference wavelength at which the extinction optical thickness is "
        "specified. To minimize the uncertainty on the computed extinction "
        "coefficient, it is recommended that this wavelength is included in the "
        "provided radiative property dataset.\n"
        "\n"
        "Unit-enabled field (default: ucc['wavelength']).",
        type="quantity",
        init_type="quantity or float",
        default="550.0 nm",
    )

    @w_ref.validator
    def _w_ref_validator(self, attribute, value):
        w_units = self.particle_properties.w.u
        if not np.any(np.isclose(value.m_as(w_units), self.particle_properties.w.m)):
            warnings.warn(
                "While initializing ParticleOTComponent: the provided aerosol "
                "single-scattering property dataset does not contain the selected "
                f"reference wavelength (w_ref = {value})",
                stacklevel=2,
            )

    tau_ref: pint.Quantity = documented(
        pinttrs.field(
            units=ucc.deferred("dimensionless"),
            factory=lambda: ureg.Quantity(0.2, ureg.dimensionless),
            validator=[all_positive, pinttrs.validators.has_compatible_units],
        ),
        doc="Extinction optical thickness at the reference wavelength. May be "
        "a scalar (the same optical thickness everywhere) or an "
        "``(n_x, n_y)`` array matching the scene geometry's horizontal grid "
        "shape, for an optical thickness that varies spatially.\n"
        "\n"
        "Unit-enabled field (default: ucc[dimensionless]).",
        type="quantity",
        init_type="quantity or float",
        default="0.2",
    )

    @tau_ref.validator
    @bottom.validator
    @top.validator
    def _xy_shape_validator(self, attribute, value):
        if self.geometry is None:
            return
        if np.size(value) == 1:
            return
        if value.shape != self.geometry.grid.shape[:2]:
            raise ValueError(
                "While initializing ParticleOTComponent: the shape of the "
                f"{attribute.name} attribute is inconsistent with the "
                "scene geometry. Expected a scalar value or a "
                f"{self.geometry.grid.shape[:2]} sized array, "
                f"received a {value.shape} sized array."
            )

    particle_properties: ParticleProperties = documented(
        attrs.field(
            default="govaerts_2021-continental",
            converter=ParticleProperties.convert,
        ),
        doc="Particle properties, in the "
        ":ref:`Prt-Core v1 <sec-data_formats-prt_core_v1>` format, without "
        "state dimension.",
        type="ParticleProperties",
        init_type="ParticleProperties or Dataset or path-like or str",
        default='"govaerts_2021-continental"',
    )

    @particle_properties.validator
    def _particle_properties_validator(self, attribute, value):
        if value.state_dims:
            raise ValueError(
                "While initializing ParticleOTComponent: 'particle_properties' "
                f"must have no state dimension, got {value.state_dims!r}; use "
                "ParticleStateComponent for a spatially varying composition"
            )

    _phase: ParticlePhaseFunction | None = attrs.field(default=None, init=False)

    def __init__(self, *args, dataset=None, **kwargs):
        if dataset is not None:
            warnings.warn(
                "The 'dataset' argument is deprecated; use 'particle_properties' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs.setdefault("particle_properties", dataset)
        self.__attrs_init__(*args, **kwargs)

    def update(self) -> None:
        self._phase = ParticlePhaseFunction(
            id=self.phase_id,
            particle_properties=self.particle_properties,
            force_polarized=self.force_polarized_phase,
        )

    # --------------------------------------------------------------------------
    #                    Spatial and thermophysical properties
    # --------------------------------------------------------------------------

    @property
    def preferred_grid(self) -> pint.Quantity:
        """
        Levels of the distribution grid (:attr:`.ParticleDistribution.n_layers`
        layers), rescaled between ``bottom`` and ``top``. When ``bottom`` or
        ``top`` vary spatially, the levels of all (x, y) cells are merged.
        """
        grid_01 = self.distribution.make_z_grid()
        bottom = np.atleast_1d(self.bottom)[..., np.newaxis]
        top = np.atleast_1d(self.top)[..., np.newaxis]
        levels = bottom + grid_01 * (top - bottom)
        return np.unique(levels.m) * levels.units

    def eval_fractions(self, grid: SpatialGrid) -> np.ndarray:
        """
        Compute the particle number fraction in the component in 3D
        according to the distribution.

        The Z dimension (vertical extent) supports spatially varying
        top and bottom in X and Y.

        Returns
        -------
        ndarray
            Particle number fractions as a (n_x, n_y, n_layers)-shaped
            array.
        """
        return self._eval_fractions_impl(
            grid, self.bottom, self.top, self.distribution
        ).copy()

    # Spectrally invariant terms are cached against the fields they depend on,
    # so that reassigning a field invalidates them.

    @cache_by_id
    def _eval_fractions_impl(
        self,
        grid: SpatialGrid,
        bottom: pint.Quantity,
        top: pint.Quantity,
        distribution: ParticleDistribution,
    ) -> np.ndarray:
        # Variable bottom and top altitude
        bottom = np.atleast_2d(bottom)
        extent = np.atleast_2d(top - bottom)
        z = (grid.layers - bottom[..., np.newaxis]) / extent[..., np.newaxis]

        # The distribution is a density: weighting by layer height keeps
        # fractions correct on irregular Z levels
        layer_height = np.diff(grid.levels).m_as(extent.units)
        fractions = distribution(z.m_as(ureg.dimensionless)) * layer_height

        out = np.zeros(fractions.shape)
        fractions_sum = fractions.sum(axis=-1, keepdims=True)
        np.divide(fractions, fractions_sum, out=out, where=fractions_sum > 0.0)

        return out

    @cache_by_id
    def _eval_ext_ref(
        self, particle_properties: ParticleProperties, w_ref: pint.Quantity
    ) -> pint.Quantity:
        return particle_properties.eval_ext(w_ref)

    # --------------------------------------------------------------------------
    #                       Radiative properties
    # --------------------------------------------------------------------------

    def _eval_albedo_impl(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        # Return albedo from dataset (without accounting for bypass switches)
        # This routine returns an array of shape (n_wavelengths, x, y, n_layers)
        pp = self.particle_properties
        interpolated = pp.eval_ssa(np.atleast_1d(w))
        fractions = self._eval_fractions_impl(
            grid, self.bottom, self.top, self.distribution
        )
        where_present = fractions > 0
        # np.multiply.outer() does not support pint Quantity operands, so the
        # magnitude and units are combined by hand.
        albedo = np.multiply.outer(interpolated.m, where_present) * interpolated.units
        return albedo

    def _eval_sigma_t_impl(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        # Return extinction coefficient from dataset (without accounting
        # for bypass switches). Returns an array of shape (n_wavelengths, x, y, n_layers)

        # Collect input data
        w = np.atleast_1d(w)
        pp = self.particle_properties
        sigma_t_star = pp.eval_ext(w)
        sigma_t_star_ref = self._eval_ext_ref(pp, self.w_ref)

        # Compute target optical thickness value. np.multiply.outer() does
        # not support pint Quantity operands, so the magnitude and units are
        # combined by hand.
        sigma_t_star_ratio = sigma_t_star / sigma_t_star_ref
        tau_ref = np.atleast_2d(self.tau_ref)
        tau = (
            np.multiply.outer(sigma_t_star_ratio.m, tau_ref.m)
            * sigma_t_star_ratio.units
            * tau_ref.units
        )

        # Scatter this total OT to all layers
        fractions = self._eval_fractions_impl(
            grid, self.bottom, self.top, self.distribution
        )
        tau_layers = tau[..., np.newaxis] * fractions[np.newaxis, ...]

        # Compute corresponding average coefficient
        layer_height = np.diff(grid.levels)
        sigma_t = tau_layers / layer_height

        return sigma_t

    def _eval_sigma_a_impl(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        # Return absorption coefficient from dataset (without accounting for
        # bypass switches). This routine is vectorized and returns an array of
        # shape (n_wavelengths, n_x, n_y, n_layers)
        sigma_t = self._eval_sigma_t_impl(w, grid)
        albedo = self._eval_albedo_impl(w, grid)
        return sigma_t * (1.0 - albedo.m)

    def _eval_sigma_s_impl(self, w: pint.Quantity, grid: SpatialGrid) -> pint.Quantity:
        # Return scattering coefficient from dataset (without accounting for
        # bypass switches). This routine is vectorized and returns an array of
        # shape (n_wavelengths, n_x, n_y, n_layers)
        sigma_t = self._eval_sigma_t_impl(w, grid)
        albedo = self._eval_albedo_impl(w, grid)
        return sigma_t * albedo.m

    @singledispatchmethod
    def eval_albedo(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        raise NotImplementedError

    @eval_albedo.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_albedo_mono(si, self.geometry.grid if grid is None else grid)

    @eval_albedo.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_albedo_ckd(
            si=si,
            grid=self.geometry.grid if grid is None else grid,
        )

    @cache_by_id
    def eval_albedo_mono(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        w = si.w

        if self.has_absorption and self.has_scattering:
            albedo = self._eval_albedo_impl(w, grid).squeeze(axis=0)

        elif self.has_absorption and not self.has_scattering:
            albedo = 0.0 * ureg.dimensionless

        elif self.has_scattering and not self.has_absorption:
            albedo = 1.0 * ureg.dimensionless

        # Albedo is constant vs spatial dimension
        return np.full_like(grid.layers, albedo)

    def eval_albedo_ckd(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_albedo_mono(si, grid)

    @singledispatchmethod
    def eval_sigma_t(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        raise NotImplementedError

    @eval_sigma_t.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_sigma_t_mono(si, self.geometry.grid if grid is None else grid)

    @eval_sigma_t.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_sigma_t_ckd(
            si=si,
            grid=self.geometry.grid if grid is None else grid,
        )

    @cache_by_id
    def eval_sigma_t_mono(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        w = si.w
        result = self._eval_sigma_t_impl(w, grid).squeeze(axis=0)

        if self.has_absorption and self.has_scattering:
            return result

        elif not self.has_absorption and self.has_scattering:
            return result - self._eval_sigma_a_impl(w, grid).squeeze(axis=0)

        elif self.has_absorption and not self.has_scattering:
            return result - self._eval_sigma_s_impl(w, grid).squeeze(axis=0)

    def eval_sigma_t_ckd(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_t_mono(si, grid)

    @singledispatchmethod
    def eval_sigma_a(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        raise NotImplementedError

    @eval_sigma_a.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_sigma_a_mono(si, self.geometry.grid if grid is None else grid)

    @eval_sigma_a.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_sigma_a_ckd(
            si=si,
            grid=self.geometry.grid if grid is None else grid,
        )

    @cache_by_id
    def eval_sigma_a_mono(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        value = self._eval_sigma_a_impl(si.w, grid).squeeze(axis=0)
        return value if self.has_absorption else np.zeros_like(value) * value.units

    def eval_sigma_a_ckd(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_a_mono(si, grid)

    @singledispatchmethod
    def eval_sigma_s(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        raise NotImplementedError

    @eval_sigma_s.register(MonoSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_sigma_s_mono(si, self.geometry.grid if grid is None else grid)

    @eval_sigma_s.register(CKDSpectralIndex)
    def _(self, si, grid: SpatialGrid | None = None) -> pint.Quantity:
        return self.eval_sigma_s_ckd(
            si=si,
            grid=self.geometry.grid if grid is None else grid,
        )

    @cache_by_id
    def eval_sigma_s_mono(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        value = self._eval_sigma_s_impl(si.w, grid).squeeze(axis=0)
        return value if self.has_scattering else np.zeros_like(value) * value.units

    def eval_sigma_s_ckd(self, si: SpectralIndex, grid: SpatialGrid) -> pint.Quantity:
        return self.eval_sigma_s_mono(si, grid)

    # --------------------------------------------------------------------------
    #                       Kernel dictionary generation
    # --------------------------------------------------------------------------

    @property
    def phase(self) -> ParticlePhaseFunction:
        # Inherit docstring
        return self._phase

    @property
    def _template_phase(self) -> dict:
        result, _ = traverse(self.phase)
        return result.data

    @property
    def _params_phase(self) -> dict[str, SceneParameter]:
        _, result = traverse(self.phase)
        return result.data

    @classmethod
    def from_ms_voxel(
        cls,
        particle_ms_component: ParticleMSComponent,
        w: pint.Quantity,
        ix: int,
        iy: int,
        iz: int,
        grid: SpatialGrid | None = None,
    ) -> ParticleOTComponent:
        """
        Build a :class:`.ParticleOTComponent` representing a single voxel of
        the particle MS component at the given grid location.

        Parameters
        ----------
        particle_ms_component : :class:`.ParticleMSComponent`
            Source particle MS component.

        w : :class:`pint.Quantity`
            Evaluation wavelength.

        ix, iy, iz : int
            Voxel indices in the render grid.

        grid : :class:`.SpatialGrid`, optional
            Target render grid. Defaults to ``particle_ms_component.geometry.grid``.

        Returns
        -------
        :class:`.ParticleOTComponent`

        Raises
        ------
        ValueError
            If ``(ix, iy, iz)`` is out of bounds, or the voxel there has no
            cloud (zero amount).
        """
        grid = grid or particle_ms_component.geometry.grid
        resampled_profile = particle_ms_component.profile.resample(grid).data
        amount_name = particle_ms_component._amount
        binding = particle_ms_component._binding

        sizes = resampled_profile.sizes
        in_bounds = (
            0 <= ix < sizes["x"] and 0 <= iy < sizes["y"] and 0 <= iz < sizes["z"]
        )

        has_cloud = (
            in_bounds and float(resampled_profile[amount_name].values[iz, iy, ix]) > 0.0
        )
        if not has_cloud:
            raise ValueError(f"No cloud voxel found at ({ix}, {iy}, {iz}).")

        profile_point = resampled_profile.isel(x=ix, y=iy, z=iz)

        col_units = uck.get("collision_coefficient")
        wavelength = np.atleast_1d(w)
        pp = particle_ms_component.properties

        reff_qty = to_quantity(profile_point[binding["reff"]]).item()
        veff_qty = to_quantity(profile_point[binding["veff"]]).item()
        amount_qty = to_quantity(profile_point[amount_name]).item()

        i_reff = int(
            np.argmin(
                np.abs(
                    pp.state_coord("reff").m_as(ureg.micron)
                    - reff_qty.m_as(ureg.micron)
                )
            )
        )
        i_veff = int(
            np.argmin(
                np.abs(
                    pp.state_coord("veff").m_as(ureg.dimensionless)
                    - veff_qty.m_as(ureg.dimensionless)
                )
            )
        )

        # Evaluate on the wavelength axis first, then pick this exact point.
        m_extinction = pp.eval_ext(wavelength)[0, i_reff, i_veff]
        sigma_t = (m_extinction * amount_qty).to(col_units)

        # Non-zero optical thickness only in the selected (x, y) column
        mask = np.zeros((grid.n_x_cells, grid.n_y_cells))
        mask[ix, iy] = 1.0
        layer_height = grid.levels[iz + 1] - grid.levels[iz]
        tau_ref = (sigma_t * layer_height * mask).to(ureg.dimensionless)

        phase_ds = pp.phase_dataset_at(wavelength[0], (i_reff, i_veff), sigma_t)

        geometry = (
            particle_ms_component.geometry
            if grid is particle_ms_component.geometry.grid
            else attrs.evolve(particle_ms_component.geometry, grid=grid)
        )

        return cls(
            bottom=grid.levels[iz],
            top=grid.levels[iz + 1],
            distribution="uniform",
            w_ref=wavelength[0],
            tau_ref=tau_ref,
            particle_properties=phase_ds,
            geometry=geometry,
            has_absorption=particle_ms_component.has_absorption,
            has_scattering=particle_ms_component.has_scattering,
        )

    @classmethod
    def from_ms_composition(
        cls,
        particle_ms_component: ParticleMSComponent,
        w: pint.Quantity,
        i_reff: int,
        i_veff: int,
        grid: SpatialGrid | None = None,
        ext: pint.Quantity | None = None,
    ) -> ParticleOTComponent:
        """
        Build a single :class:`.ParticleOTComponent` approximating the whole
        component with one fixed ``(reff, veff)`` grid point.

        Every voxel's own ``reff``/``veff`` is ignored in favour of the
        given grid point; only its amount is used to build
        the per-voxel density (``tau_ref`` and ``distribution``).

        Parameters
        ----------
        particle_ms_component : :class:`.ParticleMSComponent`
            Source particle MS component.

        w : :class:`pint.Quantity`
            Evaluation wavelength.

        i_reff, i_veff : int
            Index along ``particle_ms_component.properties``'s ``reff``/``veff``
            dimensions, assumed constant across the whole component.

        grid : :class:`.SpatialGrid`, optional
            Target render grid. Defaults to ``particle_ms_component.geometry.grid``.

        ext : :class:`pint.Quantity`, optional
            Extinction coefficient stored in the output ParticleOTComponent's
            ``particle_properties``. Defaults to the native grid value at
            ``(i_reff, i_veff)``. Since that dataset only ever has one
            wavelength point, this value is only ever compared to itself
            (``ext(w) / ext(w_ref)``) and has no effect on the output.

        Returns
        -------
        :class:`.ParticleOTComponent`
        """
        grid = grid or particle_ms_component.geometry.grid
        col_units = uck.get("collision_coefficient")
        length_units = uck.get("length")
        wavelength = np.atleast_1d(w)
        pp = particle_ms_component.properties

        # Evaluate on the wavelength axis first, then pick this exact point.
        m_extinction = pp.eval_ext(wavelength)[0, i_reff, i_veff]

        resampled = particle_ms_component.profile.resample(grid)
        amount = resampled[particle_ms_component._amount]
        sigma_t = m_extinction * amount  # (z, y, x)

        sigma_t_grid = np.transpose(sigma_t.m_as(col_units), (2, 1, 0))  # ->(x,y,z)

        layer_height = np.diff(grid.levels.m_as(length_units))
        tau_per_voxel = sigma_t_grid * layer_height[np.newaxis, np.newaxis, :]
        tau_ref = ureg.Quantity(tau_per_voxel.sum(axis=-1), ureg.dimensionless)

        z_coords = (grid.layers - grid.levels[0]) / (grid.levels[-1] - grid.levels[0])
        z_coords = np.broadcast_to(
            z_coords.m_as(ureg.dimensionless), sigma_t_grid.shape
        )
        distribution = ArrayParticleDistribution(
            values=sigma_t_grid, coords=z_coords, method="nearest"
        )

        phase_ds = pp.phase_dataset_at(wavelength[0], (i_reff, i_veff), ext)

        geometry = (
            particle_ms_component.geometry
            if grid is particle_ms_component.geometry.grid
            else attrs.evolve(particle_ms_component.geometry, grid=grid)
        )

        return cls(
            bottom=np.broadcast_to(grid.levels[0], (grid.n_x_cells, grid.n_y_cells)),
            top=np.broadcast_to(grid.levels[-1], (grid.n_x_cells, grid.n_y_cells)),
            distribution=distribution,
            w_ref=wavelength[0],
            tau_ref=tau_ref,
            particle_properties=phase_ds,
            geometry=geometry,
            has_absorption=particle_ms_component.has_absorption,
            has_scattering=particle_ms_component.has_scattering,
        )


def _to_wxyz(value: Any) -> Any:
    # Reorder once at construction so that per-wavelength evaluation never
    # transposes; dim set validation is left to the validator
    if isinstance(value, xr.DataArray):
        return value.transpose("w", "x", "y", "z", ..., missing_dims="ignore")
    return value


def _sca_profile_from_arrays(
    sigma_t: xr.DataArray,
    albedo: xr.DataArray,
    interpolation_method: str = "linear",
    interpolation_kwargs: dict[str, Any] | None = None,
) -> ScaProfile:
    """
    Build a :class:`.ScaProfile` from extinction coefficient and albedo data
    (see :meth:`.ParticleExtinctionComponent.from_arrays`).
    """
    sigma_t = _to_wxyz(sigma_t)
    albedo = _to_wxyz(albedo)

    if set(sigma_t.dims) != {"w", "x", "y", "z"}:
        raise ValueError(
            "while building a ParticleExtinctionComponent: 'sigma_t' "
            f"dimensions must be exactly 'w', 'x', 'y', 'z' (got {sigma_t.dims})"
        )
    if set(albedo.dims) != {"w", "x", "y", "z"}:
        raise ValueError(
            "while building a ParticleExtinctionComponent: 'albedo' "
            f"dimensions must be exactly 'w', 'x', 'y', 'z' (got {albedo.dims})"
        )
    if sigma_t.sizes != albedo.sizes:
        raise ValueError(
            "while building a ParticleExtinctionComponent: sigma_t and "
            f"albedo must have matching sizes (got {dict(sigma_t.sizes)} "
            f"and {dict(albedo.sizes)})"
        )
    if np.any(albedo.values > 1.0):
        raise ValueError("Albedo must be lower or equal to 1.0")

    units = sigma_t.attrs["units"]
    sigma_a = sigma_t.copy(data=sigma_t.values * (1.0 - albedo.values))
    sigma_a.attrs["units"] = units
    sigma_s = sigma_t.copy(data=sigma_t.values * albedo.values)
    sigma_s.attrs["units"] = units

    return ScaProfile(
        sigma_a=sigma_a,
        sigma_s=sigma_s,
        interpolation_method=interpolation_method,
        interpolation_kwargs=interpolation_kwargs or {},
    )


@define(eq=False, slots=False)
class ParticleExtinctionComponent(ParticleComponent):
    """
    Particle component parametrized by a scattering profile
    [``particle_extinction``].

    This component represents a 3D participating medium whose extinction
    coefficient and single-scattering albedo are described by a composed
    :class:`.ScaProfile`. It is a thin wrapper: evaluation is entirely
    delegated to ``sca_profile``. Use :meth:`.from_arrays` to build one
    directly from gridded extinction coefficient and albedo data.

    This class accepts any factory-convertible phase function specification.
    """

    sca_profile: ScaProfile = documented(
        attrs.field(
            kw_only=True,
            validator=attrs.validators.instance_of(ScaProfile),
        ),
        doc="Scattering profile providing the extinction coefficient and "
        "single-scattering albedo. Its ``has_absorption`` and "
        "``has_scattering`` switches are set to those of the component.",
        type=".ScaProfile",
        init_type=".ScaProfile",
    )

    phase_spec: Any = documented(
        attrs.field(kw_only=True, converter=phase_function_factory.convert),
        doc="Phase function specification: a :class:`.PhaseFunction` "
        "instance, or a dict/string the phase function factory can "
        "convert.",
        type="Any",
        init_type="PhaseFunction or dict or str",
    )

    _phase: PhaseFunction | None = attrs.field(default=None, init=False)

    @property
    def preferred_grid(self) -> pint.Quantity:
        """Z levels of the scattering profile."""
        return self.sca_profile.levels

    @classmethod
    def from_arrays(
        cls,
        *,
        sigma_t: xr.DataArray,
        albedo: xr.DataArray,
        phase_spec: Any,
        has_absorption: bool = True,
        has_scattering: bool = True,
        interpolation_method: str = "linear",
        interpolation_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> ParticleExtinctionComponent:
        """
        Build a :class:`.ParticleExtinctionComponent` from gridded extinction
        coefficient and single-scattering albedo data.

        Parameters
        ----------
        sigma_t : DataArray
            Extinction coefficient. A ``DataArray`` whose dimensions are
            exactly ``w`` (wavelength) and ``x``, ``y``, ``z`` (space
            coordinates), in any order. Values and the ``w``/``z``
            coordinates must carry a ``'units'`` entry in their ``attrs``,
            as read by :func:`.to_quantity`. The ``x``/``y`` axes are used
            as-is and must already match the scene geometry's horizontal
            grid shape; ``w`` and ``z`` are interpolated. Must have matching
            sizes with ``albedo``.

        albedo : DataArray
            Single-scattering albedo. Same dimension and unit-metadata
            convention as ``sigma_t`` (dimensionless). Values must lie in
            [0, 1].

        phase_spec : Any
            Phase function specification: a :class:`.PhaseFunction`
            instance, or a dict/string the phase function factory can
            convert.

        has_absorption, has_scattering : bool, default: True
            Absorption/scattering bypass switches.

        interpolation_method : str, default: "linear"
            Method used to interpolate ``sigma_t``/``albedo`` over ``w``
            and ``z`` (see :attr:`.ScaProfile.interpolation_method`).

        interpolation_kwargs : dict, optional
            Keyword arguments passed to :class:`scipy.interpolate.interp1d`
            (see :attr:`.ScaProfile.interpolation_kwargs`).

        kwargs
            Additional keyword arguments forwarded to the constructor
            (e.g. ``geometry``).

        Returns
        -------
        :class:`.ParticleExtinctionComponent`
        """
        sca_profile = _sca_profile_from_arrays(
            sigma_t, albedo, interpolation_method, interpolation_kwargs
        )
        return cls(
            sca_profile=sca_profile,
            phase_spec=phase_spec,
            has_absorption=has_absorption,
            has_scattering=has_scattering,
            **kwargs,
        )

    def __init__(self, *args, sigma_t=None, albedo=None, **kwargs):
        if sigma_t is not None or albedo is not None:
            warnings.warn(
                DeprecatedWarning(
                    component="'ParticleExtinctionComponent' arguments 'sigma_t' "
                    "and 'albedo'",
                    deprecated_in="1.3.1",
                    removed_in="1.4.0",
                    details="Use 'ParticleExtinctionComponent.from_arrays()' instead.",
                ),
                stacklevel=2,
            )
            if "sca_profile" in kwargs:
                raise TypeError("cannot pass both 'sigma_t'/'albedo' and 'sca_profile'")
            kwargs["sca_profile"] = _sca_profile_from_arrays(sigma_t, albedo)
        self.__attrs_init__(*args, **kwargs)

    def update(self) -> None:
        self._phase = self.phase_spec
        switches = {
            "has_absorption": self.has_absorption,
            "has_scattering": self.has_scattering,
        }
        profile = self.sca_profile
        if any(getattr(profile, name) != value for name, value in switches.items()):
            self.sca_profile = attrs.evolve(profile, **switches)

    # --------------------------------------------------------------------------
    #                       Radiative properties
    # --------------------------------------------------------------------------

    def eval_sigma_t(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        grid = self.geometry.grid if grid is None else grid
        return self.sca_profile.eval_sigma_t(si, grid)

    def eval_sigma_a(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        grid = self.geometry.grid if grid is None else grid
        return self.sca_profile.eval_sigma_a(si, grid)

    def eval_sigma_s(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        grid = self.geometry.grid if grid is None else grid
        return self.sca_profile.eval_sigma_s(si, grid)

    def eval_albedo(
        self, si: SpectralIndex, grid: SpatialGrid | None = None
    ) -> pint.Quantity:
        # Inherit docstring
        grid = self.geometry.grid if grid is None else grid
        return self.sca_profile.eval_albedo(si, grid)

    # --------------------------------------------------------------------------
    #                       Kernel dictionary generation
    # --------------------------------------------------------------------------

    @property
    def phase(self) -> PhaseFunction:
        # Inherit docstring
        return self._phase

    @property
    def _template_phase(self) -> dict:
        result, _ = traverse(self.phase)
        return result.data

    @property
    def _params_phase(self) -> dict[str, SceneParameter]:
        _, result = traverse(self.phase)
        return result.data
