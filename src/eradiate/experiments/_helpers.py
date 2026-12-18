from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

from ..attrs import AUTO
from ..scenes.atmosphere import (
    AbstractHeterogeneousAtmosphere,
    Atmosphere,
    MolecularAtmosphere,
)
from ..scenes.bsdfs import BSDF, bsdf_factory
from ..scenes.geometry import SceneGeometry
from ..scenes.integrators import Integrator, LidarIntegrator
from ..scenes.measure import (
    AbstractDistantMeasure,
    LidarMeasure,
    Measure,
    MultiRadiancemeterMeasure,
    RadiancemeterMeasure,
)
from ..scenes.shapes import RectangleShape
from ..scenes.surface import BasicSurface, Surface, surface_factory

logger = logging.getLogger(__name__)


def measure_inside_atmosphere(atmosphere: Atmosphere, measure: Measure) -> bool:
    """
    Evaluate whether a sensor is placed within an atmosphere.

    Raises a ValueError if called with a :class:`.MultiRadiancemeterMeasure`
    with origins both inside and outside the atmosphere.
    """
    if atmosphere is None:
        return False

    shape = atmosphere.shape

    if isinstance(measure, MultiRadiancemeterMeasure):
        inside = shape.contains(measure.origins)

        if all(inside):
            return True

        elif not any(inside):
            return False

        else:
            raise ValueError(
                "Inconsistent placement of MultiRadiancemeterMeasure origins. "
                "Origins must lie either all inside or all outside of the "
                "atmosphere."
            )

    elif isinstance(measure, AbstractDistantMeasure):
        # Note: This will break if the user makes something weird such as using
        # a large offset value which would put some origins outside and others
        # inside the atmosphere shape
        return not measure.is_distant()

    elif isinstance(measure, RadiancemeterMeasure):
        return shape.contains(measure.origin)

    else:
        # Note: This will likely break if a new measure type is added
        return shape.contains(measure.origin)


def resolve_integrator(
    integrator: Integrator | AUTO,
    measures: Sequence[Measure],
    default: type[Integrator],
) -> Integrator:
    """
    Select an integrator if none is specified and check that it is compatible
    with measures.

    Parameters
    ----------
    integrator : .Integrator or AUTO
        User-specified integrator.

    measures : sequence of .Measure
        Measures of the experiment.

    default : type
        Integrator type used by default for passive measures.

    Returns
    -------
    .Integrator

    Raises
    ------
    ValueError
        If a :class:`.LidarMeasure` is used with other measures or with an
        integrator other than :class:`.LidarIntegrator`, or if a
        :class:`.LidarIntegrator` is used without a :class:`.LidarMeasure`.
    """
    has_lidar = any(isinstance(measure, LidarMeasure) for measure in measures)

    if has_lidar and len(measures) > 1:
        raise ValueError("A LidarMeasure must be the only measure of an experiment.")

    if integrator is AUTO:
        return LidarIntegrator() if has_lidar else default()

    if has_lidar != isinstance(integrator, LidarIntegrator):
        raise ValueError(
            "LidarMeasure and LidarIntegrator must be used together, got "
            f"{type(integrator).__name__} with measures "
            f"{[type(measure).__name__ for measure in measures]}"
        )

    return integrator


def surface_converter(value: dict | Surface | BSDF) -> Surface:
    """
    Attempt to convert the surface specification into a surface type.

    Surfaces can be defined purely by their BSDF, in which case Eradiate will
    define a rectangular surface and attach that BSDF to it.
    """
    if isinstance(value, dict):
        try:
            # First, attempt conversion to BSDF
            value = bsdf_factory.convert(value)
        except ValueError:  # Type ID could not be found in BSDF factory registry
            # Attempt conversion to Surface
            return surface_factory.convert(value)

    # If we make it to this point, it means that dict conversion has been
    # performed with success
    if isinstance(value, BSDF):
        return BasicSurface(
            shape=RectangleShape(),
            bsdf=value,
        )

    return value


def check_geometry_atmosphere(
    geometry: SceneGeometry, atmosphere: MolecularAtmosphere
) -> None:
    """
    Check that the experiment geometry is compatible with the vertical extent of
    the molecular atmosphere.

    Parameters
    ----------
    geometry : SceneGeometry
        An experiment geometry.

    atmosphere : MolecularAtmosphere
        A molecular atmosphere.

    Raises
    ------
    ValueError
        If the geometry vertical extent exceeds the atmosphere vertical
        extent.
    """

    radprops_zbounds = atmosphere.radprops_profile.zbounds
    geometry_zbounds = geometry.grid.levels[[0, -1]]
    suggested_solution = (
        "Try to set the experiment geometry so that it does not go beyond "
        "the vertical extent of the molecular atmosphere."
    )
    if (geometry_zbounds[0] < radprops_zbounds[0]) or (
        geometry_zbounds[1] > radprops_zbounds[1]
    ):
        raise ValueError(
            "Attributes 'geometry' and 'atmosphere' are incompatible: "
            f"'geometry.grid' bounds ({geometry_zbounds}) go beyond the "
            f"bounds of 'atmosphere.radprops_profile.zbounds' ({radprops_zbounds}). "
            f"{suggested_solution}"
        )


def log_piecewise_not_compatible(
    atmosphere: Atmosphere | None, integrator: Integrator
) -> None:
    """
    Log if the atmosphere uses a piecewise medium and the integrator does
    not use the corresponding optimization.
    """

    if (
        isinstance(atmosphere, AbstractHeterogeneousAtmosphere)
        and atmosphere.is_piecewise
        and not integrator.uses_eo_medium_api
    ):
        logger.debug(
            "%s does not use medium tracking: the piecewise medium falls back "
            "to its global majorant",
            type(integrator).__name__,
        )


def warn_ignored_extremum(
    atmosphere: Atmosphere | None, integrator: Integrator
) -> None:
    """
    Warn if the atmosphere requests an extremum structure that will not be
    used, either because its medium is piecewise or because the integrator
    cannot consume it.

    Parameters
    ----------
    atmosphere : Atmosphere
        The scene's atmosphere configuration.

    integrator : Integrator
        The resolved (non-``AUTO``) integrator.
    """
    if not isinstance(atmosphere, AbstractHeterogeneousAtmosphere) or (
        atmosphere.extremum_resolution == (1, 1, 1)
    ):
        return

    if not integrator.uses_eo_medium_api:
        msg = (
            "Extremum structures are not compatible with "
            f"{type(integrator).__name__} and will be ignored; set the "
            "integrator to EOVolpathIntegrator to use them."
        )
    elif atmosphere.is_piecewise:
        msg = (
            "Extremum structures are not used by piecewise media and will be "
            "ignored; set 'force_majorant=True' to use them."
        )
    else:
        return

    warnings.warn(UserWarning(msg), stacklevel=3)


def check_path_compatible(atmosphere: Atmosphere | None) -> tuple[bool, str]:
    """
    Check if the scene is compatible with the ``path`` integrator.

    Parameters
    ----------
    atmosphere : Atmosphere
        The scene's atmosphere configuration.

    Returns
    -------
    tuple[bool, str]
        Path compatible flag and an exception message if the flag is not raised.
        The message is empty if the flag is raised.
    """

    if atmosphere is not None:
        debug_message = (
            "You have an atmosphere in your scene, prefer using the Path Integrator."
        )
        return False, debug_message

    return True, ""
