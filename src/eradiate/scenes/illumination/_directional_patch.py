from __future__ import annotations

import attrs

from ._core import AbstractDirectionalIllumination, _medium_template
from ..core import BoundingBox, NodeSceneElement
from ...attrs import define, documented
from ...units import unit_context_kernel as uck


@define(eq=False, slots=False)
class DirectionalPatchIllumination(AbstractDirectionalIllumination):
    """
    Directional patch illumination scene element [``directionalpatch``].

    This illumination source emits directional radiation from a horizontal
    rectangle, the :attr:`patch`. The illumination direction is determined by
    zenith and azimuth angles following the Earth observation convention.

    Notes
    -----
    Currently only compatible with the :class:`.PAccumulatorIntegrator`.
    """

    # --------------------------------------------------------------------------
    #                           Fields and properties
    # --------------------------------------------------------------------------

    patch: BoundingBox | None = documented(
        attrs.field(
            default=None,
            converter=attrs.converters.optional(BoundingBox.convert),
            validator=attrs.validators.optional(
                attrs.validators.instance_of(BoundingBox)
            ),
        ),
        doc="Horizontal rectangle from which rays are emitted, given as a "
        "bounding box whose corners have the same z (the emission altitude). "
        "If unset, :class:`.AccumulatorExperiment` sets it to its periodic box "
        "laterally, at the top of the atmosphere.",
        type=":class:`.BoundingBox` or None",
        init_type=":class:`.BoundingBox`, dict, tuple, or array-like, optional",
        default="None",
    )

    @patch.validator
    def _patch_validator(self, attribute, value):
        if value is not None and value.min[2] != value.max[2]:
            raise ValueError(
                f"while validating {attribute.name}: the corners must have the "
                f"same z (the emission altitude), got {value.min} and {value.max}"
            )

    # --------------------------------------------------------------------------
    #                       Kernel dictionary generation
    # --------------------------------------------------------------------------

    @property
    def template(self) -> dict:
        result = {
            "type": "directionalpatch",
            "to_world": self._to_world,
            **_medium_template(self.id),
        }

        if self.patch is not None:
            result["patch_min"] = self.patch.min.m_as(uck.get("length"))
            result["patch_max"] = self.patch.max.m_as(uck.get("length"))

        return result

    @property
    def objects(self) -> dict[str, NodeSceneElement]:
        result = {"irradiance": self.irradiance}
        return result
