from __future__ import annotations

import attrs

from ._core import Illumination, _medium_template
from ..core import BoundingBox, NodeSceneElement
from ..spectra import Spectrum, spectrum_factory
from ...attrs import define, documented
from ...units import unit_context_kernel as uck
from ...validators import has_quantity


@define(eq=False, slots=False)
class IsotropicPatchIllumination(Illumination):
    """
    Isotropic patch illumination scene element [``isotropicpatch``].

    This illumination source emits radiation from a horizontal rectangle, the
    :attr:`patch`, in the downwelling hemisphere isotropically: it is a
    Lambertian emitter of uniform :attr:`radiance`.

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

    radiance: Spectrum = documented(
        attrs.field(
            default=1.0,
            converter=spectrum_factory.converter("radiance"),
            validator=[
                attrs.validators.instance_of(Spectrum),
                has_quantity("radiance"),
            ],
        ),
        doc="Emitted radiance spectrum. Must be a radiance spectrum "
        "(in W/m²/sr/nm or compatible units). "
        "Can be initialized with a dictionary processed by "
        ":meth:`.SpectrumFactory.convert`.",
        type=":class:`~eradiate.scenes.spectra.Spectrum`",
        init_type=":class:`~eradiate.scenes.spectra.Spectrum` or dict or float",
        default="1.0 ucc[radiance]",
    )

    # --------------------------------------------------------------------------
    #                       Kernel dictionary generation
    # --------------------------------------------------------------------------

    @property
    def template(self) -> dict:
        result = {
            "type": "isotropicpatch",
            **_medium_template(self.id),
        }

        if self.patch is not None:
            result["patch_min"] = self.patch.min.m_as(uck.get("length"))
            result["patch_max"] = self.patch.max.m_as(uck.get("length"))

        return result

    @property
    def objects(self) -> dict[str, NodeSceneElement]:
        result = {"radiance": self.radiance}
        return result
