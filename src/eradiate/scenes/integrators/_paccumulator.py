from __future__ import annotations

import attrs

from ._core import Integrator
from ..core import BoundingBox
from ...attrs import define, documented
from ...units import unit_context_kernel as uck


@define(eq=False, slots=False)
class PAccumulatorIntegrator(Integrator):
    """
    A thin interface to the particle accumulator kernel plugin [``paccumulator``].

    This integrator samples paths using random walks starting from the emitter.
    It supports multiple scattering and accounts for volume interactions.
    The values it accumulates depend on the scene's accumulators.

    Warnings
    --------
    Moment estimation is not yet implemented.
    """

    max_depth: int | None = documented(
        attrs.field(default=None, converter=attrs.converters.optional(int)),
        doc="Longest path depth in the generated measure data (where -1 "
        "corresponds to ∞). A value of 1 will display only visible emitters. 2 "
        "computes only direct illumination (no multiple scattering), etc. If "
        "unset, the kernel default value (-1) is used.",
        type="int or None",
        init_type="int, optional",
    )

    rr_depth: int | None = documented(
        attrs.field(default=None, converter=attrs.converters.optional(int)),
        doc="Minimum path depth after which the implementation starts applying "
        "the Russian roulette path termination criterion. If unset, the kernel "
        "default value (5) is used.",
        type="int or None",
        init_type="int, optional",
    )

    periodic_box: BoundingBox | None = documented(
        attrs.field(
            default=None,
            converter=attrs.converters.optional(BoundingBox.convert),
        ),
        doc="Periodic box: one cell of a laterally periodic slab, defined by "
        "its min and max along the z axis. Inside the slab, rays see the "
        "surfaces within the box repeated laterally. Above and below it, they "
        "see the scene as it is. Atmospheric periodicity is not accounted for, "
        "it must be done directly with its `repeat` parameter.",
        type=":class:`.BoundingBox` or None",
        init_type=":class:`.BoundingBox`, dict, tuple, or array-like, optional",
        default=None,
    )

    def __attrs_post_init__(self):
        if self.moment:
            raise NotImplementedError(
                "The paccumulator does not implement moment estimation yet."
            )

    @property
    def uses_eo_medium_api(self) -> bool:
        """
        Returns
        -------
        bool
            Flags whether the integrator uses the medium API that allows the use
            of extremum structures and piecewise media.
        """
        return True

    @property
    def kernel_type(self) -> str:
        return "paccumulator"

    @property
    def template(self) -> dict:
        result = {"type": self.kernel_type}

        if self.timeout is not None:
            result["timeout"] = self.timeout
        if self.max_depth is not None:
            result["max_depth"] = self.max_depth
        if self.rr_depth is not None:
            result["rr_depth"] = self.rr_depth

        if self.periodic_box is not None:
            result["pbox_min"] = self.periodic_box.min.m_as(uck.get("length"))
            result["pbox_max"] = self.periodic_box.max.m_as(uck.get("length"))

        return result
