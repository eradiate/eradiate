from __future__ import annotations

from ._core import Measure
from ...attrs import define


@define(eq=False, slots=False)
class NullMeasure(Measure):
    """
    Null measure scene element [``null``].

    This measure records nothing: it only supplies a spectral response
    function, a sample count and a sampler to integrators whose results are
    recorded by accumulators (see :class:`.PAccumulatorIntegrator`).
    """

    @property
    def film_resolution(self) -> tuple[int, int]:
        # Inherit docstring
        return (1, 1)

    @property
    def kernel_type(self) -> str:
        # Inherit docstring
        return "nullsensor"

    @property
    def template(self) -> dict:
        # Inherit docstring
        # The kernel plugin sets its own film and accepts no other
        return {
            "type": self.kernel_type,
            "id": self.sensor_id,
            "sampler.type": self.sampler,
            "sampler.sample_count": self.spp,
        }
