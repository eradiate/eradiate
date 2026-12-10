import mitsuba as mi
import pytest

from eradiate.scenes.integrators import PAccumulatorIntegrator
from eradiate.testing.types import check_scene_element


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "max_depth": 10,
            "rr_depth": 5,
            "periodic_box": {"center": [0, 0, 0], "edges": [10, 10, 10]},
        },
        {
            "max_depth": 10,
            "rr_depth": 5,
        },
    ],
    ids=["noargs", "args", "args_no_pbox"],
)
def test_paccumulator_construct(modes_all, kwargs):
    # Construction succeed
    integrator = PAccumulatorIntegrator(**kwargs)
    check_scene_element(integrator, mi.Integrator)
