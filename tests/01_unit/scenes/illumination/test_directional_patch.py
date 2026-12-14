import mitsuba as mi
import pytest

from eradiate.contexts import KernelContext
from eradiate.kernel import mi_load_dict
from eradiate.scenes.core import traverse
from eradiate.scenes.illumination import DirectionalPatchIllumination
from eradiate.testing.types import check_scene_element

PATCH = {"min": [-1, -1, 1], "max": [1, 1, 1]}


@pytest.mark.parametrize(
    "tested",
    [
        {"patch": PATCH},
        {"zenith": 1.0, "azimuth": 2.0, "patch": PATCH},
    ],
    ids=["patch", "args"],
)
def test_directional_patch_kernel_dict(modes_all_double, tested):
    # The associated kernel dict is correctly formed and can be loaded
    illumination = DirectionalPatchIllumination(**tested)
    check_scene_element(illumination, mi_cls=mi.Emitter)


def test_directional_patch_invalid(mode_mono):
    # The patch must be horizontal
    with pytest.raises(ValueError, match="same z"):
        DirectionalPatchIllumination(patch={"min": [-1, -1, 0], "max": [1, 1, 1]})

    # The kernel requires a patch
    with pytest.raises(RuntimeError, match="patch_min"):
        mi_load_dict(
            traverse(DirectionalPatchIllumination())[0].render(KernelContext())
        )
