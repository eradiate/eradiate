import mitsuba as mi
import pytest

from eradiate.contexts import KernelContext
from eradiate.kernel import mi_load_dict
from eradiate.scenes.core import traverse
from eradiate.scenes.illumination import IsotropicPatchIllumination
from eradiate.testing.types import check_scene_element

PATCH = {"min": [-1, -1, 1], "max": [1, 1, 1]}


@pytest.mark.parametrize(
    "tested",
    [
        {"patch": PATCH},
        {"patch": PATCH, "radiance": 2.0},
    ],
    ids=["patch", "args"],
)
def test_isotropic_patch_kernel_dict(modes_all_double, tested):
    # The associated kernel dict is correctly formed and can be loaded
    illumination = IsotropicPatchIllumination(**tested)
    check_scene_element(illumination, mi_cls=mi.Emitter)


def test_isotropic_patch_invalid(mode_mono):
    # The patch must be horizontal
    with pytest.raises(ValueError, match="same z"):
        IsotropicPatchIllumination(patch={"min": [-1, -1, 0], "max": [1, 1, 1]})

    # The kernel requires a patch
    with pytest.raises(RuntimeError, match="patch_min"):
        mi_load_dict(traverse(IsotropicPatchIllumination())[0].render(KernelContext()))

    # The emitted quantity is a radiance
    with pytest.raises(ValueError):
        IsotropicPatchIllumination(patch=PATCH, radiance={"type": "solar_irradiance"})
