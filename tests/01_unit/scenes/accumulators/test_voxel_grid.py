import mitsuba as mi
import pytest

from eradiate.scenes.accumulators import (
    AbsorbedFluxAccumulator,
    CountAccumulator,
    VoxelFluxAccumulator,
    accumulator_factory,
)
from eradiate.scenes.core import get_factory
from eradiate.testing.types import check_scene_element
from eradiate.units import unit_context_kernel as uck
from eradiate.units import unit_registry as ureg


@pytest.mark.parametrize(
    "cls", [AbsorbedFluxAccumulator, CountAccumulator, VoxelFluxAccumulator]
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "id": "foo",
            "lpe": "<S,leaf>.*L",
            "min_depth": 1,
            "max_depth": 3,
            "voxel_resolution": [1, 2, 3],
            "bounding_box": {"min": [-1, -1, -1], "max": [1, 1, 1]},
        },
        {"bounding_box": {"center": [0, 0, 0], "edges": [1, 1, 1]}},
    ],
    ids=["no_args", "all", "bbox_center"],
)
def test_voxel_grid_accumulator(modes_all_double, cls, kwargs):
    accumulator = cls(**kwargs)
    mi_obj = check_scene_element(accumulator, mi.Accumulator).obj

    # Fields are forwarded to the kernel
    if "id" in kwargs:
        assert mi_obj.id() == kwargs["id"]
    assert mi_obj.lpe() == kwargs.get("lpe", ".*L")
    assert mi_obj.min_depth() == kwargs.get("min_depth", 0)
    assert mi_obj.max_depth() == kwargs.get("max_depth", 2**32 - 1)

    # Declared coordinates match the shape of kernel data
    shape = tuple(len(x[1]) for x in accumulator.tensor_to_dataarray.values())
    assert mi_obj.develop().shape == shape


@pytest.mark.parametrize("type", ["absorbedflux", "count", "voxelflux"])
def test_accumulator_factory(mode_mono, type):
    assert get_factory("accumulator") is accumulator_factory
    assert accumulator_factory.convert({"type": type}).kernel_type == type


@pytest.mark.parametrize(
    "kwargs",
    [
        {"voxel_resolution": [1, 0, 1]},
        {"voxel_resolution": [1, 1]},
    ],
)
def test_voxel_grid_accumulator_invalid(mode_mono, kwargs):
    with pytest.raises(ValueError):
        CountAccumulator(**kwargs)


def test_flux_units(mode_mono):
    # Fluxes are spectral and expressed in kernel units
    assert AbsorbedFluxAccumulator().var[1]["units"] == "W / nm"

    with uck.override(irradiance="kW/m^2/nm"):
        units = ureg.Unit(VoxelFluxAccumulator().var[1]["units"])
        assert units == ureg.Unit("kW/nm")
