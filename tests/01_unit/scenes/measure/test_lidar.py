import mitsuba as mi
import numpy as np
import pytest

from eradiate import unit_registry as ureg
from eradiate.exceptions import UnsupportedModeError
from eradiate.scenes.core import traverse
from eradiate.scenes.measure import LidarMeasure, measure_factory
from eradiate.testing.types import check_scene_element


def test_lidar_construct(mode_mono_double):
    measure = measure_factory.convert({"type": "lidar"})
    assert isinstance(measure, LidarMeasure)
    check_scene_element(measure, mi.Sensor)
    check_scene_element(measure.receiver, mi.Emitter)


def test_lidar_single_precision(mode_mono_single):
    with pytest.raises(UnsupportedModeError):
        LidarMeasure()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": [0, 0, 1000]},
        {"up": [0, 0, 1]},
        {"range_min": 10.0, "range_max": 10.0},
        {"range_bins": 0},
        {"batches": 1},
        {"fov": 0.0},
        {"divergence": -1.0},
        {"polarization": [1, 1, 1, 0]},
        {"polarization": [1, 0, 0]},
        {"srf": "sentinel_2a-msi-4"},
    ],
    ids=str,
)
def test_lidar_invalid(mode_mono_double, kwargs):
    with pytest.raises(ValueError):
        LidarMeasure(**kwargs)


def test_lidar_horizontal_up(mode_mono_double):
    """The default up vector is valid for any pointing direction."""
    measure = LidarMeasure(origin=[0, 0, 0], target=[0, 1, 0])
    np.testing.assert_array_equal(measure.up, [0, 0, 1])


def test_lidar_template(mode_mono_double):
    measure = LidarMeasure(
        range_min=1.0 * ureg.km,
        range_max=2.0 * ureg.km,
        range_bins=10,
        batches=4,
        divergence=1.0 * ureg.mrad,
        fov=2.0 * ureg.mrad,
        aperture_area=100.0 * ureg.cm**2,
        polarization=[2, 0, 2, 0],
    )
    assert measure.film_resolution == (10, 8)
    np.testing.assert_allclose(measure.range_edges.m_as("km"), np.linspace(1, 2, 11))

    kdict = traverse(measure)[0].data
    assert kdict["type"] == "laserbeam"
    assert kdict["shutter_open"] == 1000.0
    assert kdict["shutter_close"] == 2000.0
    np.testing.assert_allclose(kdict["divergence"], np.rad2deg(1e-3))
    np.testing.assert_allclose(np.array(kdict["polarization"]), [0, 1, 0])

    receiver = measure.receiver
    np.testing.assert_allclose(receiver.template["cutoff_angle"], np.rad2deg(1e-3))
    np.testing.assert_allclose(receiver.intensity.value.m, 0.01)


def test_lidar_film_polarized(mode_mono_polarized_double):
    assert LidarMeasure(range_bins=10, batches=4).film_resolution == (10, 32)
