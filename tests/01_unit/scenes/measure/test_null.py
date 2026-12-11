import mitsuba as mi

from eradiate.scenes.measure import NullMeasure, measure_factory
from eradiate.testing.types import check_scene_element


def test_null(modes_all_double):
    measure = measure_factory.convert(
        {"type": "null", "id": "foo", "spp": 16, "sampler": "stratified"}
    )
    assert isinstance(measure, NullMeasure)

    mi_obj = check_scene_element(measure, mi.Sensor).obj
    assert mi_obj.id() == "foo"
    assert mi_obj.sampler().sample_count() == 16
