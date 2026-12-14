import mitsuba as mi
import numpy as np
import pytest

from eradiate import KernelContext
from eradiate.kernel import (
    KernelSceneParameterFlags,
    KernelSceneParameterMap,
    MitsubaObjectWrapper,
    SceneParameter,
    SearchSceneParameter,
    mi_load_dict,
    mi_render,
    mi_traverse,
)
from eradiate.spectral.index import SpectralIndex
from eradiate.units import unit_registry as ureg

SCENE_DICTS = {
    "referenced_bsdf": {
        "type": "scene",
        "bsdf": {"type": "diffuse", "id": "my_bsdf"},
        # Leading underscores ensures that shapes will be traverse first
        "_rectangle_1": {
            "type": "arectangle",
            "bsdf": {"type": "ref", "id": "my_bsdf"},
        },
        "_rectangle_2": {
            "type": "arectangle",
            "bsdf": {"type": "ref", "id": "my_bsdf"},
        },
        "_disk_1": {
            "type": "disk",
            "bsdf": {"type": "ref", "id": "my_bsdf"},
        },
        "_disk_2": {
            "type": "disk",
            "bsdf": {"type": "diffuse"},
        },
    },
    "aliases": {
        "type": "scene",
        "bsdf": {"type": "diffuse", "id": "diffuse_1"},
        "_rectangle_1": {
            "type": "arectangle",
            "bsdf": {"type": "ref", "id": "diffuse_1"},
        },
        "_rectangle_2": {
            "type": "arectangle",
            "bsdf": {"type": "diffuse", "id": "diffuse_2"},
        },
    },
}


def test_search_scene_parameter(mode_mono):
    mi_scene = mi_load_dict(
        {
            "type": "scene",
            "bsdf": {"type": "diffuse", "id": "my_bsdf"},
            "rectangle_1": {
                "type": "arectangle",
                "bsdf": {"type": "ref", "id": "my_bsdf"},
            },
            "rectangle_2": {
                "type": "arectangle",
                "bsdf": {"type": "ref", "id": "my_bsdf"},
            },
            "disk_1": {
                "type": "disk",
                "bsdf": {"type": "ref", "id": "my_bsdf"},
            },
            "disk_2": {
                "type": "disk",
                "bsdf": {"type": "diffuse"},
            },
        }
    )

    search = SearchSceneParameter(
        node_type=mi.BSDF, node_id="my_bsdf", parameter_relpath="reflectance.value"
    )

    for shape in mi_scene.shapes():
        path = shape.id()
        assert search(shape.bsdf(), path) == (
            f"{path}.reflectance.value" if path != "disk_2" else None
        )


def test_mi_traverse_lookup(mode_mono):
    mi_scene = mi_load_dict(
        {
            "type": "scene",
            "bsdf": {"type": "diffuse", "id": "my_bsdf"},
            "rectangle_1": {
                "type": "arectangle",
                "bsdf": {"type": "ref", "id": "my_bsdf"},
            },
            "rectangle_2": {
                "type": "arectangle",
                "bsdf": {"type": "ref", "id": "my_bsdf"},
            },
            "disk_1": {
                "type": "disk",
                "bsdf": {"type": "ref", "id": "my_bsdf"},
            },
            "disk_2": {
                "type": "disk",
                "bsdf": {"type": "diffuse"},
            },
        }
    )

    umap_template = KernelSceneParameterMap(
        {
            "my_bsdf.reflectance.value": SceneParameter(
                func=lambda x: x,
                flags=KernelSceneParameterFlags.ALL,
                search=SearchSceneParameter(
                    node_type=mi.BSDF,
                    node_id="my_bsdf",
                    parameter_relpath="reflectance.value",
                ),
            )
        }
    )

    mi_wrapper = mi_traverse(mi_scene, umap_template)

    # Traversal succeeds
    assert isinstance(mi_wrapper, MitsubaObjectWrapper)

    # Parameter map is correctly extracted
    assert set(mi_wrapper.parameters.keys()) == {
        "allow_thread_reordering",
        "my_bsdf.reflectance.value",
        "disk_1.to_world",
        "disk_1.silhouette_sampling_weight",
        "disk_2.bsdf.reflectance.value",
        "disk_2.to_world",
        "disk_2.silhouette_sampling_weight",
        "rectangle_1.to_world",
        "rectangle_1.silhouette_sampling_weight",
        "rectangle_2.to_world",
        "rectangle_2.silhouette_sampling_weight",
    }

    # Parameter ID should be resolved in accordance with the declared lookup strategy
    assert (
        mi_wrapper.umap_template["my_bsdf.reflectance.value"].parameter_id
        == "my_bsdf.reflectance.value"
    )


@pytest.mark.parametrize(
    "scene_dict, name_id_override, expected",
    [
        (
            "aliases",
            None,
            {
                "allow_thread_reordering",
                "_rectangle_1.silhouette_sampling_weight",
                "_rectangle_1.to_world",
                "_rectangle_2.bsdf.reflectance.value",
                "_rectangle_2.silhouette_sampling_weight",
                "_rectangle_2.to_world",
                "diffuse_1.reflectance.value",
            },
        ),
        (
            "aliases",
            "diffuse_2",
            {
                "allow_thread_reordering",
                "_rectangle_1.silhouette_sampling_weight",
                "_rectangle_1.to_world",
                "_rectangle_2.silhouette_sampling_weight",
                "_rectangle_2.to_world",
                "diffuse_1.reflectance.value",
                "diffuse_2.reflectance.value",
            },
        ),
    ],
    ids=["referenced_bsdf-no_override", "referenced_bsdf-selected_override"],
)
def test_mi_traverse_name_id_override(
    mode_mono, scene_dict, name_id_override, expected
):
    mi_scene = mi_load_dict(SCENE_DICTS[scene_dict])

    mi_wrapper = mi_traverse(mi_scene, name_id_override=name_id_override)
    assert isinstance(mi_wrapper.parameters, mi.SceneParameters)
    assert set(mi_wrapper.parameters.keys()) == expected


def test_mi_traverse_multi_parent_update(mode_mono):
    # "my_bsdf" is referenced by three shapes: updating it must notify all of
    # them, not just the first one encountered during traversal.
    mi_scene = mi_load_dict(SCENE_DICTS["referenced_bsdf"])
    mi_wrapper = mi_traverse(mi_scene)

    out = mi_wrapper.parameters.update({"my_bsdf.reflectance.value": 0.3})
    updated = {node.id(): keys for node, keys in out if node.id()}

    for shape_id in ("_rectangle_1", "_rectangle_2", "_disk_1"):
        assert "bsdf" in updated[shape_id]

    # "_disk_2" has its own, unrelated BSDF and must not be notified
    assert "_disk_2" not in updated


class TestMiRender:
    def test_context_loop(self, mode_mono):
        mi_scene = mi_load_dict(
            {
                "type": "scene",
                "rectangle": {
                    "type": "arectangle",
                    "bsdf": {"type": "diffuse", "id": "my_bsdf"},
                },
                "sensor": {
                    "type": "distant",
                    "film": {"type": "hdrfilm", "width": 1, "height": 1},
                    "direction": [0, 0, -1],
                    "target": [0, 0, 0],
                },
                "illumination": {
                    "type": "directional",
                    "direction": [0, 0, -1],
                    "irradiance": 1.0,
                },
                "integrator": {"type": "path"},
            }
        )

        umap_template = KernelSceneParameterMap(
            {
                "my_bsdf.reflectance.value": SceneParameter(
                    func=lambda ctx: ctx.kwargs["r"],
                    flags=KernelSceneParameterFlags.ALL,
                    search=SearchSceneParameter(
                        node_type=mi.BSDF,
                        node_id="my_bsdf",
                        parameter_relpath="reflectance.value",
                    ),
                )
            }
        )

        mi_wrapper = mi_traverse(mi_scene, umap_template)

        reflectances = [0.0, 0.5, 1.0]
        wavelengths = [400.0, 500.0, 600.0] * ureg.nm

        result = mi_render(
            mi_wrapper,
            ctxs=[
                KernelContext(si=SpectralIndex.new(w=w), kwargs={"r": r})
                for (r, w) in zip(reflectances, wavelengths)
            ],
        )

        assert isinstance(result, dict)

        expected = []
        actual = []
        for _, (r, w) in enumerate(zip(reflectances, wavelengths)):
            siah = SpectralIndex.new(w=w).as_hashable
            bitmap, _ = result[siah]["sensor"]
            assert isinstance(bitmap, mi.Bitmap)
            expected.append(r / np.pi)
            actual.append(np.squeeze(bitmap))

        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_multisensor(self, mode_mono):
        mi_scene = mi_load_dict(
            {
                "type": "scene",
                "rectangle": {
                    "type": "arectangle",
                    "bsdf": {"type": "diffuse", "id": "my_bsdf"},
                },
                "sensor1": {
                    "type": "distant",
                    "film": {"type": "hdrfilm", "width": 1, "height": 1},
                    "direction": [0, 0, -1],
                    "target": [0, 0, 0],
                },
                "sensor2": {
                    "type": "distant",
                    "film": {"type": "hdrfilm", "width": 1, "height": 1},
                    "direction": [0, 0, -1],
                    "target": [0, 0, 0],
                },
                "illumination": {
                    "type": "directional",
                    "direction": [0, 0, -1],
                    "irradiance": 1.0,
                },
                "integrator": {"type": "path"},
            }
        )

        umap_template = KernelSceneParameterMap(
            {
                "my_bsdf.reflectance.value": SceneParameter(
                    func=lambda ctx: ctx.kwargs["r"],
                    flags=KernelSceneParameterFlags.ALL,
                    search=SearchSceneParameter(
                        node_type=mi.BSDF,
                        node_id="my_bsdf",
                        parameter_relpath="reflectance.value",
                    ),
                )
            }
        )

        mi_wrapper = mi_traverse(mi_scene, umap_template)

        reflectances = [0.0, 0.5, 1.0]
        wavelengths = [400.0, 500.0, 600.0] * ureg.nm
        active_sensors = [(0, 1), (0,), (1,)]

        result = mi_render(
            mi_wrapper,
            ctxs=[
                KernelContext(
                    si=SpectralIndex.new(w=w), active_sensors=s, kwargs={"r": r}
                )
                for (r, w, s) in zip(reflectances, wavelengths, active_sensors)
            ],
        )

        # The result must be a nested dict with one level-one element per wavelength,
        # and one level-two element per active sensor
        assert isinstance(result, dict)
        assert np.allclose(list(result.keys()), [w.m for w in wavelengths])

        for spectral_key, sensor_keys in [
            (400.0, ["sensor1", "sensor2"]),
            (500.0, ["sensor1"]),
            (600.0, ["sensor2"]),
        ]:
            assert set(result[spectral_key].keys()) == set(sensor_keys)
            assert all(
                isinstance(result[spectral_key][sensor_key][0], mi.Bitmap)
                for sensor_key in sensor_keys
            )

    def test_accumulators(self, mode_mono):
        """Accumulator data are stored next to the bitmap of each sensor."""
        pbox = {"pbox_min": [-1, -1, -1], "pbox_max": [1, 1, 1]}
        mi_scene = mi_load_dict(
            {
                "type": "scene",
                "rectangle": {"type": "rectangle"},
                "illumination": {
                    "type": "directionalpatch",
                    "direction": [0, 0, -1],
                    "patch_min": [-1, -1, 1],
                    "patch_max": [1, 1, 1],
                },
                "sensor1": {"type": "nullsensor"},
                "sensor2": {"type": "nullsensor"},
                "integrator": {"type": "paccumulator", **pbox},
                "foo": {"type": "count"},
                "bar": {"type": "absorbedflux"},
            }
        )
        ctx = KernelContext(spp={0: 10, 1: 20})
        result = mi_render(mi_traverse(mi_scene), ctxs=[ctx])[ctx.si.as_hashable]

        assert set(result) == {
            f"{sensor}{accumulator}"
            for sensor in ["sensor1", "sensor2"]
            for accumulator in ["", "/foo", "/bar"]
        }
        for key, (data, spp) in result.items():
            assert isinstance(data, np.ndarray if "/" in key else mi.Bitmap)
            assert spp == (10 if key.startswith("sensor1") else 20)

    def test_spp_override_restored(self, mode_mono):
        """Sample count overrides do not leak into the scene's sampler."""
        mi_scene = mi_load_dict(
            {
                "type": "scene",
                "sensor": {
                    "type": "distant",
                    "film": {"type": "hdrfilm", "width": 1, "height": 1},
                    "sampler": {"type": "independent", "sample_count": 8},
                },
                "integrator": {"type": "path"},
            }
        )
        mi_wrapper = mi_traverse(mi_scene)
        sampler = mi_scene.sensors()[0].sampler()

        result = mi_render(mi_wrapper, ctxs=[KernelContext(spp={0: 3})])
        assert next(iter(result.values()))["sensor"][1] == 3
        assert sampler.sample_count() == 8
        result = mi_render(mi_wrapper, ctxs=[KernelContext()], spp=5)
        assert next(iter(result.values()))["sensor"][1] == 5
        assert sampler.sample_count() == 8
        result = mi_render(mi_wrapper, ctxs=[KernelContext()])
        assert next(iter(result.values()))["sensor"][1] == 8
