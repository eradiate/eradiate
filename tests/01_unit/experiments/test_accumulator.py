import attrs
import numpy as np
import pytest
import xarray as xr

import eradiate
from eradiate.attrs import AUTO
from eradiate.experiments import AccumulatorExperiment
from eradiate.scenes.accumulators import CountAccumulator
from eradiate.scenes.biosphere import DiscreteCanopy
from eradiate.units import unit_registry as ureg

BOX = {"min": [-5, -5, -1], "max": [5, 5, 3]}
VOXEL_DIMS = ["x_index", "y_index", "z_index"]


def make_canopy():
    return DiscreteCanopy.homogeneous(
        lai=1.0,
        leaf_radius=0.1 * ureg.m,
        l_horizontal=10.0 * ureg.m,
        l_vertical=2.0 * ureg.m,
    )


def make_experiment(**kwargs):
    kwargs = {
        "atmosphere": None,
        "periodic_box": BOX,
        "illumination": {"type": "directionalpatch"},
        "surface": {"type": "lambertian", "reflectance": 0.3},
        "accumulators": [{"type": "absorbedflux"}],
        "measures": {"type": "null", "spp": 1000},
        **kwargs,
    }
    return AccumulatorExperiment(**kwargs)


def test_accumulator_experiment_accumulators(mode_mono):
    # Accumulators are scene objects and keep their ID, if any
    exp = make_experiment(
        accumulators=[
            {"type": "count", "id": "foo"},
            {"type": "count", "id": "bar"},
            CountAccumulator(),
        ],
    )
    ids = ["foo", "bar", "count_0"]
    assert [x.id for x in exp.accumulators] == ids
    assert [x.id for x in attrs.evolve(exp).accumulators] == ids
    exp.init()
    assert {x.id() for x in exp.mi_scene.obj.accumulators()} == set(ids)

    # Generated IDs do not conflict with those set by the user
    exp = make_experiment(
        accumulators=[
            {"type": "count"},
            {"type": "count"},
            {"type": "voxelflux"},
            {"type": "count", "id": "count_1"},
        ]
    )
    ids = [x.id for x in exp.accumulators]
    assert ids == ["count_0", "count_2", "voxelflux_0", "count_1"]

    # IDs must be unique, including across types
    with pytest.raises(ValueError, match="duplicate accumulator ids"):
        make_experiment(
            accumulators=[
                {"type": "count", "id": "a"},
                {"type": "voxelflux", "id": "a"},
            ]
        )

    # A count accumulator is added by default
    assert [x.id for x in AccumulatorExperiment().accumulators] == ["count_0"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"measures": {"type": "mdistant"}},
        {"integrator": {"type": "volpath"}},
    ],
)
def test_accumulator_experiment_unsupported(mode_mono, kwargs):
    with pytest.raises(TypeError):
        make_experiment(**kwargs)


def test_accumulator_experiment_tags(mode_mono):
    kwargs = {"canopy": make_canopy()}

    # Patterns are expanded, IDs are passed unchanged
    exp = make_experiment(
        tags={"leaf": "bsdf_*", "soil": ["surface_bsdf"]},
        accumulators=[{"type": "absorbedflux", "lpe": "(<S,leaf>|<S,soil>).*L"}],
        **kwargs,
    )
    leaf_bsdfs = {k.split(".")[0] for k in exp.kdict_base() if k.startswith("bsdf_")}
    assert leaf_bsdfs
    leaf, soil = exp.kdict_full()["tags"].split(";")
    assert set(leaf.removeprefix("leaf:").split(",")) == leaf_bsdfs
    assert soil == "soil:surface_bsdf"
    exp.init()

    # Patterns also apply to objects added with the expert interface
    exp = make_experiment(
        tags={"extra": "my_*"}, kdict={"my_bsdf": {"type": "diffuse"}}, **kwargs
    )
    assert exp.kdict_full()["tags"] == "extra:my_bsdf"

    # A tag string set with the expert interface takes precedence
    exp = make_experiment(
        tags={"leaf": "bsdf_*"}, kdict={"tags": "soil:surface_bsdf"}, **kwargs
    )
    assert exp.kdict_full()["tags"] == "soil:surface_bsdf"

    # A pattern that matches nothing is an error
    exp = make_experiment(tags={"leaf": ["bsdf_*", "foo_*"]}, **kwargs)
    with pytest.raises(ValueError, match="foo_"):
        exp.init()

    # Unknown IDs are reported by the kernel
    exp = make_experiment(tags={"leaf": "foo"}, **kwargs)
    with pytest.raises(RuntimeError, match="foo"):
        exp.init()


def test_accumulator_experiment_atmosphere_width(mode_mono):
    exp = make_experiment(
        canopy=make_canopy(),
        atmosphere={"type": "homogeneous"},
        geometry={"type": "plane_parallel", "width": 1.0 * ureg.m},
    )
    with pytest.raises(ValueError, match="atmosphere width"):
        exp.init()


def test_accumulator_experiment_defaults(mode_mono):
    # Without an atmosphere, the patch is the top face of the periodic box
    exp = make_experiment()
    np.testing.assert_allclose(exp.illumination.patch.min.m_as("m"), [-5, -5, 3])
    np.testing.assert_allclose(exp.illumination.patch.max.m_as("m"), [5, 5, 3])

    # With an atmosphere, it is the periodic box laterally, at the top of the
    # atmosphere
    exp = make_experiment(
        atmosphere={"type": "homogeneous"},
        geometry={"type": "plane_parallel", "toa_altitude": 1.0 * ureg.km},
    )
    np.testing.assert_allclose(exp.illumination.patch.min.m_as("m"), [-5, -5, 1000])
    np.testing.assert_allclose(exp.illumination.patch.max.m_as("m"), [5, 5, 1000])

    # A patch set by the user is kept, for both patch illuminations
    for type in ["directionalpatch", "isotropicpatch"]:
        patch = {"min": [-1, -1, 2], "max": [1, 1, 2]}
        exp = make_experiment(illumination={"type": type, "patch": patch})
        np.testing.assert_allclose(exp.illumination.patch.max.m_as("m"), [1, 1, 2])

    # Accumulators get the periodic box if theirs is AUTO, on copies
    accumulator = CountAccumulator()
    exp = make_experiment(
        accumulators=[
            accumulator,
            {"type": "voxelflux", "periodic_box": None},
            {
                "type": "absorbedflux",
                "periodic_box": {"min": [-1, -1, 0], "max": [1, 1, 1]},
            },
        ]
    )
    auto, opt_out, user = (x.periodic_box for x in exp.accumulators)
    assert auto is exp.periodic_box
    assert opt_out is None
    np.testing.assert_allclose(user.max.m_as("m"), [1, 1, 1])
    assert accumulator.periodic_box is AUTO
    exp.init()


@pytest.mark.parametrize(
    "z, expected",
    [(500.0, True), (1000.0, True), (1100.0, False), (None, True)],
    ids=["inside", "same_height", "outside", "default"],
)
def test_accumulator_experiment_emitter_medium(mode_mono, z, expected):
    # The emitter declares the atmosphere's medium if the patch's center is
    # within it, boundary included. The default patch is at its top.
    def get_medium(**kwargs):
        patch = None if z is None else {"min": [-5, -5, z], "max": [5, 5, z]}
        exp = make_experiment(
            geometry={
                "type": "plane_parallel",
                "toa_altitude": 1.0 * ureg.km,
                "width": 100.0 * ureg.km,
            },
            illumination={"type": "directionalpatch", "patch": patch},
            **kwargs,
        )
        exp.init()
        (emitter,) = exp.mi_scene.obj.emitters()
        return emitter.get_medium()

    assert (get_medium(atmosphere={"type": "homogeneous"}) is not None) is expected
    if z is not None:
        assert get_medium(atmosphere=None) is None


def test_accumulator_experiment_no_periodic_box(mode_mono):
    # Without a periodic box on the experiment, the patch and the accumulators'
    # boxes are left as they are
    patch = {"min": [-5, -5, 3], "max": [5, 5, 3]}
    exp = make_experiment(
        illumination={"type": "directionalpatch", "patch": patch},
        periodic_box=None,
    )
    np.testing.assert_allclose(exp.illumination.patch.max.m_as("m"), patch["max"])
    assert exp.accumulators[0].periodic_box is AUTO
    exp.init()

    exp = make_experiment(periodic_box=None)
    assert exp.illumination.patch is None


def test_accumulator_experiment_isotropic(mode_mono_double):
    # The isotropic patch is a Lambertian emitter: the incident irradiance is
    # pi times its radiance, and a Lambertian plane of reflectance rho absorbs
    # 1 - rho of it. All paths hit the plane once with the same weight: the
    # result is exact.
    exp = make_experiment(
        illumination={"type": "isotropicpatch", "radiance": 2.0},
        accumulators=[{"type": "absorbedflux", "id": "total"}],
    )
    ds = eradiate.run(exp)["absorbedflux/total"]
    irradiance = np.squeeze(ds["irradiance"].values)
    np.testing.assert_allclose(irradiance, 2.0 * np.pi)
    absorbed = np.squeeze(ds["absorbed_flux"].sum(VOXEL_DIMS).values)
    np.testing.assert_allclose(absorbed / (100.0 * irradiance), 0.7, rtol=1e-6)


@pytest.mark.parametrize("mode_id", ["mono_double", "ckd_double"])
def test_accumulator_experiment_run(mode_id):
    # A Lambertian plane of reflectance rho absorbs 1 - rho of the incident flux
    eradiate.set_mode(mode_id)
    exp = make_experiment(
        accumulators=[
            {"type": "absorbedflux", "id": "foo", "voxel_resolution": [2, 1, 1]},
            {"type": "absorbedflux", "id": "bar"},
            {"type": "voxelflux", "bounding_box": BOX},
        ],
        measures=[
            {
                "type": "null",
                "id": "m1",
                "spp": 1000,
                "srf": {"type": "delta", "wavelengths": [550, 650] * ureg.nm},
            },
            {"type": "null", "id": "m2", "spp": 1000},
        ],
    )
    results = eradiate.run(exp)
    assert set(results) == {"m1", "m2"}

    for id, n_w in [("m1", 2), ("m2", 1)]:
        result = results[id]
        assert isinstance(result, xr.DataTree)
        assert {k: set(v.children) for k, v in result.children.items()} == {
            "absorbedflux": {"foo", "bar"},
            "voxelflux": {"voxelflux_0"},
        }
        assert result["absorbedflux/foo"].sizes["x_index"] == 2
        assert result["absorbedflux/bar"].sizes["x_index"] == 1
        assert result["absorbedflux/bar"].sizes["w"] == n_w

        incident = 100.0 * result["absorbedflux/bar"]["irradiance"]
        for name in ["foo", "bar"]:
            absorbed = result[f"absorbedflux/{name}"]["absorbed_flux"].sum(
                ["x_index", "y_index", "z_index"]
            )
            np.testing.assert_allclose((absorbed / incident).values, 0.7, rtol=1e-6)
