import mitsuba as mi
import pytest

from eradiate.scenes.core import traverse
from eradiate.scenes.integrators import (
    EOVolPathIntegrator,
    PathIntegrator,
    PiecewiseVolPathIntegrator,
    VolPathIntegrator,
    VolPathMISIntegrator,
)
from eradiate.testing.types import check_scene_element


@pytest.mark.parametrize(
    "integrator_cls",
    [
        PathIntegrator,
        VolPathIntegrator,
        VolPathMISIntegrator,
        EOVolPathIntegrator,
    ],
    ids=["path", "volpath", "volpathmis", "eovolpath"],
)
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"max_depth": 5, "rr_depth": 3, "hide_emitters": False}],
    ids=["noargs", "args"],
)
def test_path_tracers_construct(modes_all, integrator_cls, kwargs):
    # Construction succeed
    assert integrator_cls(**kwargs)


@pytest.mark.parametrize(
    "integrator_cls, kwargs",
    [
        (PathIntegrator, {"max_depth": 5, "rr_depth": 3, "hide_emitters": False}),
        (VolPathIntegrator, {"max_depth": 5, "rr_depth": 3, "hide_emitters": False}),
        (
            VolPathMISIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "use_spectral_mis": True,
            },
        ),
        (
            EOVolPathIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "rr_factor": 0.97,
                "use_ddis": True,
                "use_ddis_surface": True,
                "use_pbs": True,
                "pbs_max_split_count": 50,
                "pbs_min_split_threshold": 3.0,
                "pbs_crit_rr_threshold": 0.3,
                "pbs_min_rr_threshold": 0.22,
                "use_nle": True,
                "nle_first_clone_depth": 5,
                "nle_max_clone_depth": 12,
                "nle_nee_per_clone": 11,
                "hide_emitters": False,
            },
        ),
    ],
    ids=["path", "volpath", "volpathmis", "eovolpath"],
)
def test_path_tracers_kernel_dict(mode_mono, integrator_cls, kwargs):
    integrator = integrator_cls(**kwargs)
    check_scene_element(integrator, mi.MonteCarloIntegrator)


@pytest.mark.parametrize(
    "integrator_cls, kwargs",
    [
        (
            PathIntegrator,
            {"max_depth": 5, "rr_depth": 3, "hide_emitters": False, "moment": True},
        ),
        (
            VolPathIntegrator,
            {"max_depth": 5, "rr_depth": 3, "hide_emitters": False, "moment": True},
        ),
        (
            VolPathMISIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "moment": True,
            },
        ),
        (
            EOVolPathIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "moment": True,
            },
        ),
    ],
    ids=["path", "volpath", "volpathmis", "eovolpath"],
)
def test_moment_construct(mode_mono, integrator_cls, kwargs):
    integrator = integrator_cls(**kwargs)
    mi_wrapper = check_scene_element(integrator, mi.SamplingIntegrator)
    assert any("m2_nested" in name for name in mi_wrapper.obj.aov_names())


@pytest.mark.parametrize(
    "integrator_cls, kwargs",
    [
        (
            PathIntegrator,
            {"max_depth": 5, "rr_depth": 3, "hide_emitters": False, "stokes": True},
        ),
        (
            VolPathIntegrator,
            {"max_depth": 5, "rr_depth": 3, "hide_emitters": False, "stokes": True},
        ),
        (
            VolPathMISIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "stokes": True,
            },
        ),
        (
            EOVolPathIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "stokes": True,
            },
        ),
    ],
    ids=["path", "volpath", "volpathmis", "eovolpath"],
)
def test_stokes_construct(mode_mono_polarized_single, integrator_cls, kwargs):
    integrator = integrator_cls(**kwargs)
    mi_wrapper = check_scene_element(integrator, mi.SamplingIntegrator)
    assert (
        "nested.S0.R" in mi_wrapper.obj.aov_names()
        and "nested.S1.R" in mi_wrapper.obj.aov_names()
        and "nested.S2.R" in mi_wrapper.obj.aov_names()
        and "nested.S3.R" in mi_wrapper.obj.aov_names()
    )


@pytest.mark.parametrize(
    "integrator_cls, kwargs",
    [
        (
            PathIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "stokes": True,
                "moment": True,
            },
        ),
        (
            VolPathIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "stokes": True,
                "moment": True,
            },
        ),
        (
            VolPathMISIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "stokes": True,
                "moment": True,
            },
        ),
        (
            EOVolPathIntegrator,
            {
                "max_depth": 5,
                "rr_depth": 3,
                "hide_emitters": False,
                "stokes": True,
                "moment": True,
            },
        ),
    ],
    ids=["path", "volpath", "volpathmis", "eovolpath"],
)
def test_stokes_moment_construct(mode_mono_polarized_single, integrator_cls, kwargs):
    integrator = integrator_cls(**kwargs)
    check_scene_element(integrator, mi.SamplingIntegrator)

    kdict_template, _ = traverse(integrator)
    assert kdict_template.data["type"] == "stokes_moment"


def test_eovolpath_vroom_overrides(mode_mono):
    integrator = EOVolPathIntegrator()

    integrator.use_vroom = True
    assert all([integrator.use_ddis, integrator.use_pbs, integrator.use_nle])

    integrator.use_ddis = False
    assert integrator.use_vroom is False

    integrator = EOVolPathIntegrator(use_vroom=True, use_ddis=False)
    assert integrator.use_vroom and integrator.use_ddis


def test_eovolpath_lpe(mode_mono):
    assert "lpe" not in traverse(EOVolPathIntegrator())[0].data

    integrator = EOVolPathIntegrator(lpe={"all": "C.*L", "leaf": "C<S,leaf>.*L"})
    mi_wrapper = check_scene_element(integrator, mi.SamplingIntegrator)
    assert traverse(integrator)[0].data["lpe"] == "all: C.*L; leaf: C<S,leaf>.*L"
    assert mi_wrapper.obj.aov_names() == ["all.Y", "leaf.Y"]

    for name in ["nested", "m2_nested", "<root>", "total"]:
        with pytest.raises(ValueError, match="reserved"):
            EOVolPathIntegrator(lpe={name: "C.*L"})
    with pytest.raises(ValueError, match="stokes"):
        EOVolPathIntegrator(stokes=True, lpe={"all": "C.*L"})


def test_piecewise_volpath_deprecated(mode_mono):
    integrator = PiecewiseVolPathIntegrator()
    assert integrator.kernel_type == "eovolpath"
