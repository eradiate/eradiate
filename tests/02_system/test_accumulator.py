"""Test cases with AccumulatorExperiment and a known answer."""

import numpy as np
import pytest

import eradiate
from eradiate.experiments import AccumulatorExperiment
from eradiate.scenes.biosphere import DiscreteCanopy
from eradiate.units import unit_registry as ureg

VOXEL_DIMS = ["x_index", "y_index", "z_index"]


def incident_flux(ds, periodic_box):
    """
    Flux emitted by the default patch (the periodic box laterally), in kernel
    units.
    """
    size = np.subtract(periodic_box["max"], periodic_box["min"])
    return np.squeeze(ds["irradiance"].values) * size[0] * size[1]


def total(da):
    """Sum over all voxels."""
    return np.squeeze(da.sum(VOXEL_DIMS).values)


@pytest.mark.parametrize("sza", [0.0, 30.0, 60.0])
def test_accumulator_lambertian(mode_mono_double, ert_seed_state, sza):
    r"""
    Flux absorbed by a Lambertian plane
    ===================================

    This test case checks the flux absorbed by a Lambertian surface.

    Rationale
    ---------

    * Geometry: a Lambertian surface with reflectance 0.3, no atmosphere, in a
      periodic box.
    * Illumination: Directional patch illumination with a zenith angle
      :math:`\theta \in [0, 30, 60]°`.
    * Accumulator: absorbed flux (1000 paths).

    Expected behaviour
    ------------------

    The surface absorbs 0.7 of the incident flux. All paths hit the surface
    once and contribute the same amount: the variance is zero whatever the
    sample count, and the result must be exact up to floating point error.
    """
    box = {"min": [-5, -5, -1], "max": [5, 5, 3]}

    exp = AccumulatorExperiment(
        surface={"type": "lambertian", "reflectance": 0.3},
        atmosphere=None,
        periodic_box=box,
        illumination={"type": "directionalpatch", "zenith": sza},
        accumulators=[{"type": "absorbedflux", "id": "total"}],
        measures={"type": "null", "spp": 1000},
    )
    ds = eradiate.run(exp, seed_state=ert_seed_state)["absorbedflux/total"]

    absorbed = total(ds["absorbed_flux"]) / incident_flux(ds, box)
    np.testing.assert_allclose(absorbed, 0.7, rtol=1e-6)


def test_accumulator_canopy(mode_mono_double, ert_seed_state):
    r"""
    Energy balance of a canopy
    ==========================

    This test case checks that energy is conserved in a scene with a canopy, and
    that light path expressions partition the absorbed flux.

    Rationale
    ---------

    * Geometry: a leaf cloud (LAI 3, leaf reflectance 0.3 and transmittance 0.2)
      over a Lambertian surface with reflectance 0.3, no atmosphere, in a
      periodic box.
    * Illumination: Directional patch illumination with a zenith angle of
      30°.
    * Accumulators (100 000 paths): flux absorbed by the leaves, by the soil, and
      by both; flux through a plane above the canopy.

    Expected behaviour
    ------------------

    * The downward flux above the canopy is the incident flux. It is the same
      for all paths: the result must be exact up to floating point error.
    * The sum of fluxes absorbed by the leaves and the soil is the total absorbed
      flux. They are accumulated along the same paths: the result must be exact
      up to floating point error.
    * The sum of the absorbed and escaping fluxes is the incident flux. Every
      path conserves energy exactly until Russian roulette starts, after 6
      scattering events. It then carries less than :math:`w = 0.5^6` times its
      initial energy, 0.5 being the highest albedo in the scene, and conserves
      that energy on average only. The standard deviation of the energy balance
      of a path is therefore lower than :math:`w`, and the tolerance is set to
      :math:`5 w / \sqrt{N}`.
    """
    spp = 100_000
    box = {"min": [-5, -5, -1], "max": [5, 5, 3]}

    exp = AccumulatorExperiment(
        canopy=DiscreteCanopy.homogeneous(
            lai=3.0,
            leaf_radius=0.1 * ureg.m,
            l_horizontal=10.0 * ureg.m,
            l_vertical=2.0 * ureg.m,
            leaf_reflectance=0.3,
            leaf_transmittance=0.2,
        ),
        surface={"type": "lambertian", "reflectance": 0.3},
        atmosphere=None,
        periodic_box=box,
        illumination={"type": "directionalpatch", "zenith": 30.0},
        tags={"leaf": "bsdf_*", "soil": "surface_bsdf"},
        accumulators=[
            {"type": "absorbedflux", "id": "leaf", "lpe": "<S,leaf>.*L"},
            {"type": "absorbedflux", "id": "soil", "lpe": "<S,soil>.*L"},
            {"type": "absorbedflux", "id": "total"},
            # The top face is between the canopy and the top of the periodic
            # box. Laterally, the grid is the periodic box.
            {
                "type": "voxelflux",
                "id": "plane",
                "bounding_box": {"min": [-5, -5, -2], "max": [5, 5, 2.5]},
            },
        ],
        measures={"type": "null", "spp": spp},
    )
    result = eradiate.run(exp, seed_state=ert_seed_state)

    incident = incident_flux(result["absorbedflux/total"], box)
    leaf, soil, absorbed = (
        total(result[f"absorbedflux/{x}"]["absorbed_flux"]) / incident
        for x in ["leaf", "soil", "total"]
    )
    down, up = (
        np.squeeze(
            result["voxelflux/plane"]["flux"]
            .sel(direction=x, face="z", x_index=0, y_index=0, z_index=1)
            .values
        )
        / incident
        for x in ["negative", "positive"]
    )

    # Check that the scene is not trivial
    assert min(leaf, soil, up) > 0.01

    np.testing.assert_allclose(down, 1.0, rtol=1e-6)
    np.testing.assert_allclose(leaf + soil, absorbed, rtol=1e-6)
    np.testing.assert_allclose(absorbed + up, 1.0, atol=5.0 * 0.5**6 / np.sqrt(spp))


def test_accumulator_atmosphere(mode_mono_double, ert_seed_state):
    r"""
    Medium events above a periodic slab
    ===================================

    This test case checks that paths starting at the top of the atmosphere
    interact with the whole atmosphere, above the periodic box.

    Rationale
    ---------

    * Geometry: a homogeneous atmosphere with height 1 km and a scattering
      coefficient of 1 km⁻¹, over a Lambertian surface, with a periodic box
      2 m tall at the ground.
    * Illumination: Directional patch illumination with a zenith angle of
      30°, from the top of the atmosphere (default patch).
    * Accumulator: number of paths whose first event is in the atmosphere
      (100 000 paths).

    Expected behaviour
    ------------------

    The first event of a path is in the atmosphere with probability
    :math:`p = 1 - \exp (-\tau / \cos \theta)`, where :math:`\tau = 1` is the
    optical thickness of the whole atmosphere. The tolerance is 5 standard
    deviations of the corresponding binomial distribution, *i.e.*
    :math:`5 \sqrt{p (1 - p) / N}`.
    """
    spp = 100_000
    sza = 30.0

    exp = AccumulatorExperiment(
        geometry={
            "type": "plane_parallel",
            "toa_altitude": 1.0 * ureg.km,
            "width": 100.0 * ureg.km,
        },
        atmosphere={
            "type": "homogeneous",
            "sigma_s": 1.0 / ureg.km,
            "sigma_a": 0.0 / ureg.km,
        },
        surface={"type": "lambertian", "reflectance": 0.3},
        periodic_box=([-50, -50, -1] * ureg.m, [50, 50, 1] * ureg.m),
        illumination={"type": "directionalpatch", "zenith": sza},
        accumulators=[{"type": "count", "id": "first", "lpe": "VL"}],
        measures={"type": "null", "spp": spp},
    )
    ds = eradiate.run(exp, seed_state=ert_seed_state)["count/first"]

    expected = 1.0 - np.exp(-1.0 / np.cos(np.deg2rad(sza)))
    std = np.sqrt(expected * (1.0 - expected) / spp)
    np.testing.assert_allclose(total(ds["count"]), expected, atol=5.0 * std)


def test_accumulator_ckd(mode_ckd_double, ert_seed_state, atmosphere_us_standard_ckd):
    r"""
    CKD run with a band SRF
    =======================

    This test case checks the CKD quadrature and the distribution of samples
    across spectral bins and g-points.

    Rationale
    ---------

    * Geometry: a molecular atmosphere without scattering over a black surface,
      with a periodic box 100 m wide at the ground.
    * Illumination: Directional patch illumination with a zenith angle of
      30°.
    * Measure: triangular SRF covering the O2-A absorption band, where the
      atmospheric transmittance varies from 0 to 1 depending on the g-point
      (200 000 paths).
    * Accumulator: absorbed flux.

    Expected behaviour
    ------------------

    In each bin, the fraction of the incident flux absorbed by the surface is
    the direct transmittance of the atmosphere

    .. math::

       T = \sum_i w_i T_i^{1 / \cos \theta}

    where :math:`w_i` and :math:`T_i` are the quadrature weight and the vertical
    transmittance at g-point :math:`i`. At each g-point, paths reach the surface
    with probability :math:`p_i = T_i^{1 / \cos \theta}`. The tolerance is
    5 standard deviations, with variance
    :math:`\sum_i w_i^2 p_i (1 - p_i) / N_i`.
    """
    sza = 30.0
    box = {"min": [-50, -50, -1], "max": [50, 50, 1]}

    exp = AccumulatorExperiment(
        atmosphere={**atmosphere_us_standard_ckd, "has_scattering": False},
        surface={"type": "lambertian", "reflectance": 0.0},
        periodic_box=box,
        illumination={"type": "directionalpatch", "zenith": sza},
        accumulators=[{"type": "absorbedflux", "id": "total"}],
        measures={
            "type": "null",
            "spp": 200_000,
            "srf": {
                "type": "band",
                "wavelengths": [755.0, 765.0, 775.0] * ureg.nm,
                "values": [0.0, 1.0, 0.0],
            },
        },
    )
    ds = eradiate.run(exp, seed_state=ert_seed_state)["absorbedflux/total"]
    transmitted = total(ds["absorbed_flux"]) / incident_flux(ds, box)

    # Compute expected transmittance and standard deviation in each bin
    quads = exp.ckd_quads[0]
    sis = list(exp.spectral_indices(0))
    p = np.array(
        [np.squeeze(exp.atmosphere.eval_transmittance(si).m_as("1")) for si in sis]
    ) ** (1.0 / np.cos(np.deg2rad(sza)))
    n = np.array([exp.measures[0].mi_results[si.as_hashable]["spp"] for si in sis])
    w = np.concatenate([0.5 * quad.weights for quad in quads])
    bins = np.cumsum([0] + [len(quad.weights) for quad in quads[:-1]])
    expected = np.add.reduceat(w * p, bins)
    std = np.sqrt(np.add.reduceat(w**2 * p * (1.0 - p) / n, bins))

    # Check that the case is not trivial
    assert len(expected) > 1
    assert expected.min() < 0.8

    np.testing.assert_array_less(np.abs(transmitted - expected), 5.0 * std)
