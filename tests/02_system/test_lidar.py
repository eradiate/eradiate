"""
System tests for lidar simulations.
"""

import numpy as np
import pytest

import eradiate
from eradiate import unit_registry as ureg
from eradiate.experiments import (
    AtmosphereExperiment,
    CanopyAtmosphereExperiment,
    CanopyExperiment,
)
from eradiate.scenes.biosphere import DiscreteCanopy
from eradiate.scenes.integrators import LidarIntegrator
from eradiate.scenes.measure import LidarMeasure


def test_invalid_setup(mode_mono_double):
    with pytest.raises(ValueError, match="only measure"):
        CanopyExperiment(
            measures=[{"type": "lidar", "id": "a"}, {"type": "mdistant", "id": "b"}]
        )
    with pytest.raises(ValueError, match="together"):
        CanopyExperiment(measures={"type": "lidar"}, integrator={"type": "volpath"})
    with pytest.raises(ValueError, match="together"):
        CanopyExperiment(measures={"type": "mdistant"}, integrator={"type": "lidar"})


def test_bare_ground(mode_mono_double):
    r"""
    The return of a bare Lambertian surface is :math:`\rho A / (\pi r^2)`.
    """
    exp = CanopyExperiment(
        surface={"type": "lambertian", "reflectance": 0.4},
        measures=LidarMeasure(
            origin=[0, 0, 500],
            aperture_area=0.5,
            range_min=490.5,
            range_max=510.5,
            range_bins=20,
            spp=640,
        ),
    )
    assert isinstance(exp.integrator, LidarIntegrator)
    result = eradiate.run(exp)

    assert result.signal.dims == ("w", "range")
    signal = result.signal.squeeze()
    assert float(signal.idxmax()) == 500.0
    expected = 0.4 * 0.5 / (np.pi * 500.0**2)
    np.testing.assert_allclose(signal.sum(), expected, rtol=1e-5)
    np.testing.assert_allclose(signal.max(), expected, rtol=1e-5)

    # Integrated backscatter is the BRDF times the cosine of the view angle
    np.testing.assert_allclose(
        result.attenuated_backscatter.squeeze().sum() * 1.0, 0.4 / np.pi, rtol=1e-5
    )
    np.testing.assert_allclose(
        result.time.sel(range=500.0), 2 * 500.0 / 299792458.0 * 1e9
    )


def test_canopy_waveform(mode_mono_double):
    r"""
    Gap probability
    ---------------

    The laser and receiver are coaxial: a leaf that is lit is also visible. The
    single-scattering waveform of a homogeneous canopy is therefore proportional
    to the derivative of the directional gap probability
    :math:`\exp(- G \, \mathrm{LAI}(z))`, where :math:`G` is the mean projected
    leaf area. The ground peak is proportional to the gap probability of the
    whole canopy.
    """
    lai, height, origin = 3.0, 20.0, 1000.0
    canopy = DiscreteCanopy.homogeneous(
        lai=lai,
        leaf_radius=0.1,
        l_horizontal=60.0,
        l_vertical=height,
        leaf_reflectance=0.5,
        leaf_transmittance=0.0,
    )
    leaves = canopy.instanced_canopy_elements[0].canopy_element
    g = np.abs(leaves.leaf_orientations[:, 2]).mean()
    cos2 = (leaves.leaf_orientations[:, 2] ** 2).mean()
    exp = CanopyExperiment(
        canopy=canopy,
        surface={"type": "lambertian", "reflectance": 0.2},
        measures=LidarMeasure(
            origin=[0, 0, origin],
            divergence=10.0 * ureg.mrad,
            fov=60.0 * ureg.mrad,
            # Gates are 1 m wide: the ground return is isolated from the canopy
            range_min=origin - 22.01,
            range_max=origin + 2.99,
            range_bins=25,
            spp=640000,
        ),
        integrator={"type": "lidar", "max_depth": 2},
    )
    result = eradiate.run(exp)
    backscatter = result.attenuated_backscatter.squeeze()
    assert np.all(result.signal_multiple == 0.0)

    ground = float(backscatter.sel(range=origin, method="nearest"))
    gap = np.pi * ground / 0.2
    np.testing.assert_allclose(gap, np.exp(-g * lai), rtol=0.05)

    # Gates entirely located within the canopy
    vegetation = backscatter.sel(range=slice(origin - 19.0, origin))
    vegetation = vegetation[:-1]
    assert len(vegetation) == 18
    slope, _ = np.polyfit(vegetation.range, np.log(vegetation), 1)
    np.testing.assert_allclose(slope, -g * lai / height, rtol=0.05)

    # Absolute level: a leaf returns the squared cosine of its inclination
    depth = vegetation.range.values - (origin - height)
    expected = 0.5 / np.pi * cos2 * lai / height * np.exp(-g * lai * depth / height)
    np.testing.assert_allclose(vegetation.sum(), expected.sum(), rtol=0.05)


def test_canopy_atmosphere(mode_mono_double):
    """
    An absorbing and scattering atmosphere attenuates the ground return by its
    two-way transmittance.
    """
    tau = 0.3
    exp = CanopyAtmosphereExperiment(
        geometry={
            "type": "plane_parallel",
            "toa_altitude": 1.0 * ureg.km,
            "width": 10.0 * ureg.km,
        },
        atmosphere={
            "type": "homogeneous",
            "sigma_s": 0.5 * tau / ureg.km,
            "sigma_a": 0.5 * tau / ureg.km,
        },
        surface={"type": "lambertian", "reflectance": 0.2},
        measures=LidarMeasure(
            origin=[0, 0, 2000],
            range_min=900.5,
            range_max=2010.5,
            range_bins=1110,
            spp=100000,
        ),
    )
    result = eradiate.run(exp)
    peak = float(result.signal_single.squeeze().sel(range=2000.0))
    expected = 0.2 / (np.pi * 2000.0**2) * np.exp(-2 * tau)
    np.testing.assert_allclose(peak, expected, rtol=0.01)
    assert np.all(result.signal.squeeze().sel(range=slice(None, 999.0)) == 0.0)


@pytest.mark.parametrize("mode_id", ["mono_double", "mono_polarized_double"])
def test_scan(mode_id):
    """Each pulse of a scan has its own laser and receiver."""
    eradiate.set_mode(mode_id)
    altitudes = np.array([100.0, 200.0, 300.0])
    result = eradiate.run(
        CanopyExperiment(
            surface={"type": "lambertian", "reflectance": 0.4},
            measures=LidarMeasure(
                origin=[[0.2 * i, 0, z] for i, z in enumerate(altitudes)],
                target=[[0.2 * i, 0, 0] for i in range(3)],
                range_min=50.5,
                range_max=350.5,
                range_bins=300,
                batches=2,
                spp=32,
            ),
        )
    )
    stokes = ("stokes",) if "polarized" in mode_id else ()
    assert result.signal.dims == ("w", "pulse", *stokes, "range")
    signal = result.signal.sel(stokes="I") if stokes else result.signal
    signal = signal.squeeze()
    np.testing.assert_array_equal(signal.idxmax("range"), altitudes)
    np.testing.assert_allclose(
        signal.sum("range"), 0.4 / (np.pi * altitudes**2), rtol=1e-5
    )


def test_variance(mode_mono_double):
    """
    The reported variance matches the spread of independent runs.
    """
    exp = AtmosphereExperiment(
        geometry={"type": "plane_parallel", "toa_altitude": 1.0 * ureg.km},
        atmosphere={
            "type": "homogeneous",
            "sigma_s": 1.0 / ureg.km,
            "sigma_a": 0.0 / ureg.km,
        },
        measures=LidarMeasure(
            origin=[0, 0, 2000],
            fov=50.0 * ureg.mrad,
            range_min=1000.0,
            range_max=1900.0,
            range_bins=9,
            spp=6400,
        ),
    )
    runs = [eradiate.run(exp) for _ in range(40)]
    signals = np.array([x.signal.values.squeeze() for x in runs])
    variances = np.array([x.signal_var.values.squeeze() for x in runs])
    ratio = signals.var(axis=0, ddof=1) / variances.mean(axis=0)
    # Average over gates: 9 gates with 39 degrees of freedom each
    np.testing.assert_allclose(ratio.mean(), 1.0, atol=0.3)


def test_polarized(mode_mono_polarized_double):
    """
    Single scattering by molecules preserves the polarization of the laser,
    while a Lambertian surface depolarizes it.
    """
    exp = AtmosphereExperiment(
        geometry={"type": "plane_parallel", "toa_altitude": 1.0 * ureg.km},
        atmosphere={
            "type": "homogeneous",
            "sigma_s": 0.1 / ureg.km,
            "sigma_a": 0.0 / ureg.km,
            "phase": {"type": "rayleigh"},
        },
        surface={"type": "lambertian", "reflectance": 0.2},
        measures=LidarMeasure(
            origin=[0, 0, 2000],
            range_min=900.5,
            range_max=2000.5,
            range_bins=1100,
            spp=640000,
        ),
        integrator={"type": "lidar", "max_depth": 2},
    )
    result = eradiate.run(exp)
    assert result.signal.dims == ("w", "stokes", "range")
    ratio = result.depolarization_ratio.squeeze().values
    signal = result.signal.squeeze().sel(stokes="I").values
    air = (signal > 0) & (result.range.values < 1999.5)
    assert air.sum() > 900
    np.testing.assert_allclose(ratio[air], 0.0, atol=1e-5)
    np.testing.assert_allclose(ratio[-1], 1.0, atol=0.01)


def test_ckd(mode_ckd_double):
    exp = CanopyExperiment(
        surface={"type": "lambertian", "reflectance": 0.4},
        measures=LidarMeasure(
            origin=[0, 0, 500],
            range_min=490.5,
            range_max=510.5,
            range_bins=20,
            srf={"type": "delta", "wavelengths": 1064.0 * ureg.nm},
            spp=6400,
        ),
    )
    result = eradiate.run(exp)
    np.testing.assert_allclose(
        result.signal.squeeze().sum(), 0.4 / (np.pi * 500.0**2), rtol=1e-5
    )
