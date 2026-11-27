import attrs
import numpy as np
import pint
import pytest
import xarray as xr

from eradiate import fresolver
from eradiate import unit_registry as ureg
from eradiate.grid import CartesianGrid
from eradiate.radprops import ParticleProperties
from eradiate.scenes.atmosphere import (
    ArrayParticleDistribution,
    ParticleComponent,
    ParticleOTComponent,
    UniformParticleDistribution,
)
from eradiate.scenes.core import traverse
from eradiate.spectral.index import MonoSpectralIndex, SpectralIndex
from eradiate.testing.types import check_scene_element
from eradiate.units import to_quantity

from ._particle_state_helpers import (
    make_particle_ms_component,
    make_state_properties_dataset,
    make_z_profile_particle_ms_component,
)

# ------------------------------------------------------------------------------
#                                   Fixtures
# ------------------------------------------------------------------------------

DS_ID_TO_FNAME = {
    "unpolarized_data": "govaerts_2021-desert-aer_core_v2",
    "polarized_data": "aeronet_sahara_spherical_RAMIA_GENERIC_extrapolated-aer_core_v2",
}


@pytest.fixture(scope="module", params=list(DS_ID_TO_FNAME.keys()))
def particle_dataset_path(request):
    ds_id = request.param
    fname = DS_ID_TO_FNAME[ds_id]
    yield f"tests/aerosol/{fname}.nc"


@pytest.fixture(scope="module")
def unpolarized_particle_dataset():
    fname = DS_ID_TO_FNAME["unpolarized_data"]
    fname = f"tests/aerosol/{fname}.nc"
    yield fresolver.load_dataset(fname)


@pytest.fixture(scope="module")
def particle_dataset(particle_dataset_path):
    yield fresolver.load_dataset(particle_dataset_path)


@pytest.fixture(scope="module")
def particle_properties(particle_dataset):
    yield ParticleProperties(particle_dataset)


# ------------------------------------------------------------------------------
#                                   Tests
# ------------------------------------------------------------------------------


def _make_3d_grid():
    return CartesianGrid(
        x_edges=np.array([0.0, 1.0, 2.0]) * ureg.km,
        y_edges=np.array([0.0, 1.0, 2.0]) * ureg.km,
        levels=np.linspace(0.0, 5.0, 11) * ureg.km,
    )


class TestParticleOTComponent:
    @pytest.mark.parametrize("geometry", ["plane_parallel", "spherical_shell"])
    def test_basic(self, mode_mono, geometry):
        """Basic constructor pattern"""
        # Construct from path
        layer = ParticleOTComponent(
            particle_properties="tests/aerosol/govaerts_2021-desert-aer_core_v2.nc",
            geometry=geometry,
        )

        # Check if kernel dictionary is well-formed
        check_scene_element(layer)

    def test_construct_noargs(self):
        """Construction succeeds with basic parameters"""

        assert (
            ParticleOTComponent()
        )  # should pick up the default dataset from shipped assets

    def test_convert_passthrough(self):
        """ParticleComponent.convert returns an existing instance unchanged."""
        component = ParticleOTComponent()
        assert ParticleOTComponent.convert(component) is component
        assert ParticleComponent.convert(component) is component

    def test_convert_from_dict_defaults_to_particle_ot(self):
        """
        Called on the abstract ParticleComponent base, a dict without 'type'
        defaults to 'particle_ot' and is routed through atmosphere_factory.
        """
        result = ParticleComponent.convert({})
        assert isinstance(result, ParticleOTComponent)

    def test_convert_rejects_wrong_type(self):
        """A value that is neither a dict nor a ParticleComponent instance is rejected."""
        with pytest.raises(TypeError):
            ParticleComponent.convert(object())

    def test_construct_attrs(self, particle_properties_test):
        """Assigns parameters to expected values."""
        bottom = 1.2 * ureg.km
        top = 1.8 * ureg.km
        tau_ref = 0.3 * ureg.dimensionless
        layer = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "ground_altitude": bottom,
                "toa_altitude": top,
            },
            bottom=bottom,
            top=top,
            distribution={"type": "uniform"},
            tau_ref=tau_ref,
            particle_properties=particle_properties_test,
        )
        assert layer.bottom_altitude == bottom  # inherited from Atmosphere
        assert layer.top_altitude == top  # inherited from Atmosphere
        assert isinstance(layer.distribution, UniformParticleDistribution)
        assert layer.tau_ref == tau_ref

    def test_altitude_units(self, particle_dataset_path):
        """Accept different units for bottom and top altitudes."""
        assert ParticleOTComponent(
            particle_properties=particle_dataset_path,
            bottom=1.0 * ureg.km,
            top=2000.0 * ureg.m,
        )

    def test_invalid_bottom_top(self, particle_dataset_path):
        """Raises when 'bottom' is greater that 'top'."""
        with pytest.raises(
            ValueError, match="bottom altitude must be lower than top altitude"
        ):
            ParticleOTComponent(
                particle_properties=particle_dataset_path,
                top=1.2 * ureg.km,
                bottom=1.8 * ureg.km,
            )

    def test_invalid_tau_ref(self, particle_dataset_path):
        """Raises when 'tau_ref' is invalid."""
        with pytest.raises(ValueError, match="tau_ref must be all positive or zero"):
            ParticleOTComponent(
                particle_properties=particle_dataset_path,
                bottom=1.2 * ureg.km,
                top=1.8 * ureg.km,
                tau_ref=-0.1 * ureg.dimensionless,
            )

    @pytest.mark.parametrize(
        "state_dims",
        [
            {
                "reff": np.array([10.0]) * ureg.micron,
                "veff": np.array([0.1]) * ureg.dimensionless,
            },
            {"hum": np.array([0.0, 90.0]) * ureg.percent},
        ],
        ids=["ms", "hum"],
    )
    def test_particle_properties_rejects_state_dims(self, state_dims):
        """Raises when 'particle_properties' has any state dimension."""
        with pytest.raises(ValueError, match="must have no state dimension"):
            ParticleOTComponent(
                particle_properties=make_state_properties_dataset(state_dims),
                w_ref=ureg.Quantity(1.0, "micron"),
            )

    @pytest.mark.parametrize("w", list([280.0, 550.0, 1600.0, 2400.0] * ureg.nm))
    def test_eval_absorbing_only(
        self, modes_all_unpolarized_double, particle_properties_absorbing_only, w
    ):
        """
        eval methods return expected values for an absorbing-only layer
        """
        bottom = 0.0 * ureg.km
        top = 1.0 * ureg.km
        layer = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "ground_altitude": bottom,
                "toa_altitude": top,
            },
            particle_properties=particle_properties_absorbing_only,
            tau_ref=0.2,
            w_ref=550.0,
            bottom=bottom,
            top=top,
        )

        si = SpectralIndex.new(w=w)
        np.testing.assert_allclose(layer.eval_sigma_s(si).m_as("1/km"), 0.0)
        np.testing.assert_allclose(layer.eval_sigma_a(si).m_as("1/km"), 0.2)
        np.testing.assert_allclose(layer.eval_albedo(si).m, 0.0)

    @pytest.mark.parametrize("w", list([280.0, 550.0, 1600.0, 2400.0] * ureg.nm))
    def test_eval_mono_scattering_only(
        self, modes_all_unpolarized_double, particle_properties_scattering_only, w
    ):
        """
        eval methods return expected values for an scattering-only layer
        """
        bottom = 0.0 * ureg.km
        top = 1.0 * ureg.km
        layer = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "ground_altitude": bottom,
                "toa_altitude": top,
            },
            particle_properties=particle_properties_scattering_only,
            tau_ref=0.2,
            w_ref=550.0,
            bottom=bottom,
            top=top,
        )

        si = SpectralIndex.new(w=w)
        np.testing.assert_allclose(layer.eval_sigma_s(si).m_as("1/km"), 0.2)
        np.testing.assert_allclose(layer.eval_sigma_a(si).m_as("1/km"), 0.0)
        np.testing.assert_allclose(layer.eval_albedo(si).m, 1.0)

    @pytest.mark.parametrize("w", list([280.0, 550.0, 1600.0, 2400.0] * ureg.nm))
    def test_eval_general(
        self, modes_all_unpolarized_double, particle_properties_test, w
    ):
        """
        eval_* methods return expected values for a scattering and absorbing layer
        """
        bottom = 0.0 * ureg.km
        top = 1.0 * ureg.km
        layer = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "ground_altitude": bottom,
                "toa_altitude": top,
            },
            particle_properties=particle_properties_test,
            tau_ref=1.0,
            w_ref=550.0,
            bottom=bottom,
            top=top,
        )

        si = SpectralIndex.new(w=w)
        np.testing.assert_allclose(layer.eval_sigma_t(si).m_as("1/km"), 1.0)
        np.testing.assert_allclose(layer.eval_sigma_s(si).m_as("1/km"), 0.8)
        np.testing.assert_allclose(layer.eval_sigma_a(si).m_as("1/km"), 0.2)
        np.testing.assert_allclose(layer.eval_albedo(si).m, 0.8)

    def test_kernel_scale(self, modes_all_single, particle_properties_test):
        """Scale parameter propagates to kernel dict and latter can be loaded."""
        particles = ParticleOTComponent(
            id="atmosphere", particle_properties=particle_properties_test, scale=2.0
        )
        template, _ = traverse(particles)
        assert template["medium_atmosphere.scale"] == 2.0

    def test_eval_radprops_format(self, modes_all_single, particle_dataset_path):
        """
        Method 'eval_radprops' returns dataset with expected datavars and coords.
        """
        layer = ParticleOTComponent(particle_properties=particle_dataset_path)
        si = SpectralIndex.new()
        ds = layer.eval_radprops(si)
        expected_data_vars = ["sigma_t", "albedo"]
        expected_coords = ["z_layer"]
        assert all(coord in ds.coords for coord in expected_coords) and all(
            var in ds.data_vars for var in expected_data_vars
        )

    @pytest.mark.parametrize(
        "tau_ref", list(np.array([0.6, 1.0, 2.5]) * ureg.dimensionless)
    )
    def test_eval_radprops(self, mode_mono, particle_dataset_path, tau_ref):
        layer = ParticleOTComponent(
            particle_properties=particle_dataset_path,
            bottom=0.5 * ureg.km,  # arbitrary
            top=3.0 * ureg.km,  # arbitrary
            distribution={"type": "uniform"},
            tau_ref=tau_ref,
        )

        # compute optical thickness at reference wavelength from layer's radprops
        # and check it matches the input tau_ref
        si = SpectralIndex.new(w=layer.w_ref)
        radprops = layer.eval_radprops(si)
        delta_z = np.diff(layer.geometry.grid.levels)[0]

        with xr.set_options(keep_attrs=True):
            tau = to_quantity(radprops.sigma_t.sum()) * delta_z

        assert np.isclose(tau, tau_ref)

    @pytest.mark.parametrize("distribution", ["uniform", "gaussian", "exponential"])
    @pytest.mark.parametrize(
        "tau_ref", list([0.1, 0.5, 1.0, 2.0, 5.0] * ureg.dimensionless)
    )
    @pytest.mark.parametrize(
        "singlewavelength", [True, False], ids=["singlewavelength", "multiwavelength"]
    )
    def test_eval_sigma_t_impl(
        self,
        mode_mono,
        tau_ref,
        distribution,
        singlewavelength,
        unpolarized_particle_dataset,
    ):
        r"""
        Check correct handling of spectral dependency of extinction.

        If σ_t(λ) denotes the extinction coefficient at the wavelength λ, then the
        optical thickness of a uniform ParticleOTComponent is τ(λ) = σ_t(λ) Δz, where Δz
        is the layer's thickness. From that follows:
        τ(λ) / τ(λ_ref) = σ_t(λ) / σ_t(λ_ref).

        This is what this test asserts.
        """
        ds = unpolarized_particle_dataset
        if singlewavelength:
            ds = ds.sel(w=[550], method="nearest")

        w_ref = 550 * ureg.nm
        bottom = 1.0 * ureg.km  # arbitrary
        top = 4.0 * ureg.km  # arbitrary
        n_wavelengths = 3
        n_layers = 10
        wavelengths = np.linspace(500.0, 1500.0, n_wavelengths) * ureg.nm
        grid = CartesianGrid.from_levels(np.linspace(0, 5, n_layers + 1) * ureg.km)

        layer = ParticleOTComponent(
            particle_properties=ds,
            geometry={
                "type": "plane_parallel",
                "toa_altitude": grid.levels[-1],
                "grid": grid,
            },
            bottom=bottom,
            top=top,
            distribution=distribution,
            w_ref=w_ref,
            tau_ref=tau_ref,
        )

        # Compute layer optical thickness at current wavelengths based on sigma_t
        # evaluation routine
        sigma_t = layer._eval_sigma_t_impl(wavelengths, layer.geometry.grid)
        assert sigma_t.units.is_compatible_with(ureg("m**-1"))
        assert sigma_t.shape == (n_wavelengths, 1, 1, n_layers)
        # -- Integrate sigma_t * dz vs space coordinate using rectangle method
        # (bottom/top are scalar here, so the x, y axes are trivial)
        delta_z = np.diff(layer.geometry.grid.levels)[0]
        tau = np.sum(sigma_t * delta_z, axis=-1).squeeze(axis=(1, 2))

        # Manually compute extinction at running and reference wavelengths
        w_units = ureg(ds["w"].attrs["units"])

        if singlewavelength:
            sigma_t = to_quantity(
                ds["ext"].sel(w=wavelengths.m_as(w_units), method="nearest")
            )
            sigma_t_ref = to_quantity(
                ds["ext"].sel(w=w_ref.m_as(w_units), method="nearest")
            )
        else:
            sigma_t = to_quantity(ds["ext"].interp(w=wavelengths.m_as(w_units)))
            sigma_t_ref = to_quantity(ds["ext"].interp(w=w_ref.m_as(w_units)))

        # The spectral dependence of the optical thickness and extinction
        # coefficient match, so the ratios below must match
        result = (tau / tau_ref).m_as(ureg.dimensionless)
        expected = (sigma_t / sigma_t_ref).m_as(ureg.dimensionless)
        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize("distribution", ["uniform", "gaussian", "exponential"])
    @pytest.mark.parametrize(
        "bottom, top",
        [
            (1.0 * ureg.km, 4.0 * ureg.km),
            (
                np.array([[1.0, 1.5], [2.0, 2.5]]) * ureg.km,
                np.array([[3.0, 3.5], [4.0, 4.5]]) * ureg.km,
            ),
        ],
        ids=["scalar", "varying"],
    )
    def test_eval_fractions_shape_and_normalization(self, distribution, bottom, top):
        grid = _make_3d_grid()
        layer = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "toa_altitude": grid.levels[-1],
                "grid": grid,
            },
            bottom=bottom,
            top=top,
            distribution=distribution,
        )

        fractions = layer.eval_fractions(grid)
        spatial_shape = fractions.shape[:-1]

        z_centers = grid.layers.m_as(ureg.km)
        bottom_grid = np.broadcast_to(bottom.m_as(ureg.km), spatial_shape)
        top_grid = np.broadcast_to(top.m_as(ureg.km), spatial_shape)

        for idx in np.ndindex(spatial_shape):
            in_range = (z_centers >= bottom_grid[idx]) & (z_centers <= top_grid[idx])
            col = fractions[idx]
            assert np.isclose(col.sum(), 1.0)
            assert np.all(col[in_range] > 0.0)
            assert np.allclose(col[~in_range], 0.0)

    def test_eval_fractions_with_3d_distribution(self):
        grid = _make_3d_grid()
        n_z = grid.layers.size
        values = np.zeros((2, 2, n_z))
        peak = np.arange(4).reshape(2, 2) % n_z
        np.put_along_axis(values, peak[..., np.newaxis], 1.0, axis=-1)

        # bottom/top must share the distribution's own (x, y) grid shape
        bottom = np.full((2, 2), grid.levels[0].m) * grid.levels.units
        top = np.full((2, 2), grid.levels[-1].m) * grid.levels.units

        particles = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "toa_altitude": grid.levels[-1],
                "grid": grid,
            },
            bottom=bottom,
            top=top,
            distribution=ArrayParticleDistribution(values=values, method="nearest"),
        )

        fractions = particles.eval_fractions(grid)
        assert fractions.shape == (2, 2, n_z)
        assert np.allclose(fractions.sum(axis=-1), 1.0)
        assert not np.allclose(fractions[0, 0], fractions[0, 1])
        assert not np.allclose(fractions[0, 0], fractions[1, 0])

    def test_eval_fractions_uniform_is_flat(self):
        grid = _make_3d_grid()
        layer = ParticleOTComponent(
            bottom=1.0 * ureg.km, top=4.0 * ureg.km, distribution="uniform"
        )

        fractions = layer.eval_fractions(grid)
        nonzero = fractions[fractions > 0.0]
        assert np.allclose(nonzero, nonzero[0])

    def test_eval_fractions_irregular_levels(self):
        levels = [0.0, 0.1, 0.2, 2.0] * ureg.km
        grid = CartesianGrid(
            [-1.0, 1.0] * ureg.km, [-1.0, 1.0] * ureg.km, levels=levels, regular=False
        )
        layer = ParticleOTComponent(
            bottom=0.0 * ureg.km, top=2.0 * ureg.km, distribution="uniform"
        )

        fractions = layer.eval_fractions(grid)
        np.testing.assert_allclose(fractions.ravel(), [0.05, 0.05, 0.9])

    @pytest.mark.parametrize(
        "bottom, top",
        [
            (1.0 * ureg.km, 4.0 * ureg.km),
            (
                np.array([[1.0, 1.5], [2.0, 2.5]]) * ureg.km,
                np.array([[3.0, 3.5], [4.0, 4.5]]) * ureg.km,
            ),
        ],
        ids=["scalar_extent", "varying_extent"],
    )
    @pytest.mark.parametrize(
        "tau_ref",
        [
            0.5 * ureg.dimensionless,
            np.array([[0.2, 0.5], [1.0, 2.0]]) * ureg.dimensionless,
        ],
        ids=["scalar_tau_ref", "varying_tau_ref"],
    )
    def test_eval_sigma_t_broadcast(
        self, mode_mono, particle_dataset_path, bottom, top, tau_ref
    ):
        grid = _make_3d_grid()
        w_ref = 550 * ureg.nm

        layer = ParticleOTComponent(
            geometry={
                "type": "plane_parallel",
                "toa_altitude": grid.levels[-1],
                "grid": grid,
            },
            particle_properties=particle_dataset_path,
            bottom=bottom,
            top=top,
            tau_ref=tau_ref,
            w_ref=w_ref,
        )

        si = SpectralIndex.new(w=w_ref)
        sigma_t = layer.eval_sigma_t(si, grid).m_as("km^-1")
        albedo = layer.eval_albedo(si, grid).m_as(ureg.dimensionless)
        sigma_s = layer.eval_sigma_s(si, grid).m_as("km^-1")
        sigma_a = layer.eval_sigma_a(si, grid).m_as("km^-1")
        fractions = layer.eval_fractions(grid)

        sigma_t, albedo, sigma_s, sigma_a, fractions = np.broadcast_arrays(
            sigma_t, albedo, sigma_s, sigma_a, fractions
        )
        spatial_shape = sigma_t.shape[:-1]

        delta_z = np.diff(grid.levels.m_as("km"))[0]
        tau = np.sum(sigma_t * delta_z, axis=-1)
        expected_tau = np.broadcast_to(tau_ref.m_as(ureg.dimensionless), spatial_shape)
        np.testing.assert_allclose(tau, expected_tau)

        np.testing.assert_allclose(sigma_s, sigma_t * albedo, rtol=1e-6)
        np.testing.assert_allclose(sigma_a, sigma_t * (1.0 - albedo), rtol=1e-6)

        for idx in np.ndindex(spatial_shape):
            nonzero = fractions[idx] > 0.0
            ratios = sigma_t[idx][nonzero] / fractions[idx][nonzero]
            np.testing.assert_allclose(ratios, ratios[0], rtol=1e-6)

        if np.prod(spatial_shape, dtype=int) > 1 and np.size(tau_ref) > 1:
            assert not np.allclose(tau, tau.flat[0])

    @pytest.mark.parametrize(
        "has_absorption, has_scattering, expected",
        [
            (
                True,
                True,
                {
                    "albedo": "in_01",
                    "sigma_t": 1.0 / ureg.km,
                    "sigma_a": "positive",
                    "sigma_s": "positive",
                },
            ),
            (
                False,
                True,
                {
                    "albedo": 1.0 * ureg.dimensionless,
                    "sigma_t": "positive",
                    "sigma_a": 0.0 / ureg.km,
                    "sigma_s": "sigma_t",
                },
            ),
            (
                True,
                False,
                {
                    "albedo": 0.0 * ureg.dimensionless,
                    "sigma_t": "positive",
                    "sigma_a": "sigma_t",
                    "sigma_s": 0.0 / ureg.km,
                },
            ),
            (False, False, "raise"),
        ],
        ids=["both", "noabs", "noscat", "none"],
    )
    def test_switches(
        self, mode_mono, has_absorption, has_scattering, expected, particle_dataset_path
    ):
        try:
            bottom = 0.0 * ureg.km
            top = 1.0 * ureg.km
            particles = ParticleOTComponent(
                particle_properties=particle_dataset_path,
                geometry={
                    "type": "plane_parallel",
                    "ground_altitude": bottom,
                    "toa_altitude": top,
                },
                tau_ref=1.0,
                has_absorption=has_absorption,
                has_scattering=has_scattering,
            )
            grid = particles.geometry.grid
            si = SpectralIndex.new(w=550.0 * ureg.nm)

            for field in ["albedo", "sigma_t", "sigma_a", "sigma_s"]:
                expected_value = expected[field]
                method = f"eval_{field}_mono"
                result = getattr(particles, method)(si, grid)

                if isinstance(expected_value, pint.Quantity):
                    np.testing.assert_allclose(
                        result.m_as(expected_value.units),
                        expected_value,
                        err_msg=f"Check of {method}() failed",
                    )

                elif expected_value == "in_01":
                    assert np.all((result > 0.0) & (result < 1.0)), (
                        f"Check of {method}() failed, some values are not in ]0, 1[ "
                        f"(got {result})"
                    )

                elif expected_value == "positive":
                    assert np.all(result > 0.0), (
                        f"Check of {method}() failed, some values are ≤0 (got {result})"
                    )

                elif expected_value == "sigma_t":
                    expected_value = particles.eval_sigma_t_mono(si, grid)
                    np.testing.assert_allclose(
                        result.m_as(expected_value.units),
                        expected_value.m,
                        err_msg=f"Check of {method}() failed, {field} and sigma_t should be identical",
                    )

                else:
                    raise RuntimeError

        except ValueError as e:
            assert expected == "raise"
            assert "while validating has_absorption" in str(e)

    def test_wavelength_alignment(self, particle_properties_test):
        """
        The single-scattering property dataset should contain the reference wavelength.
        """
        particle_properties = particle_properties_test
        w1, w2 = particle_properties.w[[1, 2]]

        assert ParticleOTComponent(
            particle_properties=particle_properties, tau_ref=1.0, w_ref=w1
        )

        with pytest.warns(
            UserWarning,
            match="dataset does not contain the selected reference wavelength",
        ):
            ParticleOTComponent(
                particle_properties=particle_properties,
                tau_ref=1.0,
                w_ref=0.5 * (w1 + w2),
            )

    def test_from_ms_voxel_invalid_voxel_raises(self):
        """from_ms_voxel raises when the requested voxel index has no cloud."""
        ms = make_particle_ms_component(w=(1.0,))

        with pytest.raises(ValueError, match="No cloud voxel"):
            ParticleOTComponent.from_ms_voxel(
                ms, w=ureg.Quantity(1.0, "micron"), ix=999, iy=999, iz=999
            )

    def test_from_ms_voxel_tau_ref_concentrated_at_voxel(self, mode_mono):
        """from_ms_voxel places the whole voxel's tau_ref at its own (x, y) cell, zero elsewhere."""
        ms = make_particle_ms_component(
            n_x=2,
            n_y=2,
            n_z=2,
            w=(1.0,),
            mass_concentration=0.5,
            ext_value=2.0,
            ssa_value=0.6,
        )
        grid = ms.geometry.grid
        w = ureg.Quantity(1.0, "micron")

        layer = ParticleOTComponent.from_ms_voxel(ms, w=w, ix=0, iy=1, iz=0)

        assert isinstance(layer, ParticleOTComponent)
        assert layer.bottom == grid.levels[0]
        assert layer.top == grid.levels[1]
        assert layer.w_ref == w

        tau_ref = layer.tau_ref.m_as("dimensionless")
        assert tau_ref.shape == (grid.n_x_cells, grid.n_y_cells)

        mask = np.zeros_like(tau_ref, dtype=bool)
        mask[0, 1] = True
        layer_height_km = np.diff(grid.levels.m_as("km"))[0]
        expected_tau = (
            2.0 * 0.5 * layer_height_km
        )  # (ext_value * mass_concentration) * height
        np.testing.assert_allclose(tau_ref[mask], expected_tau)
        np.testing.assert_allclose(tau_ref[~mask], 0.0)

    @pytest.mark.parametrize(
        "method, kwargs",
        [
            ("from_ms_voxel", {"ix": 0, "iy": 1, "iz": 0}),
            ("from_ms_composition", {"i_reff": 0, "i_veff": 0}),
        ],
    )
    def test_from_ms_custom_bindings(self, mode_mono, method, kwargs):
        """from_ms_* read profile variables through the component's amount and state variable bindings."""
        ms = make_particle_ms_component(
            n_x=2, n_y=2, n_z=2, w=(1.0,), mass_concentration=0.5, ext_value=2.0
        )
        renamed = attrs.evolve(
            ms,
            profile=ms.profile.data.rename(
                {"reff": "r_eff", "veff": "v_eff", "mass_concentration": "lwc"}
            ),
            state_variables={"reff": "r_eff", "veff": "v_eff"},
            amount="lwc",
        )
        w = ureg.Quantity(1.0, "micron")
        constructor = getattr(ParticleOTComponent, method)

        expected = constructor(ms, w=w, **kwargs).tau_ref.m_as("dimensionless")
        result = constructor(renamed, w=w, **kwargs).tau_ref.m_as("dimensionless")
        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "method, kwargs",
        [
            ("from_ms_voxel", {"ix": 0, "iy": 1, "iz": 0}),
            ("from_ms_composition", {"i_reff": 0, "i_veff": 0}),
        ],
    )
    def test_from_ms_forwards_grid_and_interactions(self, mode_mono, method, kwargs):
        """from_ms_* use the custom grid in the output geometry and forward has_absorption/has_scattering."""
        ms = make_particle_ms_component(
            n_x=2, n_y=2, n_z=2, w=(1.0,), has_absorption=False
        )
        grid = CartesianGrid(
            x_edges=ms.geometry.grid.x_edges,
            y_edges=ms.geometry.grid.y_edges,
            levels=np.linspace(0.0, 3.0, 5) * ureg.km,
        ).centered()
        constructor = getattr(ParticleOTComponent, method)

        result = constructor(ms, w=ureg.Quantity(1.0, "micron"), grid=grid, **kwargs)
        assert result.geometry.grid is grid
        assert not result.has_absorption
        assert result.has_scattering

    def test_from_ms_composition_matches_ms_component(self, mode_mono):
        """from_ms_composition: when the fixed (reff, veff) matches the component's own composition, per-voxel sigma_t matches exactly."""
        ms = make_particle_ms_component(
            n_x=2,
            n_y=2,
            n_z=3,
            w=(1.0,),
            reff=10.0,
            veff=0.1,
            mass_concentration=0.5,
            ext_value=2.0,
            ssa_value=0.6,
        )
        grid = ms.geometry.grid
        w = ureg.Quantity(1.0, "micron")
        si = MonoSpectralIndex(w=w)

        part_ot = ParticleOTComponent.from_ms_composition(ms, w=w, i_reff=0, i_veff=0)

        assert isinstance(part_ot, ParticleOTComponent)
        assert part_ot.tau_ref.m_as("dimensionless").shape == (
            grid.n_x_cells,
            grid.n_y_cells,
        )
        assert np.all(part_ot.bottom == grid.levels[0])
        assert np.all(part_ot.top == grid.levels[-1])

        sigma_t_ms = ms.eval_sigma_t(si, grid).m_as("1/km")
        sigma_t_ot = part_ot.eval_sigma_t(si, grid).m_as("1/km")
        np.testing.assert_allclose(sigma_t_ot, sigma_t_ms, rtol=1e-8)

    def test_from_ms_composition_irregular_z(self, mode_mono):
        """from_ms_composition preserves density exactly when the source profile has an irregular z-grid."""
        z_edges_src = [0.0, 1.0, 1.5, 4.0]
        target_levels = np.linspace(0.0, 4.0, 9)
        ms, grid = make_z_profile_particle_ms_component(
            z_edges_src, target_levels=target_levels
        )
        w = ureg.Quantity(1.0, "micron")
        si = MonoSpectralIndex(w=w)

        part_ot = ParticleOTComponent.from_ms_composition(ms, w=w, i_reff=0, i_veff=0)

        sigma_t_ms = ms.eval_sigma_t(si, grid).m_as("1/km")
        sigma_t_ot = part_ot.eval_sigma_t(si, grid).m_as("1/km")
        np.testing.assert_allclose(sigma_t_ot, sigma_t_ms, rtol=1e-8)

    def test_from_ms_composition_irregular_target_grid(self, mode_mono):
        """from_ms_composition preserves density on an irregular target grid."""
        ms = make_particle_ms_component(
            n_x=2, n_y=2, n_z=2, w=(1.0,), mass_concentration=0.5, ext_value=2.0
        )
        grid = CartesianGrid(
            x_edges=ms.geometry.grid.x_edges,
            y_edges=ms.geometry.grid.y_edges,
            levels=[0.0, 0.5, 1.0, 3.0] * ureg.km,
            regular=False,
        ).centered()
        w = ureg.Quantity(1.0, "micron")
        si = MonoSpectralIndex(w=w)

        part_ot = ParticleOTComponent.from_ms_composition(
            ms, w=w, i_reff=0, i_veff=0, grid=grid
        )

        sigma_t_ms = ms.eval_sigma_t(si, grid).m_as("1/km")
        sigma_t_ot = part_ot.eval_sigma_t(si, grid).m_as("1/km")
        np.testing.assert_allclose(sigma_t_ot, sigma_t_ms, rtol=1e-8)

    def test_from_ms_composition_zero_density_column(self, mode_mono):
        """
        from_ms_composition: a zero mass_concentration field yields a zero
        tau_ref particle_ot.
        """
        ms = make_particle_ms_component(
            n_x=2, n_y=1, n_z=2, w=(1.0,), mass_concentration=0.0
        )
        w = ureg.Quantity(1.0, "micron")

        part_aot = ParticleOTComponent.from_ms_composition(ms, w=w, i_reff=0, i_veff=0)

        np.testing.assert_allclose(part_aot.tau_ref.m_as("dimensionless"), 0.0)

    def test_spectrally_invariant_cache(self, mode_mono, monkeypatch):
        # Spectrally invariant terms are evaluated once for several wavelengths
        layer = ParticleOTComponent(bottom=0.0, top=5.0 * ureg.km)
        counts = {"distribution": 0, "ext": 0}
        cls_dist, cls_pp = type(layer.distribution), type(layer.particle_properties)
        dist_call, eval_ext = cls_dist.__call__, cls_pp.eval_ext

        def spy_dist(self, x):
            counts["distribution"] += 1
            return dist_call(self, x)

        def spy_ext(self, w):
            counts["ext"] += 1
            return eval_ext(self, w)

        monkeypatch.setattr(cls_dist, "__call__", spy_dist)
        monkeypatch.setattr(cls_pp, "eval_ext", spy_ext)

        for w in [500.0, 600.0]:
            si = SpectralIndex.new(w=w * ureg.nm)
            layer.eval_sigma_t(si)
            layer.eval_albedo(si)

        # One evaluation of the distribution; one of eval_ext for w_ref, plus one
        # per wavelength
        assert counts == {"distribution": 1, "ext": 3}

        # Reassigning a field the cached terms depend on is taken into account
        layer.bottom = 1.0 * ureg.km
        grid = layer.geometry.grid
        expected = ParticleOTComponent(
            bottom=1.0 * ureg.km, top=5.0 * ureg.km
        ).eval_fractions(grid)
        np.testing.assert_allclose(layer.eval_fractions(grid), expected)
