import attrs
import numpy as np
import pytest
import xarray as xr

from eradiate.data.convert import make_prt_core_v1, make_prt_ms_v1
from eradiate.grid import CartesianGrid
from eradiate.radprops._particles import _PHAMAT_LABELS as PHAMAT_LABELS
from eradiate.scenes.atmosphere import ParticleMSComponent, ParticleOTComponent
from eradiate.scenes.core import traverse
from eradiate.scenes.geometry import PlaneParallelGeometry
from eradiate.scenes.phase import (
    GriddedParticlePhaseFunction,
    HenyeyGreensteinPhaseFunction,
)
from eradiate.spectral.index import MonoSpectralIndex
from eradiate.units import unit_registry as ureg

from ._particle_state_helpers import (
    make_particle_ms_component,
    make_profile_dataset,
    make_properties_dataset,
    make_state_profile_dataset,
    make_state_properties_dataset,
    make_z_profile_particle_ms_component,
)


def make_particle_ot(
    w_ref=1.0 * ureg.micron,
    sigma_t_val=1.0,
    ssa_val=0.6,
    tau_ref=1.0,
    n_mu=5,
    bottom=0.0 * ureg.km,
    top=2.0 * ureg.km,
) -> ParticleOTComponent:
    """Build a minimal single-phamat, spatially-uniform :class:`.ParticleOTComponent`."""
    mu = np.linspace(-1.0, 1.0, n_mu)
    theta = np.rad2deg(np.arccos(mu))

    pp_ds = make_prt_core_v1(
        w=ureg.Quantity([w_ref.m_as("micron")], "micron"),
        phamat=["11"],
        mu=ureg.Quantity(mu[np.newaxis, :], "dimensionless"),
        theta=ureg.Quantity(theta[np.newaxis, :], "degree"),
        ext=ureg.Quantity([sigma_t_val], "1/km"),
        ssa=ureg.Quantity([ssa_val], "dimensionless"),
        phase=ureg.Quantity(np.ones((1, 1, n_mu)), "1/sr"),
        pmom=np.zeros((1, 1)),
    )

    grid = CartesianGrid(
        x_edges=np.array([-1.0, 1.0]) * ureg.km,
        y_edges=np.array([-1.0, 1.0]) * ureg.km,
        levels=np.array([bottom.m_as("km"), top.m_as("km")]) * ureg.km,
    )
    geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])

    return ParticleOTComponent(
        bottom=bottom,
        top=top,
        distribution="uniform",
        w_ref=w_ref,
        tau_ref=ureg.Quantity(tau_ref, "dimensionless"),
        particle_properties=pp_ds,
        geometry=geometry,
    )


class TestParticleMSComponent:
    def test_construct(self):
        """A ParticleMSComponent can be constructed from a profile and a properties dataset."""
        assert isinstance(make_particle_ms_component(), ParticleMSComponent)

    def test_convert_passthrough(self):
        """ParticleMSComponent.convert returns an existing instance unchanged."""
        component = make_particle_ms_component()
        assert ParticleMSComponent.convert(component) is component

    def test_convert_from_dict(self):
        """A dict (with 'type' omitted) is routed through atmosphere_factory,
        defaulting to the 'particle_ms' type id, to build a ParticleMSComponent."""
        grid = CartesianGrid(
            x_edges=np.array([0.0, 1.0, 2.0]) * ureg.km,
            y_edges=np.array([0.0, 1.0, 2.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0, 3.0]) * ureg.km,
        )
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])

        result = ParticleMSComponent.convert(
            {
                "profile": make_profile_dataset(grid),
                "properties": make_properties_dataset(),
                "geometry": geometry,
            }
        )
        assert isinstance(result, ParticleMSComponent)

    def test_convert_rejects_wrong_type(self):
        """A value that is neither a dict nor a ParticleMSComponent instance is rejected."""
        with pytest.raises(TypeError):
            ParticleMSComponent.convert(object())

    @pytest.mark.parametrize(
        "z_edges",
        [[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 1.5, 4.0]],
        ids=["regular", "irregular"],
    )
    def test_profile_regular_grid(self, z_edges):
        """_profile_regular_grid halves the profile's smallest z-gap and preserves x/y extent."""
        grid = CartesianGrid(
            x_edges=np.array([0.0, 2.0, 4.0]) * ureg.km,
            y_edges=np.array([1.0, 3.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0, 3.0, 4.0]) * ureg.km,
        )
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])
        profile = make_profile_dataset(grid, z_edges=z_edges)
        ms = ParticleMSComponent(
            profile=profile, properties=make_properties_dataset(), geometry=geometry
        )

        reg_grid = ms._profile_regular_grid()

        z_edges = np.asarray(z_edges)
        min_gap = np.diff(z_edges).min()
        levels_km = reg_grid.levels.m_as("km")

        np.testing.assert_allclose(levels_km[0], z_edges[0])
        np.testing.assert_allclose(levels_km[-1], z_edges[-1])
        np.testing.assert_allclose(np.diff(levels_km), min_gap / 2.0)

        assert reg_grid.n_x_cells == grid.n_x_cells
        assert reg_grid.n_y_cells == grid.n_y_cells
        x_edges_km = reg_grid.x_edges.m_as("km")
        np.testing.assert_allclose(x_edges_km[0], -x_edges_km[-1])

    @pytest.mark.parametrize(
        "has_absorption, has_scattering, expected",
        [
            (
                True,
                True,
                {"sigma_t": 1.0, "albedo": 0.6, "sigma_s": 0.6, "sigma_a": 0.4},
            ),
            (
                True,
                False,
                {"sigma_t": 0.4, "albedo": 0.0, "sigma_s": 0.0, "sigma_a": 0.4},
            ),
            (
                False,
                True,
                {"sigma_t": 0.6, "albedo": 1.0, "sigma_s": 0.6, "sigma_a": 0.0},
            ),
        ],
        ids=["absorbing_and_scattering", "absorbing_only", "scattering_only"],
    )
    def test_eval_family_values(self, has_absorption, has_scattering, expected):
        """sigma_t/albedo/sigma_s/sigma_a are consistent under all has_absorption/has_scattering combinations."""
        ms = make_particle_ms_component(
            w=(1.0,),
            mass_concentration=0.5,
            ext_value=2.0,
            ssa_value=0.6,
            has_absorption=has_absorption,
            has_scattering=has_scattering,
        )
        si = MonoSpectralIndex(w=ureg.Quantity(1.0, "micron"))
        shape = (
            ms.geometry.grid.n_x_cells,
            ms.geometry.grid.n_y_cells,
            ms.geometry.grid.n_z_cells,
        )

        sigma_t = ms.eval_sigma_t(si)
        assert sigma_t.shape == shape
        np.testing.assert_allclose(sigma_t.m_as("1/km"), expected["sigma_t"])

        albedo = ms.eval_albedo(si)
        assert albedo.units == ureg.dimensionless
        np.testing.assert_allclose(albedo.m_as("dimensionless"), expected["albedo"])

        sigma_s = ms.eval_sigma_s(si)
        assert sigma_s.shape == shape
        np.testing.assert_allclose(sigma_s.m_as("1/km"), expected["sigma_s"])

        sigma_a = ms.eval_sigma_a(si)
        assert sigma_a.shape == shape
        np.testing.assert_allclose(sigma_a.m_as("1/km"), expected["sigma_a"])

    def test_eval_family_no_absorption_no_scattering(self):
        """Disabling both has_absorption and has_scattering raises at construction."""
        with pytest.raises(ValueError, match="at least one"):
            make_particle_ms_component(
                w=(1.0,), has_absorption=False, has_scattering=False
            )

    def test_eval_sigma_t_outside_cloud(self):
        """Voxels outside the profile's z-extent get zero sigma_t."""
        ms, target_grid = make_z_profile_particle_ms_component(
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], np.arange(-1.0, 6.1, 1.0)
        )
        si = MonoSpectralIndex(w=ureg.Quantity(1.0, "micron"))

        sigma_t = ms.eval_sigma_t(si, target_grid).m_as("1/km").ravel()

        np.testing.assert_allclose(sigma_t[[0, -1]], 0.0)
        assert np.all(sigma_t[1:-1] > 0.0)

    def test_reff_veff_interpolation_and_clipping(self):
        """
        ext/ssa are interpolated continuously against each voxel's own
        reff/veff (dense, no ragged structure); voxels sitting outside the
        properties grid range are clipped rather than turning into NaN.
        """
        grid = CartesianGrid(
            x_edges=np.array([-1.0, 0.0, 1.0]) * ureg.km,
            y_edges=np.array([-1.0, 1.0]) * ureg.km,
            levels=np.array([0.0, 1.0]) * ureg.km,
        )
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])

        # One voxel with reff inside the grid (interpolated), one with reff far
        # outside the grid range (must clip, not NaN).
        profile = xr.Dataset(
            data_vars={
                "reff": (["z", "y", "x"], [[[15.0, 1000.0]]], {"units": "micron"}),
                "veff": (["z", "y", "x"], [[[0.1, 0.1]]], {"units": "dimensionless"}),
                "mass_concentration": (
                    ["z", "y", "x"],
                    [[[1.0, 1.0]]],
                    {"units": "g/m^3"},
                ),
            },
            coords={
                "x_edges": (
                    ["x_edges"],
                    grid.x_edges.m_as("km"),
                    {"units": "kilometer"},
                ),
                "y_edges": (
                    ["y_edges"],
                    grid.y_edges.m_as("km"),
                    {"units": "kilometer"},
                ),
                "z_edges": (
                    ["z_edges"],
                    grid.levels.m_as("km"),
                    {"units": "kilometer"},
                ),
            },
        )
        properties = make_properties_dataset(
            reff=[10.0, 20.0],
            veff=0.1,
            w=(1.0,),
            ext_value=np.array([2.0, 4.0]).reshape(1, 2, 1),
        )

        ms = ParticleMSComponent(
            profile=profile, properties=properties, geometry=geometry
        )
        si = MonoSpectralIndex(w=ureg.Quantity(1.0, "micron"))

        sigma_t = ms.eval_sigma_t(si).m_as("1/km")
        assert np.all(np.isfinite(sigma_t))

        # Voxel 0 (reff=15, midway between 10 and 20): linearly interpolated.
        np.testing.assert_allclose(sigma_t[0, 0, 0], 3.0)
        # Voxel 1 (reff=1000, clipped to the grid's max of 20): same as reff=20.
        np.testing.assert_allclose(sigma_t[1, 0, 0], 4.0)

    def test_phase_returns_particle_phase(self):
        """The phase property builds a GriddedParticlePhaseFunction matching the component's own grids."""
        ms = make_particle_ms_component(w=(1.0,))

        phase = ms.phase

        assert isinstance(phase, GriddedParticlePhaseFunction)

        np.testing.assert_allclose(
            phase.grid_1.m_as("micron"),
            ms.properties.state_coord("reff").m_as("micron").astype(np.float64),
        )
        np.testing.assert_allclose(
            phase.grid_2.m_as(ureg.dimensionless),
            ms.properties.state_coord("veff")
            .m_as(ureg.dimensionless)
            .astype(np.float64),
        )

    def test_phase_rebuilds_on_each_access(self):
        """Each access to phase builds a fresh GriddedParticlePhaseFunction instance."""
        ms = make_particle_ms_component(w=(1.0,))
        assert ms.phase is not ms.phase

    def test_phase_override_bypasses_construction(self):
        """Setting phase short-circuits the phase property's normal construction."""
        ms = attrs.evolve(make_particle_ms_component(w=(1.0,)), phase={"type": "hg"})
        assert isinstance(ms.phase, HenyeyGreensteinPhaseFunction)

    def test_eval_phase_data_matches_grid_evals(self):
        """_eval_phase_data flattens eval_phase's result and combines it with _eval_ext_ssa_grid's."""
        ms = make_particle_ms_component(w=(1.0,))
        si = MonoSpectralIndex(w=ureg.Quantity(1.0, "micron"))

        data = ms._eval_phase_data(si)

        n_reff, n_veff = ms.properties.state_shape
        mu, phase = ms.properties.eval_phase(si.w)
        n_phamat, _, _, max_len = phase.shape
        expected_mu = mu.reshape(n_reff * n_veff, max_len)
        expected_phase = phase.reshape(n_phamat, n_reff * n_veff, max_len).transpose(
            1, 0, 2
        )
        expected_ext, expected_ssa = ms._eval_ext_ssa_grid(si)

        np.testing.assert_allclose(data["mu"], expected_mu)
        np.testing.assert_allclose(data["phase"], expected_phase)
        ext_unit = ureg.km**-1 / (ureg.gram / ureg.meter**3)
        np.testing.assert_allclose(
            data["ext"].m_as(ext_unit), expected_ext.m_as(ext_unit)
        )
        np.testing.assert_allclose(
            data["ssa"].m_as(ureg.dimensionless), expected_ssa.m_as(ureg.dimensionless)
        )
        assert data["max_union_size"] == ms.properties.max_union_size

    def test_template_and_params_phase_keys(self, mode_mono):
        """The phase function exposes the expected kernel dict keys."""
        ms = make_particle_ms_component(w=(1.0,))

        template = traverse(ms.phase)[0].data
        for key in [
            "type",
            "r_eff_volume.grid",
            "v_eff_volume.grid",
            "r_eff_grid",
            "v_eff_grid",
            "nodes",
            "phase_mueller",
            "grid_start",
        ]:
            assert key in template

        params = traverse(ms.phase)[1].data
        for key in ["nodes", "phase_mueller", "grid_start"]:
            assert key in params

    def test_to_profile_regular_grid(self):
        """to_profile_regular_grid returns a copy with a regularized geometry, sharing profile/properties."""
        ms = make_particle_ms_component(w=(1.0,))

        result = ms.to_profile_regular_grid()

        assert result is not ms
        assert isinstance(result, ParticleMSComponent)
        expected_grid = ms._profile_regular_grid()
        np.testing.assert_allclose(
            result.geometry.grid.levels.m_as("km"), expected_grid.levels.m_as("km")
        )
        np.testing.assert_allclose(
            result.geometry.width.m_as("km"), ms.geometry.width.m_as("km")
        )
        assert result.profile is ms.profile
        assert result.properties is ms.properties

    def test_properties_requires_size_distribution(self):
        """Constructing a ParticleMSComponent with a properties dataset lacking reff/veff raises."""
        grid = CartesianGrid(
            x_edges=np.array([-1.0, 1.0]) * ureg.km,
            y_edges=np.array([-1.0, 1.0]) * ureg.km,
            levels=np.array([0.0, 1.0]) * ureg.km,
        ).centered()
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])
        profile = make_profile_dataset(grid)

        mu = np.linspace(-1.0, 1.0, 5)
        theta = np.rad2deg(np.arccos(mu))
        properties_no_size_dist = make_prt_core_v1(
            w=ureg.Quantity([1.0], "micron"),
            phamat=["11"],
            mu=ureg.Quantity(mu[np.newaxis, :], "dimensionless"),
            theta=ureg.Quantity(theta[np.newaxis, :], "degree"),
            ext=ureg.Quantity([1.0], "1/km"),
            ssa=ureg.Quantity([0.6], "dimensionless"),
            phase=ureg.Quantity(np.ones((1, 1, 5)), "1/sr"),
            pmom=np.zeros((1, 1)),
        )

        with pytest.raises(ValueError, match=r"reff.*veff"):
            ParticleMSComponent(
                profile=profile, properties=properties_no_size_dist, geometry=geometry
            )

    @pytest.mark.parametrize("wrong", ["wrong_order", "wrong_name"])
    def test_state_dims_wrong_raises(self, wrong):
        """Properties with state dimensions other than ('reff', 'veff'), in
        that order, are rejected."""
        ms = make_particle_ms_component()
        kwargs = {}
        if wrong == "wrong_order":
            properties = ms.properties.data.transpose(
                "phamat", "w", "veff", "reff", ...
            )
            profile = ms.profile
        else:
            properties = make_state_properties_dataset(
                {"hum": np.array([0.0, 90.0]) * ureg.percent}
            )
            profile = make_state_profile_dataset(
                ms.geometry.grid,
                {
                    "hum": 50.0 * ureg.percent,
                    "mass_concentration": 1.0 * ureg("g/m^3"),
                },
            )
            kwargs["state_variables"] = {"hum": "hum"}

        with pytest.raises(ValueError, match=r"state dimensions \('reff', 'veff'\)"):
            ParticleMSComponent(
                profile=profile,
                properties=properties,
                geometry=ms.geometry,
                **kwargs,
            )

    def test_missing_amount_raises(self):
        """Constructing with an amount absent from the profile raises."""
        ms = make_particle_ms_component()
        with pytest.raises(ValueError, match="no amount variable 'lwc'"):
            ParticleMSComponent(
                profile=ms.profile,
                properties=ms.properties,
                geometry=ms.geometry,
                amount="lwc",
            )

    def test_from_particle_ot_roundtrip(self, mode_mono):
        """
        from_particle_ot preserves total sigma_t and albedo relative to the
        source particle_ot.
        """
        layer = make_particle_ot(sigma_t_val=1.0, ssa_val=0.6)
        si_ref = MonoSpectralIndex(w=layer.w_ref)

        component = ParticleMSComponent.from_particle_ot(
            layer,
            mass_concentration=ureg.Quantity(1e-3, "g/m^3"),
            reff=ureg.Quantity(10.0, "micron"),
            veff=ureg.Quantity(0.1, "dimensionless"),
        )

        assert isinstance(component, ParticleMSComponent)
        np.testing.assert_allclose(
            component.properties.state_coord("reff").m_as("micron"), [10.0]
        )
        np.testing.assert_allclose(
            component.properties.state_coord("veff").m_as(ureg.dimensionless), [0.1]
        )

        layer_sigma_t_sum = layer.eval_sigma_t(si_ref).m_as("1/km").sum()
        component_sigma_t = component.eval_sigma_t(si_ref)
        np.testing.assert_allclose(
            component_sigma_t.m_as("1/km").sum(), layer_sigma_t_sum, rtol=1e-6
        )

        component_albedo = component.eval_albedo(si_ref)
        mask = component_sigma_t.m > 0
        assert np.any(mask)
        np.testing.assert_allclose(
            component_albedo.m_as("dimensionless")[mask], 0.6, rtol=1e-6
        )

    def test_from_particle_ot_custom_grid(self, mode_mono):
        """
        from_particle_ot evaluates onto an explicitly given grid instead of the
        particle_ot's own.
        """
        layer = make_particle_ot()
        custom_grid = CartesianGrid(
            x_edges=np.array([-2.0, 2.0]) * ureg.km,
            y_edges=np.array([-2.0, 2.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0]) * ureg.km,
        )

        component = ParticleMSComponent.from_particle_ot(
            layer,
            mass_concentration=ureg.Quantity(1e-3, "g/m^3"),
            reff=ureg.Quantity(10.0, "micron"),
            veff=ureg.Quantity(0.1, "dimensionless"),
            grid=custom_grid,
        )

        np.testing.assert_allclose(
            component.geometry.grid.x_edges.m_as("km"), custom_grid.x_edges.m_as("km")
        )

    # from_particle_ot() computes pmom from the deliberately unnormalized phase
    @pytest.mark.filterwarnings("ignore:Phase function not normalized")
    def test_theta_convention_consistency(self, mode_mono):
        """composition_to_particle_ot/from_particle_ot preserve theta/mu ordering through a round trip."""
        theta_values_desc = np.array([180.0, 150.0, 100.0, 20.0, 0.0])
        mu_values_asc = np.cos(np.deg2rad(theta_values_desc))
        n_theta = len(theta_values_desc)

        grid = CartesianGrid(
            x_edges=np.array([-1.0, 1.0]) * ureg.km,
            y_edges=np.array([-1.0, 1.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0]) * ureg.km,
        )
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])
        profile = make_profile_dataset(
            grid, reff=10.0, veff=0.1, mass_concentration=1e-3
        )

        properties = make_prt_ms_v1(
            w=np.array([1.0]) * ureg.micron,
            phamat=PHAMAT_LABELS[4],
            mu=ureg.Quantity(
                mu_values_asc[np.newaxis, np.newaxis, np.newaxis, :], "dimensionless"
            ),
            theta=ureg.Quantity(
                theta_values_desc[np.newaxis, np.newaxis, np.newaxis, :], "degree"
            ),
            ext=np.full((1, 1, 1), 1.0) * ureg("km^-1 / (g / m^3)"),
            ssa=np.full((1, 1, 1), 0.8) * ureg.dimensionless,
            phase=ureg.Quantity(
                np.broadcast_to(theta_values_desc, (4, 1, 1, 1, n_theta)).copy(), "1/sr"
            ),
            # Bypass automatic pmom computation: the raw (unnormalized) phase
            # values are a deliberate proxy for round-trip checks below, not a
            # physically valid phase function.
            pmom=np.zeros((1, 1, 1, 1)),
            reff=np.array([10.0]) * ureg.micron,
            veff=np.array([0.1]) * ureg.dimensionless,
        )
        ms = ParticleMSComponent(
            profile=profile, properties=properties, geometry=geometry
        )

        layer = ParticleOTComponent.from_ms_voxel(
            ms, w=ureg.Quantity(1.0, "micron"), ix=0, iy=0, iz=0
        )

        pp = layer.particle_properties
        mu = pp.data["mu"].values[0]
        assert np.all(np.diff(mu) > 0)
        np.testing.assert_allclose(pp.phase.values[0, :, 0], np.rad2deg(np.arccos(mu)))

        field2 = ParticleMSComponent.from_particle_ot(
            layer,
            mass_concentration=ureg.Quantity(1e-3, "g/m^3"),
            reff=ureg.Quantity(10.0, "micron"),
            veff=ureg.Quantity(0.1, "dimensionless"),
        )

        np.testing.assert_allclose(
            field2.properties.data["theta"].values.ravel(), theta_values_desc
        )
        np.testing.assert_allclose(
            field2.properties.data["phase"].values[0].ravel(), theta_values_desc
        )

    def test_multi_reff_veff_ws(self, mode_mono):
        """End-to-end check with genuinely multi-reff, multi-veff, and multi-wavelength data."""
        reff_vals = np.array([10.0, 20.0])
        veff_vals = np.array([0.1, 0.2])
        w_nodes = np.array([0.5, 1.0, 1.5])
        n_theta = 5
        nreff, nveff, nw = 2, 2, 3

        mu_1d = np.linspace(-1.0, 1.0, n_theta)
        mu = np.tile(mu_1d, (nw, nreff, nveff, 1))
        theta = np.degrees(np.arccos(mu))
        phase = np.ones((4, nw, nreff, nveff, n_theta))

        ext = np.zeros((nw, nreff, nveff))
        ssa = np.zeros((nw, nreff, nveff))
        ext[:, 0, 0], ext[:, 1, 0] = 2.0, 4.0
        ext[:, 0, 1], ext[:, 1, 1] = 3.0, 6.0
        ssa[:, :, 0] = 0.6
        ssa[:, :, 1] = 0.9

        properties = make_prt_ms_v1(
            w=w_nodes * ureg.micron,
            phamat=PHAMAT_LABELS[4],
            mu=mu * ureg.dimensionless,
            theta=theta * ureg.degree,
            ext=ext * ureg("km^-1 / (g / m^3)"),
            ssa=ssa * ureg.dimensionless,
            phase=phase * ureg("1/sr"),
            reff=reff_vals * ureg.micron,
            veff=veff_vals * ureg.dimensionless,
        )
        assert properties.sizes["reff"] == 2
        assert properties.sizes["veff"] == 2
        assert properties.sizes["w"] == 3

        grid = CartesianGrid(
            x_edges=np.array([-1.0, 1.0]) * ureg.km,
            y_edges=np.array([-1.0, 1.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0]) * ureg.km,
        ).centered()
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])

        profile = make_profile_dataset(
            grid, reff=10.0, veff=0.15, mass_concentration=0.5
        )

        ms = ParticleMSComponent(
            profile=profile, properties=properties, geometry=geometry
        )

        si = MonoSpectralIndex(w=ureg.Quantity(0.8, "micron"))
        shape = (grid.n_x_cells, grid.n_y_cells, grid.n_z_cells)

        expected_ext = 0.5 * 2.0 + 0.5 * 3.0
        expected_ssa = 0.5 * 0.6 + 0.5 * 0.9

        sigma_t = ms.eval_sigma_t(si)
        assert sigma_t.shape == shape
        np.testing.assert_allclose(sigma_t.m_as("1/km"), expected_ext * 0.5, rtol=1e-6)

        albedo = ms.eval_albedo(si)
        assert albedo.shape == shape
        np.testing.assert_allclose(
            albedo.m_as("dimensionless"), expected_ssa, rtol=1e-6
        )

        phase = ms.phase
        assert isinstance(phase, GriddedParticlePhaseFunction)
        np.testing.assert_allclose(phase.grid_1.m_as("micron"), reff_vals)
        np.testing.assert_allclose(phase.grid_2.m_as(ureg.dimensionless), veff_vals)

        params = traverse(ms.phase)[1].data
        for key in ["nodes", "phase_mueller", "grid_start", "sigma_s_weight"]:
            assert key in params
