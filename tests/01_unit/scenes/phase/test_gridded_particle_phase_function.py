import mitsuba as mi
import numpy as np
import pytest

from eradiate import KernelContext
from eradiate import unit_registry as ureg
from eradiate.grid import CartesianGrid
from eradiate.scenes.core import traverse
from eradiate.scenes.geometry import PlaneParallelGeometry, SphericalShellGeometry
from eradiate.scenes.phase import GriddedParticlePhaseFunction
from eradiate.spectral.index import MonoSpectralIndex
from eradiate.testing.types import check_scene_element


def make_phase_data(n_phamat=4):
    """
    Build a dense, NaN-padded 2 r_eff by 1 v_eff mu/phase grid (one pair
    per row): the two pairs have different angle counts, on purpose, to
    exercise ragged compaction. Component ``ci`` (in file ``phamat`` order)
    of r_eff entry 0 has value ``10 * ci`` over 3 angles; entry 1 has
    ``100 + 10 * ci`` over 2 angles (NaN-padded to match entry 0's 3).
    """
    mu = np.array(
        [
            [-1.0, 0.0, 1.0],
            [-1.0, 1.0, np.nan],
        ]
    )

    phase = np.full((2, n_phamat, 3), np.nan)
    for ci in range(n_phamat):
        phase[0, ci, :3] = 10.0 * ci
        phase[1, ci, :2] = 100.0 + 10.0 * ci

    ext = ureg.Quantity(np.array([[2.0], [3.0]]), "1/km")
    ssa = ureg.Quantity(np.array([[0.5], [0.6]]), "dimensionless")

    return {"mu": mu, "phase": phase, "ext": ext, "ssa": ssa, "max_union_size": 5}


def make_spherical_geometry():
    """Build a minimal spherical shell geometry with n_x_cells != n_z_cells."""
    return SphericalShellGeometry(
        grid=[
            np.array([-180.0, 0.0, 180.0]) * ureg.deg,
            np.array([0.0, 180.0]) * ureg.deg,
            np.array([0.0, 1.0, 2.0, 3.0]) * ureg.km,
        ]
    )


def make_particle_phase(
    r_eff_volume=None, v_eff_volume=None, geometry=None, n_phamat=4, **kwargs
):
    """Build a minimal 2-reff by 1-veff :class:`.GriddedParticlePhaseFunction`."""
    # n_x_cells != n_z_cells on purpose: r_eff_volume/v_eff_volume must be
    # shaped (n_x_cells, n_y_cells, n_z_cells), matching GridCoords.shape.
    # With n_x_cells == n_z_cells (as a 1x1xN grid would give), a wrongly
    # transposed array is still broadcast-compatible and the mismatch goes
    # undetected; making them different forces the exact-shape check in
    # _prepare_grid() to actually run.
    if geometry is None:
        grid = CartesianGrid(
            x_edges=np.array([-1.0, 0.0, 1.0]) * ureg.km,
            y_edges=np.array([-1.0, 1.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0, 3.0]) * ureg.km,
        )
        geometry = PlaneParallelGeometry(grid=grid, toa_altitude=grid.levels[-1])
    shape = geometry.grid.shape
    if r_eff_volume is None:
        r_eff_volume = ureg.Quantity(np.full(shape, 10.0), "micron")
    if v_eff_volume is None:
        v_eff_volume = ureg.Quantity(np.full(shape, 0.1), "dimensionless")
    phase_data_dict = make_phase_data(n_phamat)

    kwargs.setdefault("grid_1", ureg.Quantity(np.array([10.0, 20.0]), "micron"))
    kwargs.setdefault("grid_2", ureg.Quantity(np.array([0.1]), "dimensionless"))

    return GriddedParticlePhaseFunction(
        geometry=geometry,
        volume_1=r_eff_volume,
        volume_2=v_eff_volume,
        phase_data=lambda si: phase_data_dict,
        **kwargs,
    )


class TestGriddedParticlePhaseFunction:
    @pytest.mark.parametrize(
        "make_geometry",
        [lambda: None, make_spherical_geometry],
        ids=["plane_parallel", "spherical_shell"],
    )
    def test_kernel_dict(self, mode_mono, make_geometry):
        """
        The kernel template/params expose the expected type, fields and grids.
        In spherical shell geometry, the out-of-shell fill value must not
        push the state volumes' range outside the grids (default fill is 0,
        outside the [10, 20] r_eff grid).
        """
        phase = make_particle_phase(geometry=make_geometry())
        check_scene_element(phase, mi.PhaseFunction)

        template, params = traverse(phase)
        assert template["type"] == "particlephase"
        np.testing.assert_allclose(
            np.array(template["r_eff_grid"]).ravel(), [10.0, 20.0]
        )
        np.testing.assert_allclose(np.array(template["v_eff_grid"]).ravel(), [0.1])

        assert set(params.keys()) == {
            "nodes",
            "phase_mueller",
            "grid_start",
            "sigma_s_weight",
        }

    @pytest.mark.parametrize(
        "n_phamat, expected_mueller_row0",
        [
            # file (11, 12, 33, 34) -> plugin (11, 12, 22=11, 33, 34, 44=33)
            (4, [0.0, 10.0, 0.0, 20.0, 30.0, 20.0]),
            # file (11, 12, 33, 34, 22, 44) -> plugin (11, 12, 22, 33, 34, 44)
            (6, [0.0, 10.0, 40.0, 20.0, 30.0, 50.0]),
        ],
        ids=["spherical", "nonspherical"],
    )
    def test_build_phase_parameters(self, mode_mono, n_phamat, expected_mueller_row0):
        """Ragged (reff, veff) phase data is correctly compacted and expanded to Mueller form."""
        phase = make_particle_phase(n_phamat=n_phamat)
        ctx = KernelContext(si=MonoSpectralIndex(w=ureg.Quantity(1.0, "micron")))

        built = phase._build_phase_parameters(ctx.si)

        np.testing.assert_allclose(
            np.array(built["nodes"]).ravel(), [-1.0, 0.0, 1.0, -1.0, 1.0]
        )
        np.testing.assert_allclose(np.array(built["grid_start"]).ravel(), [0, 3, 5])
        np.testing.assert_allclose(
            np.array(built["sigma_s_weight"]).ravel(), [1.0, 1.8]
        )

        # r_eff entry 0 spans 3 angles, entry 1 spans 2 angles with values
        # offset by 100
        expected_mueller_row1 = [100.0 + x for x in expected_mueller_row0]
        expected_mueller = np.array(
            [expected_mueller_row0] * 3 + [expected_mueller_row1] * 2
        )
        np.testing.assert_allclose(
            np.array(built["phase_mueller"]).ravel(), expected_mueller.flatten()
        )

    def test_r_eff_volume_wrong_axis_order_raises(self, mode_mono):
        """r_eff_volume/v_eff_volume must be (n_x_cells, n_y_cells, n_z_cells);
        a (n_z_cells, n_y_cells, n_x_cells) array must be rejected, not silently
        broadcast."""
        grid = CartesianGrid(
            x_edges=np.array([-1.0, 0.0, 1.0]) * ureg.km,
            y_edges=np.array([-1.0, 1.0]) * ureg.km,
            levels=np.array([0.0, 1.0, 2.0, 3.0]) * ureg.km,
        )
        wrong_order = ureg.Quantity(
            np.full((grid.n_z_cells, grid.n_y_cells, grid.n_x_cells), 10.0), "micron"
        )
        phase = make_particle_phase(r_eff_volume=wrong_order)

        with pytest.raises(ValueError, match="Invalid grid shape"):
            check_scene_element(phase, mi.PhaseFunction)

    @pytest.mark.parametrize(
        "grid, match",
        [
            (np.array([[10.0, 20.0]]), "1-D array"),
            (np.array([20.0, 10.0]), "strictly increasing"),
        ],
    )
    def test_r_eff_grid_validation(self, grid, match):
        """r_eff_grid must be a strictly increasing 1-D array."""
        with pytest.raises(ValueError, match=match):
            make_particle_phase(grid_1=grid)

    @pytest.mark.parametrize(
        "grid, match",
        [
            (np.array([20.0, 10.0]), "strictly increasing"),
        ],
    )
    def test_v_eff_grid_validation(self, grid, match):
        """v_eff_grid must be a strictly increasing 1-D array."""
        with pytest.raises(ValueError, match=match):
            make_particle_phase(grid_2=grid)

    def test_r_eff_grid_irregular_accepted(self):
        """r_eff_grid may be strictly increasing without being regularly spaced."""
        make_particle_phase(
            grid_1=ureg.Quantity(np.array([10.0, 15.0, 30.0]), "micron")
        )

    def test_v_eff_grid_irregular_accepted(self):
        """v_eff_grid may be strictly increasing without being regularly spaced."""
        make_particle_phase(
            grid_2=ureg.Quantity(np.array([0.1, 0.15, 0.3]), "dimensionless")
        )
