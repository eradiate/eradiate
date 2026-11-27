import drjit as dr
import mitsuba as mi
import numpy as np

from eradiate import unit_registry as ureg
from eradiate.contexts import KernelContext
from eradiate.grid import CartesianGrid, SphericalGrid
from eradiate.kernel import KernelDict
from eradiate.scenes._gridvolume import generate_gridvolume
from eradiate.scenes.geometry import (
    PlaneParallelGeometry,
    SphericalShellGeometry,
    WrapMode,
)


def _irregular_geometry(levels_km, **kwargs):
    grid = CartesianGrid.from_levels(np.array(levels_km) * ureg.km)
    return PlaneParallelGeometry(grid=grid, **kwargs)


def _irregular_spherical_geometry(levels_km, **kwargs):
    grid = SphericalGrid(
        azimuths=np.array([0.0, 360.0]) * ureg.deg,
        colatitudes=np.array([0.0, 180.0]) * ureg.deg,
        levels=np.array(levels_km) * ureg.km,
        regular=False,
    )
    return SphericalShellGeometry(grid=grid, **kwargs)


class TestGenerateGridvolumeIrregular:
    def test_mapcoordsvolume_dict(self, mode_mono):
        """A geometry with an irregular CartesianGrid produces a
        mapcoordsvolume dict with search/flat and normalized boundaries_z."""
        geometry = _irregular_geometry([0.0, 1.0, 3.0, 10.0])

        d = generate_gridvolume(
            geometry, eval_grid=lambda ctx: np.array([1.0, 2.0, 3.0])
        )

        assert d["type"] == "mapcoordsvolume"
        assert d["mapping"] == "search"
        assert d["backend"] == "flat"
        assert d["wrap_mode"] == "clamp"
        assert "data" in d
        np.testing.assert_allclose(np.array(d["boundaries_z"]), [0.0, 0.1, 0.3, 1.0])

    def test_wrap_mode_passthrough(self, mode_mono):
        """wrap_mode is threaded through for the irregular-Z path, whether
        from the geometry default or an explicit override."""
        geometry = _irregular_geometry([0.0, 1.0, 3.0], wrap_mode=WrapMode.REPEAT)

        d = generate_gridvolume(geometry, eval_grid=lambda ctx: np.array([1.0, 2.0]))
        assert d["wrap_mode"] == "repeat"

        d = generate_gridvolume(
            geometry,
            eval_grid=lambda ctx: np.array([1.0, 2.0]),
            wrap_mode="mirror",
        )
        assert d["wrap_mode"] == "mirror"

    def test_loadable(self, mode_mono):
        """The rendered kernel dict is accepted by mi.load_dict and
        evaluates to the expected value in each layer."""
        geometry = _irregular_geometry([0.0, 1.0, 3.0, 10.0])

        d = generate_gridvolume(
            geometry, eval_grid=lambda ctx: np.array([1.0, 2.0, 3.0])
        )
        rendered = KernelDict({"volume": d}).render(KernelContext())
        volume = mi.load_dict(rendered["volume"])

        it = mi.Interaction3f()
        # Altitudes in metres, one in each layer
        for altitude, expected in [(500.0, 1.0), (2000.0, 2.0), (6500.0, 3.0)]:
            it.p = [0.0, 0.0, altitude]
            assert dr.allclose(volume.eval_1(it), expected), altitude


class TestGenerateGridvolumeIrregularSpherical:
    def test_mapcoordsvolume_dict(self, mode_mono):
        """A geometry with an irregular SphericalGrid produces a
        mapcoordsvolume dict with mapping="spherical", backend="flat" and
        normalized boundaries_x."""
        geometry = _irregular_spherical_geometry([0.0, 1.0, 3.0, 10.0])

        d = generate_gridvolume(
            geometry, eval_grid=lambda ctx: np.array([1.0, 2.0, 3.0])
        )

        assert d["type"] == "mapcoordsvolume"
        assert d["mapping"] == "spherical"
        assert d["backend"] == "flat"
        assert d["wrap_mode"] == "clamp"
        assert "data" in d
        assert d["rmin"] == geometry.atmosphere_volume_rmin
        np.testing.assert_allclose(np.array(d["boundaries_x"]), [0.0, 0.1, 0.3, 1.0])

    def test_loadable(self, mode_mono):
        """The rendered kernel dict is accepted by mi.load_dict and
        evaluates to the expected value in each layer."""
        geometry = _irregular_spherical_geometry([0.0, 1.0, 3.0, 10.0])

        d = generate_gridvolume(
            geometry, eval_grid=lambda ctx: np.array([1.0, 2.0, 3.0])
        )
        rendered = KernelDict({"volume": d}).render(KernelContext())
        volume = mi.load_dict(rendered["volume"])

        it = mi.Interaction3f()
        r_surface = geometry.planet_radius.m_as(ureg.m)
        # Altitudes in metres, one in each layer
        for altitude, expected in [(500.0, 1.0), (2000.0, 2.0), (6500.0, 3.0)]:
            it.p = [0.0, 0.0, r_surface + altitude]
            assert dr.allclose(volume.eval_1(it), expected), altitude
