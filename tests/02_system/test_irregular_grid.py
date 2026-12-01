import numpy as np
import xarray as xr

import eradiate
from eradiate import unit_registry as ureg
from eradiate.grid import CartesianGrid
from eradiate.scenes.atmosphere import ParticleExtinctionComponent
from eradiate.scenes.geometry import PlaneParallelGeometry


def _data_array(values, z, w, units):
    da = xr.DataArray(
        np.broadcast_to(values, (w.size, 1, 1, z.size)).copy(),
        dims=("w", "x", "y", "z"),
        coords={"w": w, "z": z},
        attrs={"units": units},
    )
    da["w"].attrs["units"] = "nm"
    da["z"].attrs["units"] = "km"
    return da


def test_irregular_grid_matches_regular(mode_mono_double, ert_seed_state):
    """
    Irregular and regular grids describing the same atmosphere
    ==========================================================

    This test case checks that an atmosphere discretized on an irregular grid
    produces the same radiance as the same atmosphere discretized on a regular
    grid.

    Rationale
    ---------

    The extinction coefficient is constant within [0, 1], [1, 3] and
    [3, 10] km. It is given at the centres of 1 km layers, so that it is
    evaluated without interpolation error on both grids:

    1. A regular grid with 1 km layers, rendered as a piecewise medium.
    2. An irregular grid with levels [0, 1, 3, 10] km, rendered as a
       heterogeneous medium with the ``mapcoordsvolume`` plugin.

    Expected behaviour
    ------------------

    The two experiments produce the same radiance, within Monte Carlo noise.
    """
    spp = 100000

    z = np.arange(0.5, 10.0, 1.0)
    w = np.array([500.0, 600.0])
    sigma_t = np.where(z < 1.0, 0.5, np.where(z < 3.0, 0.05, 0.005))

    measure = {
        "type": "mdistant",
        "id": "measure",
        "construct": "hplane",
        "zeniths": np.arange(-75, 76, 15),
        "azimuth": 0.0,
        "srf": {"type": "delta", "wavelengths": 550.0 * ureg.nm},
    }

    results = []
    for levels in (np.linspace(0.0, 10.0, 11), [0.0, 1.0, 3.0, 10.0]):
        grid = CartesianGrid.from_levels(np.array(levels) * ureg.km)
        atmosphere = ParticleExtinctionComponent.from_arrays(
            sigma_t=_data_array(sigma_t, z, w, "km^-1"),
            albedo=_data_array(0.9, z, w, ""),
            phase_spec={"type": "isotropic"},
        )
        exp = eradiate.experiments.AtmosphereExperiment(
            geometry=PlaneParallelGeometry(grid=grid, toa_altitude=10.0 * ureg.km),
            atmosphere=atmosphere,
            measures=[measure],
        )
        ert_seed_state.reset()
        eradiate.run(exp, seed_state=ert_seed_state, spp=spp)
        results.append(exp.results["measure"]["radiance"].values)

    regular, irregular = results
    np.testing.assert_allclose(irregular, regular, rtol=1.5e-2)
