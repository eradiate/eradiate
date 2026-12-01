"""
Array radiative profile.
"""

from __future__ import annotations

import warnings

import attrs
import numpy as np
import pint

from ._core import ScaProfile
from ..attrs import define, documented
from ..grid import SpatialGrid
from ..units import unit_registry as ureg


@define(eq=False)
class ArrayRadProfile(ScaProfile):
    """
    Array radiative profile

    A :class:`.ScaProfile` with a Rayleigh depolarization factor. This makes it
    usable as the radiative profile of a :class:`.MolecularAtmosphere`.

    In CKD modes, the absorption coefficient is evaluated as in monochromatic
    mode, and a warning is emitted.
    """

    rayleigh_depolarization: np.ndarray = documented(
        attrs.field(
            converter=lambda x: np.asarray(x, dtype=np.float64),
            kw_only=True,
            factory=lambda: np.array(0.0),
        ),
        type="ndarray",
        doc="Depolarization factor of the rayleigh phase function. "
        "A ``ndarray`` will be interpreted as a description of the depolarization "
        "factor at different levels of the atmosphere. Must be shaped (N,) with "
        "N the number of layers.",
        init_type="array-like, optional",
        default="[0]",
    )

    def eval_sigma_a_ckd(
        self, w: pint.Quantity, g: float, grid: SpatialGrid
    ) -> pint.Quantity:
        warnings.warn(
            "You are using ArrayRadProfile in CKD mode, this is not standard "
            "behaviour and might provide erroneous results.",
            stacklevel=2,
        )
        return self.eval_sigma_a_mono(w=w, grid=grid)

    def eval_depolarization_factor_mono(
        self, w: pint.Quantity, grid: SpatialGrid
    ) -> pint.Quantity:
        if self.has_scattering:
            if isinstance(self.rayleigh_depolarization, np.ndarray):
                return np.atleast_1d(self.rayleigh_depolarization) * ureg.dimensionless
            else:
                raise NotImplementedError

        else:
            return np.atleast_1d(0.0) * ureg.dimensionless

    def eval_depolarization_factor_ckd(
        self,
        w: pint.Quantity,
        g: float,
        grid: SpatialGrid,
    ) -> pint.Quantity:
        return self.eval_depolarization_factor_mono(w=w, grid=grid)
