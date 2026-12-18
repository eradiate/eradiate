from __future__ import annotations

import attrs
import mitsuba as mi
import numpy as np
import pint
import pinttrs

import eradiate

from ._core import Measure
from ..illumination import Illumination
from ... import validators
from ...attrs import define, documented, get_doc
from ...exceptions import UnsupportedModeError
from ...spectral.response import DeltaSRF
from ...units import symbol
from ...units import unit_context_config as ucc
from ...units import unit_context_kernel as uck
from ...units import unit_registry as ureg

_AREA_UNITS = pinttrs.UnitGenerator(lambda: ucc.get("length") ** 2)


def _normalize_stokes(value) -> np.ndarray:
    value = np.array(value, dtype=float)
    return value / value[0] if value.shape == (4,) and value[0] > 0.0 else value


def _colinear(a, b) -> np.ndarray:
    return np.all(np.isclose(np.cross(a, b), 0.0), axis=-1)


def _validate_vectors(instance, attribute, value):
    if value.ndim not in (1, 2) or value.shape[-1] != 3 or len(value) == 0:
        raise ValueError(
            f"While initializing {attribute.name}: expected an array of shape (3,) "
            f"or (N, 3), got {value.shape}"
        )


@define(eq=False, slots=False)
class LidarReceiver(Illumination):
    """
    Receiver of a :class:`.LidarMeasure`. Light paths are traced from the laser to
    the receiver, which therefore takes the place of the light source.
    """

    measure: LidarMeasure = documented(
        attrs.field(kw_only=True),
        doc="Measure this receiver belongs to.",
        type=".LidarMeasure",
    )

    @property
    def template(self) -> dict:
        return {
            "type": "lidarreceiver",
            "to_worlds": self.measure.to_worlds,
            "fov": 0.5 * self.measure.fov.m_as(ureg.deg),
            "area": self.measure.aperture_area.m_as(uck.get("length") ** 2),
        }


@define(eq=False, slots=False)
class LidarMeasure(Measure):
    """
    LiDAR measure scene element [``lidar``].

    This measure simulates a monostatic LiDAR: a pulsed laser with a Gaussian
    beam and a coaxial receiver with a uniform circular field of view. It
    records the fraction of the pulse energy collected by the receiver as a
    function of range.

    Notes
    -----
    * Several pulses are simulated at once, in parallel, if ``origin``,
      ``target`` or ``up`` are arrays of shape (N, 3). Results then have a
      ``pulse`` dimension. Memory usage is proportional to the number of pulses,
      batches and range gates.
    * This measure requires a :class:`.LidarIntegrator`, which experiments
      select by default. It must be the only measure of the experiment.
    * The laser is the only light source: the ``illumination`` parameter of the
      experiment is ignored.
    * The signal is that of an ideal instrument: the pulse is infinitely short,
      the receiver is point-like (*i.e.* range is much larger than the
      aperture), and there is neither noise nor solar background.
    * Light propagates at the speed of light in vacuum.
    * Only double-precision modes are supported, as single precision cannot
      resolve usual fields of view.
    * In polarized modes, Stokes vectors are relative to the ``up`` axis. Note
      that many reflection models, including those used for leaves, are ideal
      depolarizers.
    """

    # --------------------------------------------------------------------------
    #                           Fields and properties
    # --------------------------------------------------------------------------

    origin: pint.Quantity = documented(
        pinttrs.field(
            default=ureg.Quantity([0.0, 0.0, 1000.0], ureg.m),
            validator=[_validate_vectors, pinttrs.validators.has_compatible_units],
            units=ucc.deferred("length"),
        ),
        doc="A 3-element vector specifying the position of the instrument, or an "
        "array of shape (N, 3) with one position per pulse.\n"
        "\n"
        "Unit-enabled field (default: ucc['length']).",
        type="quantity",
        init_type="array-like",
        default="[0, 0, 1000] m",
    )

    target: pint.Quantity = documented(
        pinttrs.field(
            default=ureg.Quantity([0.0, 0.0, 0.0], ureg.m),
            validator=[_validate_vectors, pinttrs.validators.has_compatible_units],
            units=ucc.deferred("length"),
        ),
        doc="A 3-element vector specifying the location targeted by the laser, or "
        "an array of shape (N, 3) with one location per pulse.\n"
        "\n"
        "Unit-enabled field (default: ucc['length']).",
        type="quantity",
        init_type="array-like",
        default="[0, 0, 0] m",
    )

    @target.validator
    @origin.validator
    def _target_origin_validator(self, attribute, value):
        equal = self.target.m_as(ureg.m) == self.origin.m_as(ureg.m)
        if np.any(np.all(equal, axis=-1)):
            raise ValueError(
                f"While initializing {attribute.name}: "
                f"Origin and target must not be equal, "
                f"got target = {self.target}, origin = {self.origin}"
            )

    up: np.ndarray = documented(
        attrs.field(converter=np.array, validator=_validate_vectors),
        doc="A 3-element vector specifying the up direction of the instrument, "
        "or an array of shape (N, 3) with one direction per pulse. It is the "
        "polarization reference and must not be colinear with the "
        "pointing direction. By default, the +Y axis is used, unless it is "
        "colinear with the pointing direction, in which case the +Z axis is "
        "used.",
        type="array",
        init_type="array-like, optional",
        default="[0, 1, 0] or [0, 0, 1]",
    )

    @up.default
    def _up_default(self):
        direction = (self.target - self.origin).m
        return np.where(
            _colinear(direction, [0.0, 1.0, 0.0])[..., np.newaxis],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        )

    @up.validator
    def _up_validator(self, attribute, value):
        direction = (self.target - self.origin).m
        if np.any(_colinear(direction, value)):
            raise ValueError(
                f"While initializing '{attribute.name}': "
                f"up direction must not be colinear with viewing direction, "
                f"got up = {self.up}, direction = {direction}"
            )

    divergence: pint.Quantity = documented(
        pinttrs.field(
            default=0.0 * ureg.mrad,
            validator=[
                validators.is_positive,
                pinttrs.validators.has_compatible_units,
            ],
            units=ucc.deferred("angle"),
        ),
        doc="Laser beam divergence, as the half-angle at which the radiant "
        "intensity drops to 1/e² of its value on the beam axis. Set to 0 for a "
        "collimated beam.\n"
        "\n"
        "Unit-enabled field (default: ucc['angle']).",
        type="quantity",
        init_type="quantity or float",
        default="0 mrad",
    )

    fov: pint.Quantity = documented(
        pinttrs.field(
            default=1.0 * ureg.mrad,
            validator=pinttrs.validators.has_compatible_units,
            units=ucc.deferred("angle"),
        ),
        doc="Full angle of the receiver's field of view.\n"
        "\n"
        "Unit-enabled field (default: ucc['angle']).",
        type="quantity",
        init_type="quantity or float",
        default="1 mrad",
    )

    @fov.validator
    def _fov_validator(self, attribute, value):
        if not 0.0 < value.m_as(ureg.deg) < 180.0:
            raise ValueError(
                f"While initializing {attribute.name}: the field of view must be "
                f"in ]0°, 180°[, got {value}"
            )

    aperture_area: pint.Quantity = documented(
        pinttrs.field(
            default=1.0 * ureg.m**2,
            validator=[
                validators.is_positive,
                pinttrs.validators.has_compatible_units,
            ],
            units=_AREA_UNITS,
        ),
        doc="Effective area of the receiver's aperture. The signal is "
        "proportional to it.\n"
        "\n"
        "Unit-enabled field (default: ucc['length']²).",
        type="quantity",
        init_type="quantity or float",
        default="1 m²",
    )

    range_min: pint.Quantity = documented(
        pinttrs.field(
            default=0.0 * ureg.m,
            validator=[
                validators.is_positive,
                pinttrs.validators.has_compatible_units,
            ],
            units=ucc.deferred("length"),
        ),
        doc="Lower bound of the first range gate.\n"
        "\n"
        "Unit-enabled field (default: ucc['length']).",
        type="quantity",
        init_type="quantity or float",
        default="0 m",
    )

    range_max: pint.Quantity = documented(
        pinttrs.field(
            default=1100.0 * ureg.m,
            validator=pinttrs.validators.has_compatible_units,
            units=ucc.deferred("length"),
        ),
        doc="Upper bound of the last range gate.\n"
        "\n"
        "Unit-enabled field (default: ucc['length']).",
        type="quantity",
        init_type="quantity or float",
        default="1100 m",
    )

    @range_max.validator
    def _range_max_validator(self, attribute, value):
        if value <= self.range_min:
            raise ValueError(
                f"While initializing {attribute.name}: range_max must be greater "
                f"than range_min, got {value} <= {self.range_min}"
            )

    range_bins: int = documented(
        attrs.field(default=1100, converter=int, validator=attrs.validators.ge(1)),
        doc="Number of range gates evenly covering [``range_min``, ``range_max``].",
        type="int",
        default="1100",
    )

    polarization: np.ndarray = documented(
        attrs.field(
            default=(1.0, 1.0, 0.0, 0.0),
            converter=_normalize_stokes,
        ),
        doc="Stokes vector of the emitted light relative to the ``up`` axis. It "
        "is normalized automatically. By default, the laser is linearly "
        "polarized along ``up``. Only relevant in polarized modes.",
        type="array",
        init_type="array-like",
        default="[1, 1, 0, 0]",
    )

    @polarization.validator
    def _polarization_validator(self, attribute, value):
        if (
            value.shape != (4,)
            or not value[0] > 0.0
            or np.linalg.norm(value[1:]) > 1.0 + 1e-6
        ):
            raise ValueError(
                f"While initializing {attribute.name}: expected a physical Stokes "
                f"vector, got {value}"
            )

    sampler: str = documented(
        attrs.field(
            default="multijitter", validator=attrs.fields(Measure).sampler.validator
        ),
        doc="Mitsuba sampler used to generate pseudo-random number sequences. "
        "The default spreads samples evenly across the beam.",
        type="str",
        init_type=get_doc(Measure, "sampler", "init_type"),
        default='"multijitter"',
    )

    batches: int = documented(
        attrs.field(default=64, converter=int, validator=attrs.validators.ge(2)),
        doc="Number of independent batches into which samples are divided. "
        "Batches are processed in parallel, and the variance of the results is "
        "estimated from their spread. The sample count, which applies to each "
        "pulse, is rounded up to a multiple of this value. Large scans need "
        "fewer batches per pulse, as pulses are processed in parallel too.",
        type="int",
        default="64",
    )

    def __attrs_post_init__(self):
        if eradiate.mode().is_single_precision:
            raise UnsupportedModeError(
                msg="LidarMeasure requires a double-precision mode"
            )
        if not isinstance(self.srf, DeltaSRF):
            raise ValueError("LidarMeasure only supports delta SRFs")
        self._pulses()  # Raises if numbers of pulses are inconsistent

    @property
    def stokes_count(self) -> int:
        """
        int: Number of recorded Stokes components (4 in polarized modes).
        """
        return 4 if eradiate.mode().is_polarized else 1

    @property
    def is_scan(self) -> bool:
        """
        bool: Whether pulses are defined by arrays.
        """
        return max(self.origin.ndim, self.target.ndim, self.up.ndim) == 2

    @property
    def pulse_count(self) -> int:
        """
        int: Number of pulses.
        """
        return len(self._pulses()[0])

    def _pulses(self) -> list[np.ndarray]:
        # Origin, target and up direction, with shape (N, 3) and in kernel units
        units = uck.get("length")
        return np.broadcast_arrays(
            np.atleast_2d(self.origin.m_as(units)), self.target.m_as(units), self.up
        )

    @property
    def to_worlds(self) -> mi.TensorXf:
        """
        mi.TensorXf: Instrument-to-world matrices, with shape (N, 4, 4).
        """
        return mi.TensorXf(
            np.array(
                [
                    np.array(
                        mi.ScalarTransform4f()
                        .look_at(origin=list(o), target=list(t), up=list(u))
                        .matrix
                    )
                    for o, t, u in zip(*self._pulses())
                ]
            )
        )

    @property
    def film_resolution(self) -> tuple[int, int]:
        # One group of rows per pulse and batch, for single then multiple scattering
        return (
            self.range_bins,
            self.pulse_count * self.batches * 2 * self.stokes_count,
        )

    @property
    def range_edges(self) -> pint.Quantity:
        """
        quantity: Range gate bounds, as an array of size ``range_bins + 1``.
        """
        units = ucc.get("length")
        return (
            np.linspace(
                self.range_min.m_as(units),
                self.range_max.m_as(units),
                self.range_bins + 1,
            )
            * units
        )

    @property
    def receiver(self) -> LidarReceiver:
        """
        .LidarReceiver: Scene element representing the receiver.
        """
        return LidarReceiver(measure=self)

    # --------------------------------------------------------------------------
    #                       Kernel dictionary generation
    # --------------------------------------------------------------------------

    @property
    def kernel_type(self) -> str:
        return "laserbeam"

    @property
    def template(self) -> dict:
        result = super().template
        length_units = uck.get("length")

        result["to_worlds"] = self.to_worlds
        result["divergence"] = self.divergence.m_as(ureg.deg)
        result["polarization"] = mi.ScalarVector3f(self.polarization[1:])
        result["shutter_open"] = self.range_min.m_as(length_units)
        result["shutter_close"] = self.range_max.m_as(length_units)

        return result

    # --------------------------------------------------------------------------
    #                        Post-processing information
    # --------------------------------------------------------------------------

    @property
    def var(self) -> tuple[str, dict]:
        return "signal", {
            "standard_name": "lidar_signal",
            "long_name": "fraction of pulse energy received per range gate",
            "units": symbol(ureg.dimensionless),
        }
