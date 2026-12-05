"""
Particle distributions.

Particle distributions define how the particle number fraction varies with
altitude. The particle medium is split into a number of divisions
(sub-layers) wherein the particle number fraction is evaluated.

Notes
-----
Particle distributions are not normalized. The parent caller is responsible
for normalizing returned values.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Callable

import attrs
import numpy as np
import pint
import pinttrs
import scipy.interpolate

from ..._factory import Factory
from ...attrs import define, documented
from ...units import unit_context_config as ucc
from ...units import unit_registry as ureg
from ...util.deprecation import DeprecatedWarning

particle_distribution_factory = Factory()
particle_distribution_factory.register_lazy_batch(
    [
        ("UniformParticleDistribution", "uniform", {}),
        ("ExponentialParticleDistribution", "exponential", {}),
        ("GaussianParticleDistribution", "gaussian", {}),
        ("ArrayParticleDistribution", "array", {}),
        ("InterpolatorParticleDistribution", "interpolator", {}),
    ],
    cls_prefix="eradiate.scenes.atmosphere._particle_dist",
)


@define
class ParticleDistribution(ABC):
    """
    Abstract base class for particle distributions used to define particle
    components.

    In practice, particle distributions are callables with the signature
    ``f(x: np.typing.ArrayLike) -> np.ndarray`` and are evaluated over the
    interval [0, 1]. Particle components call :meth:`eval_fractions`, which
    maps the layers of the kernel grid to that interval by default;
    distributions defined in physical altitudes override it.
    """

    @abstractmethod
    def __call__(self, x: np.typing.ArrayLike) -> np.ndarray:
        pass

    def eval_fractions(
        self, levels: pint.Quantity, bottom: pint.Quantity, top: pint.Quantity
    ) -> np.ndarray:
        """
        Compute the particle number fraction in each layer of a regular
        altitude grid.

        The distribution is evaluated at layer centres, mapped to the [0, 1]
        interval spanned by ``bottom`` and ``top``. Values are normalized so
        that they sum to 1 along the layer dimension; columns where the
        distribution is zero everywhere get zero fractions.

        Parameters
        ----------
        levels : quantity
            Altitude levels of the grid, as a (n_levels,)-shaped array.

        bottom : quantity
            Bottom altitude of the particle component, as a scalar or a
            (n_x, n_y)-shaped array.

        top : quantity
            Top altitude of the particle component, as a scalar or a
            (n_x, n_y)-shaped array.

        Returns
        -------
        ndarray
            Particle number fractions as a (n_x, n_y, n_layers)-shaped array.
        """
        layers = 0.5 * (levels[1:] + levels[:-1])
        bottom = np.atleast_2d(bottom)[..., np.newaxis]
        extent = np.atleast_2d(top)[..., np.newaxis] - bottom
        fractions = self(((layers - bottom) / extent).m_as(ureg.dimensionless))
        return _normalize(fractions, fractions)


def _normalize(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Divide ``values`` by the sum of ``weights`` along the last axis, leaving
    zeros where that sum is zero.
    """
    out = np.zeros(values.shape)
    norm = weights.sum(axis=-1, keepdims=True)
    np.divide(values, norm, out=out, where=norm > 0.0)
    return out


@define
class UniformParticleDistribution(ParticleDistribution):
    r"""
    Uniform particle distribution [``uniform``].

    Returns values given by the uniform PDF

    .. math::
       f : x \mapsto \left\{
           \begin{array}{ll}
               \frac{1}{b - a} & \mathrm{if} \ x \in [a, b] \\
               0 & \mathrm{otherwise}
           \end{array}
       \right.

    where :math:`a = \mathtt{bounds[0]}` and :math:`b = \mathtt{bounds[1]}`.
    """

    bounds: np.ndarray = documented(
        attrs.field(
            default=[0.0, 1.0], converter=lambda x: np.atleast_1d(np.squeeze(x))
        ),
        type="array",
        init_type="array-like, optional",
        default="[0, 1]",
        doc="Bounds of the distribution's interval.",
    )

    @bounds.validator
    def _bounds_validator(self, attribute, value):
        if len(value) != 2:
            raise ValueError(
                f"while validating '{attribute.name}': passed array must have "
                "a length of 2"
            )

        if np.any(value[1] <= value[0]):
            raise ValueError(
                f"while validating '{attribute.name}': bounds must be sorted in "
                "ascending order"
            )

    def __call__(self, x: np.typing.ArrayLike) -> np.ndarray:
        return np.where(
            np.logical_or(x < self.bounds[0], x > self.bounds[1]),
            np.zeros_like(x),
            np.full_like(x, 1.0 / (self.bounds[1] - self.bounds[0])),
        )


@define(init=False)
class ExponentialParticleDistribution(ParticleDistribution):
    r"""
    Exponential particle distribution [``exponential``].

    The particle number density decreases with altitude :math:`z` as

    .. math::
       n(z) \propto \exp \left( - \frac{z - z_\mathrm{b}}{H} \right),

    where :math:`H = \mathtt{scale\_height}` and :math:`z_\mathrm{b}` is the
    bottom altitude of the particle component. The distribution is truncated
    above the top altitude of the component, but extrapolated below its bottom
    altitude. Fractions are normalized over the layers within the bottom and
    top altitudes, so that the reference optical thickness of the component
    applies to that interval; layers below the bottom altitude add to it.

    Parameters
    ----------
    scale_height : quantity or float, optional
        Scale height :math:`H`. Unit-enabled field (default: ucc[length]).

    rate : float, optional
        Deprecated. Decay rate :math:`\lambda`, relative to the normalized
        altitude :math:`x = (z - z_\mathrm{b}) / (z_\mathrm{t} -
        z_\mathrm{b})`. Equivalent to
        :math:`H = (z_\mathrm{t} - z_\mathrm{b}) / \lambda`.

    scale : float, optional
        Deprecated. Scale :math:`\beta = 1 / \lambda`.

    Fields
    ------
    scale_height : quantity or None
        Scale height :math:`H`; ``None`` if the distribution is set with the
        deprecated `rate` parameter.

    rate : float or None
        Decay rate :math:`\lambda` relative to the normalized altitude;
        ``None`` if the distribution is set with `scale_height`.

    Notes
    -----
    * At most one of `scale_height`, `rate` and `scale` may be set. If none is
      set, the deprecated default ``rate=5.0`` is used.
    * Set the component's top altitude to at least :math:`z_\mathrm{b} + 5H`:
      the truncated part of the column then holds less than 0.7 % of the
      particles.
    * Extrapolation below the bottom altitude only applies where the kernel
      grid extends below it.
    * With the deprecated `rate` parameter, the distribution is zero outside
      of the bottom and top altitudes and the call operator returns the
      normalized exponential PDF

      .. math::
         f : x \mapsto \dfrac{\lambda e^{-\lambda x}}{1 - e^{-\lambda}}.

    Examples
    --------
    >>> ParticleOTComponent(
    ...     bottom=0.0 * ureg.km,
    ...     top=10.0 * ureg.km,
    ...     distribution={"type": "exponential", "scale_height": 2.0 * ureg.km},
    ... )  # doctest: +SKIP
    """

    scale_height: pint.Quantity | None = pinttrs.field(
        default=None,
        units=ucc.deferred("length"),
        validator=attrs.validators.optional(pinttrs.validators.has_compatible_units),
    )

    rate: float | None = attrs.field(
        default=None, converter=attrs.converters.optional(float)
    )

    @scale_height.validator
    @rate.validator
    def _strictly_positive_validator(self, attribute, value):
        if value is not None and value <= 0:
            raise ValueError(
                f"while validating '{attribute.name}': must be strictly positive"
            )

    def __init__(
        self,
        rate: float | None = None,
        scale: float | None = None,
        *,
        scale_height: pint.Quantity | float | None = None,
    ):
        n_set = sum(x is not None for x in (scale_height, rate, scale))
        if n_set > 1:
            raise ValueError(
                "while initializing ExponentialParticleDistribution: "
                "set at most one of 'scale_height', 'rate' and 'scale'"
            )

        if scale_height is not None:
            self.__attrs_init__(scale_height=scale_height)
            return

        warnings.warn(
            DeprecatedWarning(
                component="'ExponentialParticleDistribution' without 'scale_height'",
                deprecated_in="1.3.1",
                removed_in="1.5.0",
                details="Set 'scale_height' instead of 'rate' or 'scale': "
                "scale_height = (top - bottom) / rate.",
            ),
            stacklevel=2,
        )
        if scale is not None:
            if scale <= 0:
                raise ValueError(
                    "while initializing ExponentialParticleDistribution: "
                    "'scale' must be strictly positive"
                )
            rate = 1.0 / scale
        self.__attrs_init__(rate=5.0 if rate is None else rate)

    def __call__(self, x: np.typing.ArrayLike) -> np.ndarray:
        if self.rate is None:
            raise TypeError(
                "ExponentialParticleDistribution with 'scale_height' is defined "
                "in physical altitudes; use eval_fractions()"
            )
        return np.where(
            np.logical_or(x < 0.0, x > 1.0),
            np.zeros_like(x),
            np.exp(-x * self.rate) * self.rate / (1.0 - np.exp(-self.rate)),
        )

    def eval_fractions(
        self, levels: pint.Quantity, bottom: pint.Quantity, top: pint.Quantity
    ) -> np.ndarray:
        # Docstring inherited
        if self.scale_height is None:
            return super().eval_fractions(levels, bottom, top)

        h = self.scale_height.m_as(ureg.km)
        z = (0.5 * (levels[1:] + levels[:-1])).m_as(ureg.km)
        z_bottom = np.atleast_2d(bottom.m_as(ureg.km))[..., np.newaxis]
        z_top = np.atleast_2d(top.m_as(ureg.km))[..., np.newaxis]

        # Truncate above top only: layers below bottom extrapolate the profile
        values = np.where(z <= z_top, np.exp(-(z - z_bottom) / h), 0.0)
        weights = np.where(z >= z_bottom, values, 0.0)
        return _normalize(values, weights)


@define
class GaussianParticleDistribution(ParticleDistribution):
    r"""
    Gaussian particle distribution [``gaussian``].

    Returns values given by the Gaussian PDF

    .. math::
       f : x \mapsto \frac{1}{2 \pi \cdot \sigma}
           \exp \left[
             -\frac{1}{2}
             \left( \frac{x - \mu}{\sigma} \right)^2
           \right]

    where :math:`\mu = \mathtt{mean}` and :math:`\sigma = \mathtt{std}`.
    """

    mean: float = documented(
        attrs.field(default=0.5, converter=float),
        type="float",
        init_type="float, optional",
        default="0.5",
        doc="Mean of the Gaussian PDF. The default value places the mean in "
        "the middle of the particle component (at :math:`x = 0.5`).",
    )

    std: float = documented(
        attrs.field(default=0.5 / 3, converter=float),
        type="float",
        init_type="float, optional",
        default="1/6",
        doc="Standard deviation of the Gaussian PDF. The default value is "
        "such that the integral of the Gaussian PDF over the "
        r":math:`[\mu - 0.5, \mu + 0.5]` interval is about 99.7% (3σ).",
    )

    def __call__(self, x: np.typing.ArrayLike) -> np.ndarray:
        return np.where(
            np.logical_or(x < 0.0, x > 1.0),
            np.zeros_like(x),
            np.exp(-0.5 * np.square((x - self.mean) / self.std))
            / (self.std * np.sqrt(2.0 * np.pi)),
        )


@define
class ArrayParticleDistribution(ParticleDistribution):
    """
    Particle distribution specified by an array of values [``array``].
    """

    values: np.typing.ArrayLike = documented(
        attrs.field(converter=np.array, kw_only=True),
        type="ndarray",
        init_type="array-like",
        doc="An array of particle fraction values.",
    )

    @values.validator
    def _values_validator(self, attribute, value):
        if value.ndim not in {1, 3}:
            raise ValueError(
                f"while validating {attribute.name}: only 1D or 3D arrays are allowed"
            )

        if value.shape[-1] < 2:
            raise ValueError(
                f"while validating {attribute.name}: array must have at least 2 "
                "elements along the interpolation z-axis"
            )

    coords: np.ndarray = documented(
        attrs.field(
            default=attrs.Factory(
                lambda self: np.broadcast_to(
                    np.convolve(
                        np.linspace(0, 1, self.values.shape[-1] + 1),
                        [0.5, 0.5],
                        "valid",
                    ),
                    self.values.shape,
                ),
                takes_self=True,
            ),
            converter=np.array,
        ),
        type="ndarray",
        init_type="array-like, optional",
        doc="Coordinates to which passed values are mapped. This array must "
        "have the same shape as ``values``. The default value positions values "
        "at the centers of a regular grid with nodes defined "
        "by :code:`np.linspace(0, 1, len(values))`.",
    )

    @coords.validator
    def _coords_validator(self, attribute, value):
        if value.shape != self.values.shape:
            raise ValueError(
                f"while validating '{attribute.name}': coordinate and value "
                "array shapes must be the same"
            )

    method: str = documented(
        attrs.field(default="linear", converter=str),
        type="str",
        init_type='{ "linear", "nearest", "nearest-up", "zero", "slinear", '
        '"quadratic", "cubic", "previous", "next" }',
        default='"linear"',
        doc="Interpolation method. See :class:`scipy.interpolate.interp1d` "
        "(*kind*) for more information. With a 3D ``values`` array, only "
        '``"linear"`` and ``"nearest"`` are supported.',
    )

    @method.validator
    def _method_validator(self, attribute, value):
        allowed = {
            "linear",
            "nearest",
            "nearest-up",
            "zero",
            "slinear",
            "quadratic",
            "cubic",
            "previous",
            "next",
        }
        if value not in allowed:
            raise ValueError(
                f"while validating '{attribute.name}': got '{value}', "
                f"expected one of {sorted(allowed)}"
            )

        if self.values.ndim == 3 and value not in ("linear", "nearest"):
            raise ValueError(
                f"while validating '{attribute.name}': with a 3D 'values' "
                f"array, only 'linear' and 'nearest' are supported (got "
                f"'{value}')"
            )

    extrapolate: str = documented(
        attrs.field(
            default="zero",
            converter=str,
            validator=attrs.validators.in_({"zero", "nearest", "method", "nan"}),
        ),
        type="str",
        init_type='{ "zero", "nearest", "method", "nan" }',
        default='"zero"',
        doc="Extrapolation method used when evaluation is requested outside of "
        r":math:`[\mathtt{coords[0]}, \mathtt{coords[-1]}]`. "
        "See :class:`scipy.interpolate.interp1d` (*fill_value*) for more "
        "information. Settings map as follows:\n"
        "\n"
        ".. list-table::\n\n"
        "   * - ``ArrayParticleDistribution`` (`extrapolate`)\n"
        "     - ``interp1d`` (`fill_value`)\n"
        '   * - ``"zero"``\n'
        "     - ``0.0``\n"
        '   * - ``"nearest"``\n'
        "     - ``(values[0], values[-1])``\n"
        '   * - ``"method"``\n'
        "     - ``extrapolate``\n"
        '   * - ``"nan"``\n'
        "     - ``np.nan``\n",
    )

    def _interp1d(
        self, coords: np.ndarray, values: np.ndarray, x: np.typing.ArrayLike
    ) -> np.ndarray:
        if self.extrapolate == "zero":
            fill_value = 0.0
        elif self.extrapolate == "nearest":
            fill_value = (values[0], values[-1])
        elif self.extrapolate == "method":
            fill_value = "extrapolate"
        else:
            fill_value = np.nan

        # TODO: This is unsafe, values of x outside of [0, 1] should return 0
        f = scipy.interpolate.interp1d(
            coords,
            values,
            kind=self.method,
            bounds_error=False,
            fill_value=fill_value,
        )
        return f(x)

    def _interp3d(
        self, coords: np.ndarray, values: np.ndarray, x: np.ndarray
    ) -> np.ndarray:
        """
        Evaluate one 'linear' or 'nearest' interpolant per (i_x, i_y) cell.
        """
        n = coords.shape[-1]
        cell_shape = coords.shape[:-1]
        size = int(np.prod(cell_shape, dtype=np.int64)) if cell_shape else 1

        span = max(coords.max(), x.max()) - min(coords.min(), x.min())
        cell = np.arange(size, dtype=np.int64).reshape((*cell_shape, 1))
        offsets = (span + 1.0) * cell

        coords_flat = (coords + offsets).reshape(-1)
        x_flat = (x + offsets).reshape(-1)
        idx = np.searchsorted(coords_flat, x_flat, side="right")
        idx = idx.reshape(x.shape) - cell * n

        if self.method == "nearest":
            j0 = np.clip(idx - 1, 0, n - 1)
            j1 = np.clip(idx, 0, n - 1)
            c0 = np.take_along_axis(coords, j0, axis=-1)
            c1 = np.take_along_axis(coords, j1, axis=-1)
            v0 = np.take_along_axis(values, j0, axis=-1)
            v1 = np.take_along_axis(values, j1, axis=-1)
            # Bin edges at coord midpoints, matching interp1d.
            result = np.where(x <= (c0 + c1) / 2.0, v0, v1)
        else:  # "linear"
            j0 = np.clip(idx - 1, 0, n - 2)
            j1 = j0 + 1
            c0 = np.take_along_axis(coords, j0, axis=-1)
            c1 = np.take_along_axis(coords, j1, axis=-1)
            v0 = np.take_along_axis(values, j0, axis=-1)
            v1 = np.take_along_axis(values, j1, axis=-1)
            t = np.where(c1 > c0, (x - c0) / (c1 - c0), 0.0)
            result = v0 + t * (v1 - v0)

        below = x < coords[..., :1]
        above = x > coords[..., -1:]

        if self.extrapolate == "zero":
            return np.where(below | above, 0.0, result)
        elif self.extrapolate == "nearest":
            result = np.where(below, values[..., :1], result)
            return np.where(above, values[..., -1:], result)
        elif self.extrapolate == "method":
            # 'linear' and 'nearest' extrapolate naturally, no special case.
            return result
        else:  # "nan"
            return np.where(below | above, np.nan, result)

    def __call__(self, x: np.typing.ArrayLike) -> np.ndarray:
        x = np.asarray(x, dtype=float)

        if self.values.ndim == 1:
            return self._interp1d(self.coords, self.values, x)

        # 3D case: one independent interpolant per (i_x, i_y) horizontal cell.
        n_x, n_y = self.values.shape[:2]
        if x.ndim == 1:
            x = np.broadcast_to(x, (n_x, n_y, *x.shape))
        elif x.shape[:2] != (n_x, n_y):
            raise ValueError(
                "ArrayParticleDistribution: with a 3D 'values' array, the "
                "query array must either be 1D, or have a leading (x, y) "
                f"shape matching it (expected {(n_x, n_y)}, got "
                f"{x.shape[:2]})."
            )

        # 3D only allows 'linear'/'nearest' (see '_method_validator').
        return self._interp3d(self.coords, self.values, x)


@define
class InterpolatorParticleDistribution(ParticleDistribution):
    """
    A flexible particle distribution which redirects its calls to an
    encapsulated callable [``interpolator``].
    """

    interpolator: Callable[[np.typing.ArrayLike], np.ndarray] = documented(
        attrs.field(validator=attrs.validators.is_callable, kw_only=True),
        type="callable",
        doc="A callable with signature "
        ":code:`f(x: np.typing.ArrayLike) -> np.ndarray`. Typically, "
        "a :class:`scipy.interpolate.interp1d`.",
    )

    def __call__(self, x: np.typing.ArrayLike) -> np.ndarray:
        # TODO: This is unsafe, values of x outside of [0, 1] should return 0
        return self.interpolator(x)
