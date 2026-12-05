import numpy as np
import pytest

from eradiate import unit_registry as ureg
from eradiate.scenes.atmosphere import (
    ArrayParticleDistribution,
    ExponentialParticleDistribution,
    GaussianParticleDistribution,
    UniformParticleDistribution,
)
from eradiate.util.deprecation import DeprecatedWarning


def test_particle_dist_uniform_construct():
    # Constructing without argument is possible
    UniformParticleDistribution()

    # 'bounds' must be sorted
    with pytest.raises(ValueError):
        UniformParticleDistribution([1.0, 0.0])

    # 'bounds' must be a 2-array
    with pytest.raises(ValueError):
        UniformParticleDistribution([0.0, 0.5, 1.0])


def test_particle_dist_uniform():
    dist = UniformParticleDistribution(bounds=[0.0, 0.5])
    x = np.linspace(-0.5, 1.0, 7)
    expected = np.array([0, 0, 2, 2, 2, 0, 0])
    assert np.allclose(dist(x), expected)


@pytest.mark.parametrize("kwargs", [{}, {"rate": 5.0}, {"scale": 0.2}])
def test_particle_dist_exponential_legacy(kwargs):
    with pytest.warns(DeprecatedWarning):
        dist = ExponentialParticleDistribution(**kwargs)

    x = np.linspace(0, 1, 11)
    expected = 5.0 * np.exp(-5.0 * x) / (1.0 - np.exp(-5.0))
    np.testing.assert_allclose(dist(x), expected)


@pytest.mark.filterwarnings("ignore::eradiate.util.deprecation.DeprecatedWarning")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate": -1.0},
        {"scale": 0.0},
        {"rate": 1.0, "scale": 1.0},
        {"scale_height": 0.0},
        {"scale_height": -1.0},
        {"scale_height": 1.0, "rate": 5.0},
        {"scale_height": 1.0, "scale": 0.2},
    ],
)
def test_particle_dist_exponential_construct_invalid(kwargs):
    with pytest.raises(ValueError):
        ExponentialParticleDistribution(**kwargs)


@pytest.mark.parametrize("scale_height", [0.5, 2.0])
@pytest.mark.parametrize(
    "bottom, top",
    [(0.0, 10.0), (2.0, 8.0), ([[2.0, 3.0]], [[8.0, 10.0]])],
    ids=["ground", "elevated", "spatially_varying"],
)
def test_particle_dist_exponential_fractions(scale_height, bottom, top):
    dist = ExponentialParticleDistribution(scale_height=scale_height * ureg.km)
    levels = np.linspace(0.0, 12.0, 25) * ureg.km
    bottom = np.atleast_2d(bottom)[..., np.newaxis]
    top = np.atleast_2d(top)[..., np.newaxis]
    fractions = dist.eval_fractions(
        levels, np.squeeze(bottom, -1) * ureg.km, np.squeeze(top, -1) * ureg.km
    )

    z = 0.5 * (levels[1:] + levels[:-1]).m_as(ureg.km)
    inside = (z >= bottom) & (z <= top)
    below = z < bottom

    # Normalized over layers within [bottom, top]
    np.testing.assert_allclose(np.where(inside, fractions, 0.0).sum(axis=-1), 1.0)

    # Exponential profile, extrapolated below bottom and truncated above top
    profile = np.exp(-(z - bottom) / scale_height)
    ratio = fractions / profile
    ref = np.take_along_axis(ratio, np.argmax(inside, axis=-1)[..., np.newaxis], -1)
    np.testing.assert_allclose(
        np.where(inside | below, ratio, ref), np.broadcast_to(ref, ratio.shape)
    )
    np.testing.assert_array_equal(fractions[~(inside | below)], 0.0)


def test_particle_dist_gaussian():
    dist = GaussianParticleDistribution(mean=0.0, std=1.0)
    x = np.linspace(0, 1, 11)
    expected = np.exp(-0.5 * np.square(x)) / np.sqrt(2.0 * np.pi)
    assert np.allclose(dist(x), expected)


def test_particle_dist_array_construct():
    # 'values' field is required
    with pytest.raises(TypeError):
        ArrayParticleDistribution()

    # Omitting the 'coords' field sets a default, regularly spaced grid
    dist = ArrayParticleDistribution(values=[0.1, 0.2, 0.3, 0.2, 0.1])
    assert np.allclose([0.1, 0.3, 0.5, 0.7, 0.9], dist.coords)

    # Specifying the 'coords' field requires both 'values' and 'coords' to be
    # of the same length
    with pytest.raises(ValueError):
        ArrayParticleDistribution(
            values=[0.1, 0.2, 0.3, 0.2, 0.1], coords=np.linspace(0, 1, 6)
        )


@pytest.mark.parametrize(
    "method, expected",
    [
        ("nearest", [0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1]),
        ("nearest-up", [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1]),
        ("linear", [0.1, 0.1, 0.15, 0.2, 0.25, 0.3, 0.25, 0.2, 0.15, 0.1, 0.1]),
        ("zero", [0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1]),
        ("slinear", [0.1, 0.1, 0.15, 0.2, 0.25, 0.3, 0.25, 0.2, 0.15, 0.1, 0.1]),
        ("quadratic", [0.1, 0.1, 0.145, 0.2, 0.265, 0.3, 0.265, 0.2, 0.145, 0.1, 0.1]),
        (
            "cubic",
            [0.1, 0.1, 0.13125, 0.2, 0.26875, 0.3, 0.26875, 0.2, 0.13125, 0.1, 0.1],
        ),
        ("previous", [0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1]),
        ("next", [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1]),
    ],
    ids=[
        "nearest",
        "nearest-up",
        "linear",
        "zero",
        "slinear",
        "quadratic",
        "cubic",
        "previous",
        "next",
    ],
)
def test_particle_dist_array_call(method, expected):
    dist = ArrayParticleDistribution(
        values=[0.1, 0.2, 0.3, 0.2, 0.1],
        method=method,
        extrapolate="nearest",
    )
    x = np.linspace(0, 1, 11)
    result = dist(x)
    assert np.allclose(result, expected)


@pytest.mark.parametrize(
    "extrapolate, expected",
    [
        ("zero", [0, 0]),
        ("nearest", [0.1, 0.1]),
        ("method", [0.05, 0.05]),
        ("nan", None),
    ],
    ids=["zero", "nearest", "method", "nan"],
)
def test_particle_dist_array_extrapolate(extrapolate, expected):
    dist = ArrayParticleDistribution(
        values=[0.1, 0.2, 0.3, 0.2, 0.1],
        method="linear",
        extrapolate=extrapolate,
    )
    result = dist([0.0, 1.0])

    if extrapolate != "nan":
        assert np.allclose(result, expected)
    else:
        assert np.isnan(result).all()


@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_particle_dist_array_3d(method):
    # One profile per (i_x, i_y) horizontal cell
    values = np.array(
        [
            [[0.1, 0.2, 0.3, 0.2, 0.1], [0.3, 0.2, 0.1, 0.2, 0.3]],
            [[0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1.0]],
        ]
    )  # shape (2, 2, 5)

    # Omitting 'coords' sets a default matching the 3D shape, regularly
    # spaced along the last (z) axis
    dist = ArrayParticleDistribution(values=values, method=method)
    assert dist.coords.shape == values.shape
    for ix in range(2):
        for iy in range(2):
            assert np.allclose(dist.coords[ix, iy], [0.1, 0.3, 0.5, 0.7, 0.9])

    # Each cell is interpolated independently
    x = np.broadcast_to(np.linspace(0, 1, 11), (2, 2, 11))
    result = dist(x)
    assert result.shape == (2, 2, 11)

    # A cell's result matches evaluating its own profile as a standalone 1D
    # distribution
    for ix in range(2):
        for iy in range(2):
            expected = ArrayParticleDistribution(values=values[ix, iy], method=method)(
                x[ix, iy]
            )
            assert np.allclose(result[ix, iy], expected)

    # Distinct cells give distinct results for the same query points
    assert not np.allclose(result[0, 0], result[0, 1])
    assert not np.allclose(result[1, 0], result[1, 1])

    # A 1D query broadcasts to every column
    assert np.allclose(dist(np.linspace(0, 1, 11)), result)

    # A mismatched leading (x, y) shape raises
    with pytest.raises(ValueError):
        dist(np.zeros((3, 3, 11)))


def test_particle_dist_array_3d_method_restricted():
    values = np.array(
        [
            [[0.1, 0.2, 0.3, 0.2, 0.1], [0.3, 0.2, 0.1, 0.2, 0.3]],
            [[0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1.0]],
        ]
    )

    # 'linear' and 'nearest' are supported with 3D 'values' ...
    ArrayParticleDistribution(values=values, method="linear")
    ArrayParticleDistribution(values=values, method="nearest")

    # ... every other method is rejected at construction time
    for method in [
        "nearest-up",
        "zero",
        "slinear",
        "quadratic",
        "cubic",
        "previous",
        "next",
    ]:
        with pytest.raises(ValueError):
            ArrayParticleDistribution(values=values, method=method)
