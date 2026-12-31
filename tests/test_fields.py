import numpy as np
import pytest

import metricwave as mw

F = 10e9
LAMBDA = 299792458.0 / F
RNG = np.random.default_rng(4)


def wavy(X):
    k = 2 * np.pi / (3 * LAMBDA)
    a, b, c = X[..., 0], X[..., 1], X[..., 2]
    return X + 0.12 * LAMBDA * np.stack(
        [np.sin(k * b) * np.cos(k * c), np.sin(k * c + 0.3), np.cos(k * a) * np.sin(k * b)], -1
    )


MAP = mw.CallableMap(wavy, step=LAMBDA / 300)
POINTS = RNG.uniform(-LAMBDA, LAMBDA, (60, 3))
assert mw.inspect(MAP, POINTS).usable
WAVE = mw.plane_wave(F, [1, 2, 3], [2, -1, 0])


def residuals(field, mapping):
    return mw.maxwell_residual(
        field, lambda x: mw.transform_medium(mapping, x), POINTS, step=LAMBDA / 400
    )


def test_transported_wave_solves_maxwell_in_the_transformed_medium():
    assert max(residuals(mw.transport(MAP, WAVE), MAP)) < 1e-5


def test_the_check_can_fail():
    """The same map with its Jacobian transposed, and with the medium left out."""
    wrong = mw.CallableMap(wavy, jacobian=lambda X: np.swapaxes(MAP.jacobian(X), -1, -2))
    with pytest.warns(mw.MapWarning):
        assert min(residuals(mw.transport(MAP, WAVE), wrong)) > 1e-2
    assert min(residuals(mw.transport(MAP, WAVE), mw.Affine(np.eye(3)))) > 1e-2


def test_references_solve_maxwell_in_air():
    air = mw.Affine(np.eye(3))
    guide = mw.te10(F, 22.86e-3)
    assert max(residuals(WAVE, air)) < 1e-6
    assert max(residuals(guide, air)) < 1e-6
    assert guide(POINTS).label.startswith("exact")
    assert mw.transport(MAP, guide)(POINTS).label.startswith("mapped")


def test_mapped_te10_in_the_bump():
    a = 22.86e-3
    bump = mw.WaveguideBump(a)
    n = 300
    X = np.stack([RNG.uniform(0.05, 0.95, n) * a, np.zeros(n), RNG.uniform(-2, 2, n) * a], -1)
    x = bump.forward(X)
    mapped = mw.transport(bump, mw.te10(F, a))
    errors = mw.maxwell_residual(mapped, lambda p: mw.transform_medium(bump, p), x, 2e-5)
    assert max(errors) < 1e-5
    # E along the invariant axis is carried over unchanged, and vanishes on the bump
    np.testing.assert_allclose(mapped(x).e[:, 1], mw.te10(F, a)(X).e[:, 1])
    wall = bump.forward(np.stack([np.zeros(9), np.zeros(9), np.linspace(-1, 1, 9) * a], -1))
    assert np.abs(mapped(wall).e).max() < 1e-12


def test_power_through_a_cross_section_is_the_power_of_the_mode():
    """Integrate over the narrowest section of the bumpy guide."""
    a = 22.86e-3
    bump = mw.WaveguideBump(a)
    x = np.linspace(bump.bump_height + 1e-9, a, 4001)
    section = np.stack([x, np.zeros_like(x), np.zeros_like(x)], -1)
    through = mw.poynting(mw.transport(bump, mw.te10(F, a))(section))[:, 2]
    straight = np.linspace(0, a, 4001)
    empty = mw.poynting(mw.te10(F, a)(np.stack([straight, 0 * straight, 0 * straight], -1)))[:, 2]
    assert np.trapezoid(through, x) == pytest.approx(np.trapezoid(empty, straight), rel=1e-5)
    assert np.trapezoid(empty, straight) > 0


def test_bad_references_are_refused():
    with pytest.raises(ValueError, match="perpendicular"):
        mw.plane_wave(F, [0, 0, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="cutoff"):
        mw.te10(6e9, 22.86e-3)
