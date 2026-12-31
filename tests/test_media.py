import numpy as np
import pytest

import metricwave as mw

A = 22.86e-3
RNG = np.random.default_rng(3)
BUMP = mw.WaveguideBump(A)
VIRTUAL = np.stack(
    [RNG.uniform(0, A, 500), RNG.uniform(0, 0.01, 500), RNG.uniform(-3 * A, 3 * A, 500)], -1
)
INSIDE = BUMP.forward(VIRTUAL)


def test_identity_and_rotation_leave_an_isotropic_medium_alone():
    c, s = np.cos(0.4), np.sin(0.4)
    turn = mw.Affine([[c, -s, 0], [s, c, 0], [0, 0, 1]], offset=[1, 2, 3])
    for mapping in (mw.Affine(np.eye(3)), turn):
        medium = mw.transform_medium(mapping, INSIDE, eps=2.2 - 0.01j, mu=1.5)
        np.testing.assert_allclose(
            medium.eps, np.broadcast_to((2.2 - 0.01j) * np.eye(3), (500, 3, 3)), atol=1e-14
        )
        np.testing.assert_allclose(
            medium.mu, np.broadcast_to(1.5 * np.eye(3), (500, 3, 3)), atol=1e-14
        )


def test_a_stretch_by_hand():
    """Stretching z by 2: a slab twice as thick with half the tangential and twice the normal value."""
    medium = mw.transform_medium(mw.Affine(np.diag([1, 1, 2.0])), [0, 0, 1], eps=3)
    np.testing.assert_allclose(medium.eps, np.diag([1.5, 1.5, 6.0]))
    np.testing.assert_allclose(medium.mu, np.diag([0.5, 0.5, 2.0]))


def test_a_rotation_turns_a_tensor():
    turn = mw.Affine([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    medium = mw.transform_medium(turn, [0, 0, 0], eps=np.diag([2, 3, 4]))
    np.testing.assert_allclose(medium.eps, np.diag([3, 2, 4]), atol=1e-15)


def test_virtual_material_as_a_function():
    graded = mw.transform_medium(mw.Affine(np.eye(3)), INSIDE, eps=lambda X: 1 + X[:, 0] / A)
    np.testing.assert_allclose(graded.eps[:, 1, 1], 1 + INSIDE[:, 0] / A)
    with pytest.raises(ValueError, match="returned shape"):
        mw.transform_medium(mw.Affine(np.eye(3)), INSIDE, eps=lambda X: X)


def test_the_bump_needs_only_a_dielectric():
    scalar = mw.transform_medium(BUMP, INSIDE).as_scalar("y")
    np.testing.assert_allclose(scalar.eps, 1 / np.abs(BUMP.derivative(VIRTUAL)) ** 2, rtol=1e-9)
    np.testing.assert_allclose(scalar.mu, 1.0, atol=1e-12)
    assert scalar.forced == ()


def test_a_shell_is_not_a_scalar_unless_forced():
    shell = mw.RadialShell(0.05, 0.1, 0.01)
    medium = mw.transform_medium(shell, [[0.07, 0, 0], [0.05, 0.05, 0]])
    with pytest.raises(mw.ReductionRefused) as refused:
        medium.as_scalar("z")
    assert set(refused.value.problems) == {"anisotropy"}
    forced = medium.as_scalar("z", force=["anisotropy"])
    assert forced.forced == ("anisotropy",)
    np.testing.assert_allclose(forced.mu, 1.0)
    with pytest.raises(mw.ReductionRefused, match="coupling"):
        medium.as_scalar("x", force=["anisotropy"])
    with pytest.raises(ValueError, match="x, y or z"):
        medium.as_scalar("r")


def test_gain_is_refused_with_a_hint():
    with pytest.raises(ValueError, match="from_physics_convention"):
        mw.transform_medium(mw.Affine(np.eye(3)), [0, 0, 0], eps=2 + 0.1j)
    with pytest.raises(ValueError, match="gain"):
        mw.uniform(2 + 0.1j)(INSIDE)
    # a lossless gyrotropic tensor is Hermitian, with imaginary parts but no gain
    gyro = np.array([[2, 0.3j, 0], [-0.3j, 2, 0], [0, 0, 1]])
    assert mw.transform_medium(mw.Affine(np.eye(3)), [0, 0, 0], mu=gyro).mu[0, 1] == 0.3j


def test_a_fold_in_a_function_is_refused():
    flip = np.array([1, 1, -1.0])
    with pytest.warns(mw.MapWarning), pytest.raises(mw.MapError, match="folds"):
        mw.transform_medium(mw.CallableMap(lambda X: X * flip, lambda x: x * flip), INSIDE)


def test_profiles():
    ideal = mw.scalar_profile(BUMP)
    eps = ideal(INSIDE).eps
    short = mw.cut(ideal, 2 * A)(INSIDE).eps
    away = np.abs(INSIDE[:, 2]) > 2 * A
    assert away.any()
    np.testing.assert_array_equal(short[away], 1)
    np.testing.assert_array_equal(short[~away], eps[~away])
    np.testing.assert_allclose(mw.clamp(ideal, 2.0)(INSIDE).eps, np.maximum(eps.real, 2.0))
    palette = [1, 2.2 - 0.002j, 3.5 - 0.005j]
    stepped = mw.quantize(ideal, palette)(INSIDE).eps
    assert set(stepped) <= set(np.asarray(palette, complex))
    assert np.abs(stepped.real - eps.real).max() <= 0.65 + 1e-9
    assert ideal(INSIDE[0]).eps.shape == ()
    with pytest.raises(ValueError, match="non-empty"):
        mw.quantize(ideal, [])(INSIDE)


def test_pixels_average_over_the_part_inside():
    ideal = mw.scalar_profile(BUMP)

    few = INSIDE[:40]
    coarse = mw.pixelate(ideal, 2e-3, BUMP.covers, samples=3)(few).eps
    assert np.abs(coarse - ideal(few).eps).max() < 0.4
    fine = mw.pixelate(ideal, 1e-5, BUMP.covers, samples=3)(few).eps
    np.testing.assert_allclose(fine, ideal(few).eps, rtol=2e-3)
    same = mw.pixelate(ideal, 1.0, lambda x: np.zeros(len(x), bool))(few).eps
    np.testing.assert_allclose(same, ideal(few).eps)
