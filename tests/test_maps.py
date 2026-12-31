import numpy as np
import pytest

import metricwave as mw

A = 22.86e-3
RNG = np.random.default_rng(1)


def rotation(axis, angle):
    k = np.cross(np.eye(3), np.asarray(axis) / np.linalg.norm(axis))
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def strip_points(n=400, reach=4.0):
    return np.stack(
        [RNG.uniform(0, A, n), RNG.uniform(-1, 1, n) * A, RNG.uniform(-reach, reach, n) * A], -1
    )


def shell_points(n=400):
    r, t = RNG.uniform(0.011, 0.2, n), RNG.uniform(0, 2 * np.pi, n)
    return np.stack([r * np.cos(t), r * np.sin(t), RNG.uniform(-1, 1, n)], -1)


SHELL = mw.RadialShell(inner=0.05, outer=0.1, core=0.01)
AFFINE = mw.Affine(rotation([1, 2, 3], 0.7) @ np.diag([1.2, 0.9, 1.0]), [0.1, -0.2, 0.3])


@pytest.mark.parametrize(
    ("mapping", "points"),
    [
        (AFFINE, shell_points()),
        (mw.Compose(AFFINE, SHELL), shell_points()),
        (SHELL, shell_points()),
        (mw.WaveguideBump(A), strip_points()),
    ],
    ids=["affine", "composition", "shell", "bump"],
)
def test_round_trip_and_jacobian(mapping, points):
    extent = np.ptp(points, axis=0).max()
    assert np.abs(mapping.inverse(mapping.forward(points)) - points).max() < 1e-10 * extent
    report = mw.inspect(mapping, points, step=1e-5 * extent)
    assert report.findings == ()
    assert report.status is mw.OneToOne.PROVEN
    assert report.jacobian_error < 1e-8


def test_composition_jacobian_is_the_product():
    both, X = mw.Compose(AFFINE, SHELL), shell_points()
    expected = AFFINE.matrix @ SHELL.jacobian(X)
    np.testing.assert_allclose(both.jacobian(X), expected, rtol=1e-10, atol=1e-12)


def test_one_point_keeps_its_shape():
    for mapping, point in ((mw.WaveguideBump(A), [0.01, 0, 0.002]), (SHELL, [0.05, 0.01, 0])):
        assert mapping.forward(point).shape == (3,)
        assert mapping.inverse(mapping.forward(point)).shape == (3,)
        assert mapping.jacobian(point).shape == (3, 3)
        assert mw.inspect(mapping, point).usable


def test_shell_moves_the_core_to_the_inner_wall_and_leaves_the_outside():
    assert np.linalg.norm(SHELL.forward([0.01, 0, 0])) == pytest.approx(0.05)
    np.testing.assert_allclose(SHELL.forward([0.0, 0.15, 0.3]), [0.0, 0.15, 0.3])


def test_bump_geometry_and_permittivity_range():
    bump = mw.WaveguideBump(A)
    top = bump.forward([0, 0, 0])
    assert top[0] == pytest.approx(0.3 * A)
    assert bump.bump_height == pytest.approx(0.3 * A)
    assert bump.forward([A, 0, 0.3 * A])[0] == pytest.approx(A)
    z = np.linspace(-6, 6, 801) * A
    grid = np.stack(np.broadcast_arrays(np.linspace(0, A, 101)[:, None], 0.0, z), -1)
    eps = 1 / np.abs(bump.derivative(grid)) ** 2
    assert eps.min() == pytest.approx(1.0, abs=1e-6)
    assert eps.max() == pytest.approx(3.576, abs=1e-3)
    ends = bump.forward([[0.5 * A, 0, -8 * A], [0.5 * A, 0, 8 * A]])[:, 2]
    assert 16 * A - (ends[1] - ends[0]) == pytest.approx(bump.added_length, rel=1e-4)
    # no overflow far away
    np.testing.assert_allclose(bump.derivative([[0, 0, 1e4], [0.5 * A, 0, -1e9]]), 1.0)
    np.testing.assert_allclose(bump.forward([0, 0, 1e4]), [0, 0, 1e4 - 0.3 * A], atol=1e-12)


@pytest.mark.parametrize("steepness", [0.3, np.pi / 4, 1.0, np.pi / 3, 1.3])
@pytest.mark.parametrize("excess", [0.97, 1.03])
def test_fold_rule_agrees_with_the_zeros_of_the_derivative(steepness, excess):
    height = excess * np.cos(steepness) ** 2 / steepness
    rate = steepness / A
    # abs(sech^2) <= 1/cos^2 and abs(tanh) <= max(1, tan) on the strip
    bound = 2 * height * steepness**2 / A * max(1, np.tan(steepness)) / np.cos(steepness) ** 2

    def build():
        return mw.Conformal2D(
            lambda w: w - height * A * np.tanh(rate * (w - 1j * A)),
            lambda w: 1 - height * steepness * (1 - np.tanh(rate * (w - 1j * A)) ** 2),
            z=(-9 * A, 9 * A),
            x=(0, A),
            curvature=bound,
        )

    if excess < 1:
        assert build().one_to_one(samples=40001)[0] is mw.OneToOne.PROVEN
        assert mw.WaveguideBump(A, height, steepness).one_to_one()[0] is mw.OneToOne.PROVEN
    else:
        with pytest.raises(mw.MapError, match="zero inside"):
            build()
        with pytest.raises(mw.MapError, match="folds"):
            mw.WaveguideBump(A, height, steepness)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: mw.WaveguideBump(A, height=0.35, steepness=np.pi / 3), "folds"),
        (lambda: mw.RadialShell(0.05, 0.1, core=0), "singular"),
        (lambda: mw.Affine(np.diag([1, 1, -1])), "mirrors"),
        (lambda: mw.Affine(np.diag([1, 1, 0])), "singular"),
    ],
)
def test_folded_and_singular_maps_cannot_be_built(build, message):
    with pytest.raises(mw.MapError, match=message):
        build()


def test_points_outside_the_domain_are_refused():
    bump = mw.WaveguideBump(A)
    with pytest.raises(mw.OutsideDomain, match="1 of 2 points"):
        bump.forward([[0.5 * A, 0, 0], [1.1 * A, 0, 0]])
    with pytest.raises(mw.MapError):
        bump.inverse([0.1 * A, 0, 0])  # inside the bump
    with pytest.raises(mw.OutsideDomain):
        SHELL.inverse([0.04, 0, 0])
    with pytest.raises(mw.OutsideDomain):
        SHELL.forward([0.005, 0, 0])


@pytest.mark.parametrize("bad", [[1.0, 2.0], 3.0, [np.nan, 0, 0]])
def test_points_must_be_three_finite_components(bad):
    with pytest.raises(ValueError, match="points"):
        AFFINE.forward(bad)


def test_covers_tells_the_device_from_the_bump():
    bump = mw.WaveguideBump(A)
    x = np.linspace(-0.2, 1.2, 141) * A
    line = np.stack([x, 0 * x, 0 * x], -1)
    np.testing.assert_array_equal(bump.covers(line), (x > 0.3 * A - 1e-9) & (x < A + 1e-9))
    np.testing.assert_array_equal(SHELL.covers([[0.04, 0, 0], [0.06, 0, 0]]), [False, True])
    assert bump.covers([0.5 * A, 0, 0]).shape == ()
