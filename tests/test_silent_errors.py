"""Cases found in review: each gave a wrong answer without an error."""

import numpy as np
import pytest

import metricwave as mw
from metricwave.reference import pec_scattering, solve_guide

A = 22.86e-3
RNG = np.random.default_rng(11)


# --- one-to-one status ---


def bump_functions(width, height, steepness):
    rate = steepness / width
    return (
        lambda w: w - height * width * np.tanh(rate * (w - 1j * width)),
        lambda w: 1 - height * steepness * (1 - np.tanh(rate * (w - 1j * width)) ** 2),
    )


def test_a_fold_between_samples_is_not_called_proven():
    f, df = bump_functions(100e-6, 0.35, np.pi / 3)
    small = mw.Conformal2D(f, df, z=(-0.5, 0.7), x=(0, 100e-6))
    assert small.one_to_one()[0] is mw.OneToOne.NOT_PROVEN


def test_a_pole_inside_is_not_called_proven():
    """w and 0.01/w share an image, and the double pole hides the two zeros from the edge."""
    joukowski = mw.Conformal2D(
        lambda w: w + 0.01 / w, lambda w: 1 - 0.01 / w**2, z=(-1, 1), x=(-1, 1)
    )
    assert joukowski.one_to_one()[0] is mw.OneToOne.NOT_PROVEN


def test_a_bound_on_the_curvature_makes_the_samples_a_proof():
    shape = {"z": (-1, 1), "x": (-1, 1)}
    f, df = (lambda w: w + 0.1 * w**2), (lambda w: 1 + 0.2 * w)
    assert mw.Conformal2D(f, df, **shape).one_to_one()[0] is mw.OneToOne.NOT_PROVEN
    assert mw.Conformal2D(f, df, **shape, curvature=0.2).one_to_one()[0] is mw.OneToOne.PROVEN
    # with a bound too large for the samples, nothing is claimed
    assert mw.Conformal2D(f, df, **shape, curvature=1e5).one_to_one()[0] is mw.OneToOne.NOT_PROVEN


@pytest.mark.parametrize(
    ("x", "z"), [((-1, 1.1), (-1, 1)), ((0, 1), (0, 1))], ids=["zero inside", "zero on the edge"]
)
def test_folded_and_singular_conformal_maps_cannot_be_built(x, z):
    with pytest.raises(mw.MapError):
        mw.Conformal2D(lambda w: w**2, lambda w: 2 * w, z=z, x=x)


@pytest.mark.parametrize(
    ("f", "df", "z", "x"),
    [
        (lambda w: -1 / w, lambda w: 1 / w**2, (0.2, 1), (0, 0.15)),
        (np.log, lambda w: 1 / w, (0.1, 3), (-1, 1)),
    ],
    ids=["inversion", "logarithm"],
)
def test_conformal_maps_far_from_the_identity_can_be_inverted(f, df, z, x):
    mapping = mw.Conformal2D(f, df, z=z, x=x)
    points = np.stack([RNG.uniform(*x, 500), np.zeros(500), RNG.uniform(*z, 500)], -1)
    image = mapping.forward(points)
    assert mapping.covers(image).all()
    np.testing.assert_allclose(mapping.inverse(image), points, atol=1e-10)


# --- inspection and numerical derivatives ---


def test_a_wrong_jacobian_is_found_on_a_wall_and_at_a_few_points():
    bump = mw.WaveguideBump(A)
    on_wall = np.stack([np.zeros(50), np.zeros(50), np.linspace(-2, 2, 50) * A], -1)
    assert mw.inspect(bump, on_wall).status is mw.OneToOne.PROVEN
    assert mw.inspect(bump, on_wall).jacobian_error < 1e-7

    class Transposed(mw.WaveguideBump):
        def _jacobian(self, X):
            return np.swapaxes(super()._jacobian(X), -1, -2)

    assert not mw.inspect(Transposed(A), on_wall).usable

    def few_wrong(X):
        out = np.broadcast_to(np.eye(3), (len(X), 3, 3)).copy()
        out[X[:, 0] > 0.9, 0, 0] = 5.0
        return out

    points = np.stack([np.linspace(0, 1, 200), np.zeros(200), np.zeros(200)], -1)
    report = mw.inspect(mw.CallableMap(lambda X: X, lambda x: x, few_wrong), points)
    assert any("Jacobian" in finding for finding in report.findings)


def test_a_kink_does_not_look_like_a_wrong_jacobian():
    shell = mw.RadialShell(0.05, 0.1, 0.01)
    angle = RNG.uniform(0, 2 * np.pi, 200)
    radius = 0.1 + RNG.uniform(-1e-5, 1e-5, 200)
    near = np.stack([radius * np.cos(angle), radius * np.sin(angle), 0 * angle], -1)
    report = mw.inspect(shell, near)
    assert report.findings == ()
    assert report.unchecked == 0


@pytest.mark.parametrize("period", [2e-6, 2.5e-6, 1e-5])
def test_a_difference_step_too_coarse_for_the_map_is_refused(period):
    def ripple(X):
        shift = 0.05 * period * np.sin(2 * np.pi * X[..., 2] / period)
        return X + np.stack([shift, 0 * shift, 0 * shift], -1)

    points = np.stack([np.zeros(20), np.zeros(20), RNG.uniform(0, 1e-5, 20)], -1)
    with pytest.raises(mw.MapError, match="step"):
        mw.CallableMap(ripple).jacobian(points)
    fine = mw.CallableMap(ripple, step=period / 300).jacobian(points)
    expected = 0.1 * np.pi * np.cos(2 * np.pi * points[:, 2] / period)
    np.testing.assert_allclose(fine[:, 0, 2], expected, atol=1e-5)


def test_an_unproven_map_warns_until_it_is_inspected():
    points = RNG.uniform(-0.05, 0.05, (50, 3))

    def bend(X):
        return X + np.stack([1e-3 * np.sin(60 * X[..., 2]), 0 * X[..., 0], 0 * X[..., 0]], -1)

    with pytest.warns(mw.MapWarning, match="inspect"):
        mw.transform_medium(mw.CallableMap(bend), points)
    checked = mw.CallableMap(bend)
    assert mw.inspect(checked, points).usable
    mw.transform_medium(checked, points)  # a warning would be an error here


def test_empty_arrays_and_the_wall_of_a_tiny_core():
    empty = np.empty((0, 3))
    identity = mw.CallableMap(lambda X: X)
    assert identity.inverse(empty).shape == (0, 3)
    shell = mw.RadialShell(0.05, 0.1, 5e-7)
    angle = RNG.uniform(0, 2 * np.pi, 200)
    wall = 5e-7 * np.stack([np.cos(angle), np.sin(angle), 0 * angle], -1)
    np.testing.assert_allclose(shell.inverse(shell.forward(wall)), wall, atol=1e-16)


# --- media ---


def test_pixelate_depends_on_the_point_alone():
    bump = mw.WaveguideBump(A)
    virtual = np.stack([RNG.uniform(0, A, 2000), np.zeros(2000), RNG.uniform(-A, A, 2000)], -1)
    points = bump.forward(virtual)
    blocks = mw.pixelate(mw.scalar_profile(bump), 2e-3, bump.covers, samples=3)
    together = blocks(points).eps
    alone = np.array([blocks(p).eps for p in points[:20]])
    np.testing.assert_allclose(alone, together[:20], rtol=1e-12)


def test_a_negative_isotropic_permeability_stays_negative():
    medium = mw.transform_medium(mw.Affine(np.eye(3)), [0, 0, 0], eps=-1, mu=-1)
    assert medium.as_scalar("y").mu == -1


def test_a_wave_needs_a_direction():
    with pytest.raises(ValueError, match="direction"):
        mw.plane_wave(1e9, direction=(0, 0, 0))
    with pytest.raises(ValueError, match="polarization"):
        mw.plane_wave(1e9, polarization=(0, 0, 0))


# --- references ---


@pytest.mark.parametrize("ka", [1e-8, 45, 100])
def test_scattering_of_small_and_large_cylinders(ka):
    width = pec_scattering(1.0, ka).width
    if ka > 1:
        # twice the shadow, plus the known edge correction for E along the axis
        assert width == pytest.approx(4 * (1 + 0.49807 * ka ** (-2 / 3)), rel=1e-3)
        assert width == pytest.approx(pec_scattering(1.0, ka, int(ka) + 60).width, rel=1e-10)
    else:
        assert np.isfinite(width)


def slab(frequency, eps, front, back, half):
    """Slab across an empty guide, exact, with ports at -half and +half."""
    k0, kc = mw.wavenumber(frequency), np.pi / A
    b0, b1 = np.sqrt(k0**2 - kc**2 + 0j), np.sqrt(eps * k0**2 - kc**2 + 0j)
    r, p = (b0 - b1) / (b0 + b1), np.exp(-1j * b1 * (back - front))
    s11 = r * (1 - p**2) / (1 - r**2 * p**2) * np.exp(-2j * b0 * (half + front))
    s21 = (1 - r**2) * p / (1 - r**2 * p**2) * np.exp(-1j * b0 * (2 * half - (back - front)))
    return s11, s21


def slab_profile(eps, front, back):
    def profile(points):
        inside = (points[..., 2] > front) & (points[..., 2] < back)
        return mw.ScalarMedium(points, np.where(inside, eps, 1.0), np.asarray(1.0))

    return profile


def test_both_phases_of_an_off_centre_slab():
    flat = mw.WaveguideBump(A, height=1e-9)
    args = (2.2 - 0.05j, 0.6 * A, 1.1 * A)
    found = solve_guide(flat, slab_profile(*args), 10e9, 3 * A, per_width=800)
    s11, s21 = slab(10e9, *args, 3 * A)
    assert found.s11 == pytest.approx(s11, abs=5e-3)
    assert found.s21 == pytest.approx(s21, abs=5e-3)


@pytest.mark.parametrize("steepness", [0.3, 0.1])
def test_shallow_bumps_get_a_long_enough_model(steepness):
    """A bump many wavelengths long barely reflects; a short model invents a reflection."""
    bump = mw.WaveguideBump(A, 0.3, steepness)
    assert abs(solve_guide(bump, mw.uniform(), 10e9, 4 * A).s11) < 1e-3
    with pytest.raises(ValueError, match="reach"):
        solve_guide(bump, mw.uniform(), 10e9, 4 * A, reach=6)


def test_a_device_through_the_ports_is_refused():
    bump = mw.WaveguideBump(A)
    with pytest.raises(ValueError, match="air"):
        solve_guide(bump, mw.cut(mw.uniform(2.2), 5 * A), 10e9, 4 * A)


# --- EdgeFEM ---


@pytest.fixture(scope="module")
def guides():
    pytest.importorskip("pyedgefem")
    return pytest.importorskip("metricwave.interop.edgefem").GuideMesh


@pytest.mark.consumers
def test_an_off_centre_slab_is_not_mirrored(guides):
    bump = mw.WaveguideBump(A)
    profile = slab_profile(2.2, 0.8 * A, 1.3 * A)
    found = guides.build(bump, 4 * A, 1.4e-3).solve(profile, 10e9)
    want = solve_guide(bump, profile, 10e9, 4 * A)
    mirrored = solve_guide(bump, slab_profile(2.2, -1.3 * A, -0.8 * A), 10e9, 4 * A)
    assert abs(found.s11 - want.s11) < 0.1
    assert abs(found.s21 - want.s21) < 0.1
    assert abs(mirrored.s11 - want.s11) > 0.3


@pytest.mark.consumers
@pytest.mark.parametrize("shape", [(0.6, np.pi / 4), (0.02, 1.4)])
def test_steep_walls_do_not_put_elements_outside_the_device(guides, shape):
    bump = mw.WaveguideBump(A, *shape)
    device = mw.cut(mw.scalar_profile(bump), 3.5 * A)
    result = guides.build(bump, 5 * A, 2e-3).solve(device, 8.5e9)
    assert abs(result.s11) < 0.06


@pytest.mark.consumers
def test_ports_must_be_where_the_guide_is_straight(guides):
    with pytest.raises(ValueError, match="straight"):
        guides.build(mw.WaveguideBump(A, 0.3, 0.3), 4 * A, 1.4e-3)


@pytest.mark.consumers
def test_an_open_gmsh_session_is_neither_used_nor_changed(guides):
    gmsh = pytest.importorskip("gmsh")
    bump = mw.WaveguideBump(A)
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("mine")
        mine = {
            "SaveAll": 1,
            "ElementOrder": 2,
            "Binary": 1,
            "ScalingFactor": 1000,
            "MeshSizeMax": 7,
        }
        for name, value in mine.items():
            gmsh.option.setNumber(f"Mesh.{name}", value)
        result = guides.build(bump, 4 * A, 3e-3).solve(mw.uniform(), 10e9)
        assert 0.25 < abs(result.s11) < 0.42
        assert {n: gmsh.option.getNumber(f"Mesh.{n}") for n in mine} == mine
        assert gmsh.model.getCurrent() == "mine"
    finally:
        gmsh.finalize()
