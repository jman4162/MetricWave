import numpy as np
import pytest

import metricwave as mw

RNG = np.random.default_rng(2)
CUBE = RNG.uniform(-0.05, 0.05, (300, 3))


def wavy(X):
    k = 2 * np.pi / 0.1
    return X + 3e-3 * np.stack(
        [np.sin(k * X[..., 1]), np.sin(k * X[..., 2]), np.sin(k * X[..., 0])], -1
    )


def test_a_smooth_function_is_usable_but_never_proven():
    report = mw.inspect(mw.CallableMap(wavy), CUBE)
    assert report.usable
    assert report.status is mw.OneToOne.NOT_PROVEN
    assert report.inverse_residual < 1e-10
    assert report.condition.min() >= 1


def test_a_wrong_jacobian_is_found():
    right = mw.CallableMap(wavy)
    wrong = mw.CallableMap(wavy, jacobian=lambda X: np.swapaxes(right.jacobian(X), -1, -2))
    report = mw.inspect(wrong, CUBE)
    assert not report.usable
    assert any("Jacobian" in f for f in report.findings)


def test_a_wrong_inverse_is_found():
    report = mw.inspect(mw.CallableMap(wavy, inverse=lambda x: x), CUBE)
    assert not report.usable
    assert any("inverse" in f for f in report.findings)


def test_overlap_without_a_negative_determinant_is_found():
    """w -> w^2 on both half-planes: det > 0 everywhere, but w and -w land together."""

    def square(X):
        w = (X[..., 2] + 1j * X[..., 0]) ** 2
        return np.stack([w.imag, X[..., 1], w.real], -1)

    def root(x):
        w = np.sqrt(x[..., 2] + 1j * x[..., 0])
        return np.stack([w.imag, x[..., 1], w.real], -1)

    report = mw.inspect(mw.CallableMap(square, inverse=root), CUBE)
    assert report.determinant.min() > 0
    assert not report.usable


def test_a_mirror_is_reported_as_folded():
    flip = np.array([1, 1, -1.0])
    report = mw.inspect(mw.CallableMap(lambda X: X * flip, lambda x: x * flip), CUBE)
    assert report.status is mw.OneToOne.FOLDED
    assert "300 of 300" in report.reason


def test_a_proven_map_with_a_wrong_derivative_loses_the_status():
    wrong = mw.Conformal2D(
        lambda w: w * 1.1, lambda w: np.ones_like(w), z=(-1, 1), x=(-1, 1), curvature=0
    )
    assert wrong.one_to_one()[0] is mw.OneToOne.PROVEN
    report = mw.inspect(wrong, CUBE)
    assert report.status is mw.OneToOne.NOT_PROVEN
    assert not report.usable


def test_summary_is_plain():
    summary = mw.inspect(mw.CallableMap(wavy), CUBE).to_dict()
    assert summary["one_to_one"] == "not proven"
    assert summary["findings"] == []
    with pytest.raises(ValueError, match="no points"):
        mw.inspect(mw.CallableMap(wavy), np.empty((0, 3)))
