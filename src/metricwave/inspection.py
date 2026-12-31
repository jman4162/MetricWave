"""Check a map before trusting what is computed from it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from metricwave.conventions import FloatArray
from metricwave.maps import Map, OneToOne, as_points

# Fourth-order differences: steps, weights. The one-sided ones serve points on a wall, and next to a
# kink, where a stencil across it is wrong and the one that stays on the point's side is right.
STENCILS = (
    ((-2, -1, 1, 2), (1 / 12, -8 / 12, 8 / 12, -1 / 12)),
    ((0, 1, 2, 3, 4), (-25 / 12, 4, -3, 4 / 3, -1 / 4)),
    ((0, -1, -2, -3, -4), (25 / 12, -4, 3, -4 / 3, 1 / 4)),
)


@dataclass(frozen=True, eq=False)
class MapReport:
    """What was found at the sampled points.

    ``stretches`` are the singular values of the Jacobian, largest first. ``inverse_residual`` is
    the worst distance between X and inverse(forward(X)), and ``jacobian_error`` the worst
    difference from finite differences, both relative. ``unchecked`` counts the points at which no
    stencil fits into the domain. ``findings`` say what is wrong in words.
    """

    status: OneToOne
    reason: str
    determinant: FloatArray
    stretches: FloatArray
    inverse_residual: float
    jacobian_error: float
    unchecked: int
    findings: tuple[str, ...]

    @property
    def condition(self) -> FloatArray:
        """Largest over smallest stretch: the anisotropy the medium must have."""
        with np.errstate(divide="ignore"):
            return np.asarray(self.stretches[..., 0] / self.stretches[..., -1])

    @property
    def usable(self) -> bool:
        """No fold was found and nothing is inconsistent."""
        return self.status is not OneToOne.FOLDED and not self.findings

    def to_dict(self) -> dict[str, Any]:
        """Plain summary for the study files."""
        return {
            "one_to_one": str(self.status),
            "reason": self.reason,
            "determinant": [float(self.determinant.min()), float(self.determinant.max())],
            "largest_condition": float(self.condition.max()),
            "inverse_residual": self.inverse_residual,
            "jacobian_error": None if np.isnan(self.jacobian_error) else self.jacobian_error,
            "unchecked": self.unchecked,
            "findings": list(self.findings),
        }


def inspect(mapping: Map, virtual: ArrayLike, *, step: float | None = None) -> MapReport:
    """Sample a map at virtual points and report what the samples show.

    Samples can reveal a fold but cannot rule one out, so ``PROVEN`` comes only from what the map
    itself can show. A Jacobian or inverse that disagrees with the map takes that status away.
    ``step`` is the finite-difference step in metres, by default 1e-4 of the extent of the points.
    """
    X = as_points(virtual).reshape(-1, 3)
    if X.shape[0] == 0:
        raise ValueError("no points to inspect")
    extent = float(np.ptp(X, axis=0).max()) or 1.0
    h = 1e-4 * extent if step is None else step
    x, A = mapping.forward(X), mapping.jacobian(X)
    determinant = np.linalg.det(A)
    stretches = np.linalg.svd(A, compute_uv=False)
    status, reason = mapping.one_to_one()
    findings: list[str] = []
    if np.any(determinant <= 0):
        status = OneToOne.FOLDED
        reason = f"det A <= 0 at {int(np.sum(determinant <= 0))} of {determinant.size} points"
        findings.append(reason)

    try:
        residual = float(np.abs(mapping.inverse(x) - X).max() / extent)
    except ValueError as error:
        residual = np.inf
        findings.append(f"the inverse failed: {error}")
    else:
        if residual > 1e-8:
            findings.append(
                "inverse(forward(X)) is not X: the inverse is wrong, or two points share an image"
            )

    errors = _jacobian_errors(mapping, X, A, h)
    unchecked = int(np.sum(np.isnan(errors)))
    worst = float(np.nanmax(errors)) if unchecked < errors.size else np.nan
    if unchecked == errors.size:
        findings.append("the Jacobian was not checked: no stencil fits into the domain")
    elif worst > 1e-5:
        findings.append(
            "the Jacobian does not match finite differences of the map at "
            f"{int(np.sum(errors > 1e-5))} of {errors.size} points"
        )
    if findings and status is OneToOne.PROVEN:
        status = OneToOne.NOT_PROVEN
    if not findings:
        mapping._settled = True
    return MapReport(
        status, reason, determinant, stretches, residual, worst, unchecked, tuple(findings)
    )


def _jacobian_errors(mapping: Map, X: FloatArray, A: FloatArray, h: float) -> FloatArray:
    """Relative error of A at each point, NaN where a column could not be checked."""
    worst = np.zeros(len(X))
    size = np.linalg.norm(A, axis=(1, 2))
    for j in range(3):
        best = np.full(len(X), np.nan)
        for steps, weights in STENCILS:
            offsets = np.zeros((len(steps), 3))
            offsets[:, j] = h * np.array(steps)
            cloud = X[:, None, :] + offsets
            fits = np.all(mapping.contains(cloud), axis=1)
            if np.any(fits):
                column = np.einsum("s,nsi->ni", weights, mapping.forward(cloud[fits])) / h
                error = np.linalg.norm(column - A[fits, :, j], axis=1) / size[fits]
                best[fits] = np.fmin(best[fits], error)
        worst = np.maximum(worst, best)
    return worst
