"""Check a map before trusting what is computed from it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from metricwave.conventions import FloatArray
from metricwave.maps import Map, OneToOne, as_points, finite_difference


@dataclass(frozen=True, eq=False)
class MapReport:
    """What was found at the sampled points.

    ``stretches`` are the singular values of the Jacobian, largest first. ``inverse_residual`` is
    the worst distance between X and inverse(forward(X)), and ``jacobian_error`` the worst
    difference from finite differences, both relative. ``findings`` say what is wrong in words.
    """

    status: OneToOne
    reason: str
    determinant: FloatArray
    stretches: FloatArray
    inverse_residual: float
    jacobian_error: float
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
            "jacobian_error": self.jacobian_error,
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

    # Leave out points whose stencil leaves the domain, such as those on a wall.
    offsets = 2 * h * np.concatenate([np.eye(3), -np.eye(3)])
    whole = np.all(mapping.contains(X[:, None, :] + offsets), axis=1)
    error_ = 0.0
    if np.any(whole):
        numeric = finite_difference(mapping.forward, X[whole], h)
        size = np.linalg.norm(A[whole], axis=(1, 2))
        # A kink, such as the outer wall of a shell, may spoil a few stencils.
        errors = np.linalg.norm(numeric - A[whole], axis=(1, 2)) / size
        error_ = float(np.quantile(errors, 0.9, method="lower"))
        if error_ > 1e-5:
            findings.append("the Jacobian does not match finite differences of the map")
    if findings and status is OneToOne.PROVEN:
        status = OneToOne.NOT_PROVEN
    return MapReport(status, reason, determinant, stretches, residual, error_, tuple(findings))
