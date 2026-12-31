"""Scattering of a plane wave by a conducting cylinder in a radially anisotropic shell.

E is along the axis, z. For the azimuthal order m the field in the shell obeys

    (1/r) d/dr (r / mu_phi dE/dr) - m^2 / (r^2 mu_r) E + k0^2 eps_z E = 0,    E = 0 at the core.

It is integrated as an ordinary differential equation and matched to Hankel functions outside, so a
shell with any tensor can be checked without a mesh and without the theory that produced it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import h2vp, hankel2, jv, jvp

from metricwave.conventions import ComplexArray, FloatArray
from metricwave.media import Medium


@dataclass(frozen=True, eq=False)
class Scattering:
    """Coefficients c_m, m = 0, 1, ...: E = sum over all m of j^-m (J_m - c_m H_m) exp(jm phi)."""

    k0: float
    coefficients: ComplexArray

    @property
    def width(self) -> float:
        """Total scattering width in metres: scattered power per length over incident density."""
        power = np.abs(self.coefficients) ** 2
        return float(4 / self.k0 * (power[0] + 2 * power[1:].sum()))


def _orders(x: float) -> int:
    """Enough azimuthal orders for a cylinder of radius x / k0."""
    return int(np.ceil(x + 4 * x ** (1 / 3) + 6))


def pec_scattering(radius: float, k0: float, orders: int | None = None) -> Scattering:
    """Bare conducting cylinder, exact. ``orders`` defaults to enough for convergence."""
    x = k0 * radius
    m = np.arange(_orders(x) if orders is None else orders)
    with np.errstate(all="ignore"):
        coefficients = jv(m, x) / hankel2(m, x)
    # Hankel functions of high order overflow for a thin wire, where the coefficient is zero.
    return Scattering(k0, np.where(np.isfinite(coefficients), coefficients, 0.0))


def shell_scattering(
    medium: Callable[[FloatArray], Medium],
    inner: float,
    outer: float,
    k0: float,
    *,
    orders: int | None = None,
    tolerance: float = 1e-10,
) -> Scattering:
    """Conducting cylinder of radius ``inner`` in a shell up to ``outer``, air outside.

    ``medium`` gives the tensors at physical points, for example ``transform_medium`` of a map. It
    must have rotational symmetry and principal axes along r, phi and z; both are checked at a few
    points. ``orders`` defaults to enough for convergence at this size.
    """
    if not 0 < inner < outer:
        raise ValueError(f"need 0 < inner < outer, got {inner} and {outer}")
    _check_symmetry(medium, inner, outer)
    count = _orders(k0 * outer) if orders is None else orders
    m = np.arange(count)

    def rates(r: float, y: ComplexArray) -> ComplexArray:
        here = medium(np.array([min(max(r, inner), outer * (1 - 1e-14)), 0.0, 0.0]))
        e, flux = y[:count], y[count:]  # flux = r / mu_phi dE/dr
        slope = here.mu[1, 1] / r * flux
        return np.concatenate(
            [slope, (m**2 / (r * here.mu[0, 0]) - k0**2 * here.eps[2, 2] * r) * e]
        )

    start = np.concatenate([np.zeros(count), np.ones(count)]).astype(np.complex128)
    # The flux starts at one and E at zero, so this absolute tolerance is far below both.
    found = solve_ivp(rates, (inner, outer), start, method="DOP853", rtol=tolerance, atol=1e-30)
    if not found.success:
        raise RuntimeError(f"the radial equation was not solved: {found.message}")
    e, slope = found.y[:count, -1], found.y[count:, -1] / outer
    x = k0 * outer
    top = e * k0 * jvp(m, x) - slope * jv(m, x)
    bottom = e * k0 * h2vp(m, x) - slope * hankel2(m, x)
    return Scattering(k0, np.asarray(top / bottom))


def _check_symmetry(medium: Callable[[FloatArray], Medium], inner: float, outer: float) -> None:
    radii = inner + (outer - inner) * np.array([0.1, 0.5, 0.9])
    first = medium(np.stack([radii, 0 * radii, 0 * radii], -1))
    for name in ("eps", "mu"):
        tensor = getattr(first, name)
        off = np.abs(tensor * (1 - np.eye(3))).max() / np.abs(tensor).max()
        if off > 1e-9:
            raise ValueError(f"{name} is not diagonal in r, phi and z")
    for angle in (0.7, 2.9):
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        there = medium(np.stack([radii * c, radii * s, 0 * radii], -1))
        for name in ("eps", "mu"):
            expected = turn @ getattr(first, name) @ turn.T
            if np.abs(getattr(there, name) - expected).max() > 1e-9 * np.abs(expected).max():
                raise ValueError(f"{name} does not have rotational symmetry about z")
