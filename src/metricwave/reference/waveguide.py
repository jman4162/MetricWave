"""Reflection of a dielectric device in a guide with a bump, by coupled modes.

In the virtual strip the bumpy guide is straight, and E along y obeys

    (d2/dX2 + d2/dZ2 + k0^2 q) E = 0,    q(X, Z) = eps(x) |f'|^2,

where eps is the permittivity really present at the physical point x = f(X, Z). An ideal device has
q = 1. Expanding E in the sine modes of the straight guide gives coupled equations along Z, solved
here by second-order differences with an exact radiation condition for each mode.

The method uses the map's geometry but not the rule for the medium: any eps may be filled in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from metricwave.conventions import C0, wavenumber
from metricwave.maps import WaveguideBump
from metricwave.media import Profile


@dataclass(frozen=True)
class GuideResult:
    """S-parameters of the TE10 mode at port planes z = -half_length and z = +half_length."""

    frequency: float
    s11: complex
    s21: complex
    half_length: float
    source: str

    @property
    def absorbed(self) -> float:
        """Share of the incident power that is neither reflected nor transmitted."""
        return 1 - abs(self.s11) ** 2 - abs(self.s21) ** 2


def check_band(frequency: float, width: float) -> None:
    """Refuse a frequency at which the empty guide does not carry exactly one mode."""
    low, high = C0 / (2 * width), C0 / width
    if not low < frequency < high:
        raise ValueError(
            f"{frequency:.6g} Hz is outside the single-mode band of a {width * 1e3:.4g} mm guide, "
            f"{low:.4g} to {high:.4g} Hz"
        )


def _reach(bump: WaveguideBump, tolerance: float = 2e-4) -> float:
    """Widths from the middle to where the bumpy guide is straight within ``tolerance``."""
    return max(float(np.log(bump.tail(0.0) / tolerance)) / (2 * bump.steepness), 0.0)


def solve_guide(
    bump: WaveguideBump,
    profile: Profile,
    frequency: float,
    half_length: float,
    *,
    modes: int = 8,
    per_width: int = 400,
    reach: float | None = None,
) -> GuideResult:
    """Reflection and transmission of the guide filled with ``profile``.

    ``profile`` must be air from the port planes outward and have mu = 1. ``per_width`` is the
    number of steps per guide width and ``reach`` the half length of the model in widths, by default
    enough for the tails of the bump. The result is referred to the planes at ``half_length``, as if
    the guide were straight from there on.
    """
    a = bump.width
    check_band(frequency, a)
    needed = max(half_length / a + bump.height, _reach(bump))
    if reach is None:
        reach = needed + 0.01
    elif reach < needed:
        raise ValueError(
            f"the model is too short for this bump: reach must be {needed:.3g} or more"
        )
    k0 = wavenumber(frequency)
    z = np.linspace(-reach * a, reach * a, round(2 * reach * per_width) + 1)
    h = z[1] - z[0]
    nodes, weights = np.polynomial.legendre.leggauss(64)
    x, w = (nodes + 1) * a / 2, weights * a / 2
    X = np.stack(np.broadcast_arrays(x, 0.0, z[:, None]), axis=-1)
    filled = profile(bump.forward(X))
    if np.any(np.abs(filled.mu - 1) > 1e-9):
        raise ValueError("this solver handles dielectrics only, and the profile has mu != 1")
    q = filled.eps * np.abs(bump.derivative(X)) ** 2
    beyond = np.abs(filled.points[..., 2]) > half_length
    if np.abs(filled.eps[beyond] - 1).max(initial=0) > 1e-6:
        raise ValueError("the profile must be air from the ports outward; see cut()")

    n = np.arange(1, modes + 1)
    cutoff = n * np.pi / a
    shapes = np.sin(np.outer(x, cutoff))
    coupling = (2 / a) * np.einsum("zx,xn,xm,x->znm", q - 1, shapes, shapes, w, optimize=True)
    gamma = np.where(
        cutoff < k0,
        1j * np.sqrt(np.abs(k0**2 - cutoff**2)),
        np.sqrt(np.abs(cutoff**2 - k0**2)) + 0j,
    )
    # E'' = (gamma^2 - k0^2 C) E. A ghost node with E' = +-gamma E closes each end.
    blocks = (k0**2 * coupling).astype(np.complex128)
    diagonal = np.arange(modes)
    blocks[:, diagonal, diagonal] -= gamma**2 + 2 / h**2
    for end in (0, -1):
        blocks[end, diagonal, diagonal] -= 2 * gamma / h
    size, band = modes * z.size, modes
    ab = np.zeros((2 * band + 1, size), dtype=np.complex128)
    row = np.arange(z.size)[:, None, None] * modes
    i, j = row + diagonal[:, None], row + diagonal
    i, j = np.broadcast_arrays(i, j)
    ab[band + i - j, j] = blocks
    upper, lower = np.full(size, 1 / h**2), np.full(size, 1 / h**2)
    upper[band : 2 * band] *= 2  # row 0 couples to node 1 twice
    lower[size - 2 * band : size - band] *= 2
    ab[0, band:] = upper[band:]
    ab[-1, : size - band] = lower[: size - band]
    right = np.zeros(size, dtype=np.complex128)
    right[0] = -4 * gamma[0] / h
    e = solve_banded((band, band), ab, right).reshape(z.size, modes)

    # Far from the bump, physical z = Z -+ A, so the port planes sit at Z = -+(half_length + A).
    beta = np.sqrt(k0**2 - cutoff[0] ** 2)
    back = np.exp(1j * beta * 2 * (reach * a - half_length - bump.added_length / 2))
    source = f"coupled modes ({modes} modes, {per_width} steps per width)"
    return GuideResult(
        frequency, complex((e[0, 0] - 1) * back), complex(e[-1, 0] * back), half_length, source
    )
