"""A shell that makes a conducting cylinder look small, and what the textbook shortcut costs.

    python examples/cylinder_shell.py

The full shell needs graded permittivity and permeability tensors, so this is a check of the
theory and of the reduced parameters, and not a design one can order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import metricwave as mw
from metricwave.reference import pec_scattering, shell_scattering
from metricwave.study import Evidence, GapStudy, Row

INNER, OUTER = 0.05, 0.1
CORE = 0.01 * INNER
K0 = 4 * np.pi / OUTER
FREQUENCY = K0 * mw.conventions.C0 / (2 * np.pi)


def reduced(points: np.ndarray) -> mw.Medium:
    """Reduced set for E along z: only mu_r is graded, and the index of each ray is kept.

    Follows S. A. Cummer et al., Phys. Rev. E 74, 036621 (2006), for the ideal shell.
    """
    r = np.hypot(points[..., 0], points[..., 1])
    radial = np.stack([points[..., 0] / r, points[..., 1] / r, np.zeros_like(r)], axis=-1)
    mu_r = np.maximum(((r - INNER) / r) ** 2, 1e-9)[..., None, None]
    mu = np.eye(3) + (mu_r - 1) * radial[..., :, None] * radial[..., None, :]
    eps = (OUTER / (OUTER - INNER)) ** 2 * np.ones_like(mu_r) * np.eye(3)
    return mw.Medium(points, eps, mu)


def study() -> GapStudy:
    """Total scattering width of each cylinder over that of the bare one."""
    shell = mw.RadialShell(INNER, OUTER, CORE)
    full = shell_scattering(lambda x: mw.transform_medium(shell, x), INNER, OUTER, K0)
    short = shell_scattering(reduced, INNER, OUTER, K0)
    bare = pec_scattering(INNER, K0).width
    model = f"radial equation, {len(full.coefficients)} orders"
    rows = [
        ("bare cylinder", 1.0, Evidence.EXACT, "Bessel series"),
        (
            "virtual core alone",
            pec_scattering(CORE, K0).width / bare,
            Evidence.EXACT,
            "Bessel series",
        ),
        ("full tensors", full.width / bare, Evidence.MODEL, model),
        ("reduced tensors", short.width / bare, Evidence.MODEL, model),
    ]
    return GapStudy(
        "Conducting cylinder in a shell",
        (
            "E along the axis, plane wave across it",
            "lossless materials with one frequency",
            f"outer radius over inner {OUTER / INNER:g}, k0 times outer radius {K0 * OUTER:.4g}",
            f"virtual core {CORE / INNER:g} of the inner radius",
        ),
        tuple(Row(n, FREQUENCY, {"width / bare": v}, e, s) for n, v, e, s in rows),
    )


def main() -> None:
    result = study()
    print(result.table())
    output = Path(__file__).parent / "output"
    output.mkdir(exist_ok=True)
    result.save(output / "cylinder_shell.json")


if __name__ == "__main__":
    main()
