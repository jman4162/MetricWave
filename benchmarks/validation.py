"""Measure every accuracy bar and write docs/validation.md.

    python benchmarks/validation.py

Solves the guide in EdgeFEM on three meshes, four jobs at a time; allow a minute or two.
The bars were set before EdgeFEM was run on the devices. A bar that is missed is written as "no".
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import cylinder_shell
import numpy as np
import waveguide_bump as example
from waveguide_bump import BUMP, FREQUENCIES, PORT, A

import metricwave as mw
from metricwave.reference import pec_scattering, shell_scattering, solve_guide

SIZES = (2.0e-3, 1.4e-3, 1.0e-3)
RNG = np.random.default_rng(7)


@dataclass(frozen=True)
class Bar:
    """One check: what was asked, what came out, and whether it was met."""

    check: str
    bar: str
    result: str
    met: bool


def _solve(job: tuple[float, float]) -> tuple[int, dict[str, tuple[complex, complex]]]:
    """All devices on the mesh of one size at one frequency."""
    from metricwave.interop.edgefem import GuideMesh

    size, frequency = job
    mesh = GuideMesh.build(BUMP, PORT, size)
    found = {name: mesh.solve(p, frequency) for name, p in example.devices().items()}
    return len(mesh.tets), {name: (r.s11, r.s21) for name, r in found.items()}


def _phase(s21: complex, frequency: float, extra: float) -> float:
    """Phase of S21 in degrees from that of a straight guide longer by ``extra``."""
    beta = np.sqrt(mw.wavenumber(frequency) ** 2 - (np.pi / A) ** 2)
    return float(np.angle(s21 * np.exp(1j * beta * (2 * PORT + extra)), deg=True))


def _wavy(X: np.ndarray) -> np.ndarray:
    k = 2 * np.pi / 0.09
    a, b, c = X[..., 0], X[..., 1], X[..., 2]
    bend = [np.sin(k * b) * np.cos(k * c), np.sin(k * c + 0.3), np.cos(k * a) * np.sin(k * b)]
    return X + 3.6e-3 * np.stack(bend, -1)


def theory() -> list[Bar]:
    """Checks that need no other package."""
    out = []
    points = RNG.uniform(-0.03, 0.03, (200, 3)) + np.array([0, 0, 0.1])
    turn = mw.Affine([[0, -1.1, 0], [1, 0, 0.2], [0, 0, 1]], [0.1, 0, 0])
    shell = mw.RadialShell(0.05, 0.1, 0.01)
    away = points + np.array([0.05, 0.03, 0])
    worst = max(
        float(np.abs(m.inverse(m.forward(away)) - away).max() / np.ptp(away))
        for m in (turn, shell, mw.Compose(turn, shell))
    )
    out.append(
        Bar("Inverse of affine, shell and composed maps", "1e-10", f"{worst:.0e}", worst < 1e-10)
    )

    warp = mw.CallableMap(_wavy, step=1e-4)
    assert mw.inspect(warp, points).usable
    wave = mw.plane_wave(10e9, [1, 2, 3], [2, -1, 0])
    wrong = mw.CallableMap(_wavy, jacobian=lambda X: np.swapaxes(warp.jacobian(X), -1, -2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", mw.MapWarning)  # one of the two is wrong on purpose
        right, broken = (
            max(
                mw.maxwell_residual(
                    mw.transport(warp, wave), lambda x, m=m: mw.transform_medium(m, x), points, 7e-5
                )
            )
            for m in (warp, wrong)
        )
    out.append(
        Bar(
            "Maxwell residual of a plane wave carried through a smooth 3-D map",
            "< 1e-5",
            f"{right:.0e}",
            right < 1e-5,
        )
    )
    out.append(
        Bar(
            "The same with the Jacobian transposed (must fail)",
            "> 1e-2",
            f"{broken:.2f}",
            broken > 1e-2,
        )
    )

    inner, outer, k0 = cylinder_shell.INNER, cylinder_shell.OUTER, cylinder_shell.K0
    errors = []
    for ratio in (0.3, 0.1, 0.03, 0.01):
        small = mw.RadialShell(inner, outer, ratio * inner)
        found = shell_scattering(lambda x, m=small: mw.transform_medium(m, x), inner, outer, k0)
        errors.append(abs(found.width / pec_scattering(ratio * inner, k0).width - 1))
    out.append(
        Bar(
            "Shell in the radial equation against the Bessel series of its virtual core, core over inner radius 0.3 to 0.01",
            "1e-6 relative",
            f"{max(errors):.0e}",
            max(errors) < 1e-6,
        )
    )

    def level(f: float, **options: float) -> float:
        return 20 * np.log10(abs(solve_guide(BUMP, mw.uniform(), f, PORT, **options).s11))

    change = max(
        abs(level(f, **finer) - level(f))
        for f in FREQUENCIES
        for finer in ({"per_width": 700, "modes": 12}, {"reach": 8.0})
    )
    out.append(
        Bar(
            "Coupled modes, bare bump: finer steps and more modes, or a longer model",
            "0.05 dB",
            f"{change:.3f} dB",
            change < 0.05,
        )
    )
    return out


def edgefem() -> tuple[list[Bar], str]:
    """EdgeFEM on three meshes, judged on the finest."""
    # The finest mesh first, so that the longest jobs overlap.
    jobs = [(size, f) for size in SIZES[::-1] for f in FREQUENCIES]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        solved = dict(zip(jobs, pool.map(_solve, jobs), strict=True))
    meshes = [
        (
            solved[size, FREQUENCIES[0]][0],
            {name: [solved[size, f][1][name] for f in FREQUENCIES] for name in example.devices()},
        )
        for size in SIZES
    ]
    model = {
        name: [solve_guide(BUMP, p, f, PORT) for f in FREQUENCIES]
        for name, p in example.devices().items()
    }
    fine = {name: np.abs([s[0] for s in found]) for name, found in meshes[-1][1].items()}
    want = {name: np.array([abs(r.s11) for r in found]) for name, found in model.items()}

    def gap(name: str, count: int) -> float:
        return float(np.abs(fine[name] - want[name])[:count].max())

    bars = [
        Bar(
            "Bare bump at 8.5, 10 and 12 GHz, difference in \\|S11\\| from coupled modes",
            "0.02",
            f"{gap('bare bump', 3):.4f}",
            gap("bare bump", 3) <= 0.02,
        ),
        Bar(
            "Graded device at all three, \\|S11\\|",
            "0.03",
            f"{fine['graded device'].max():.4f}",
            fine["graded device"].max() <= 0.03,
        ),
        Bar(
            "8 equal levels at 8.5 and 10 GHz, difference in \\|S11\\|",
            "0.03",
            f"{gap('8 equal levels', 2):.4f}",
            gap("8 equal levels", 2) <= 0.03,
        ),
        Bar(
            "Stock laminates at 8.5 and 10 GHz, difference in \\|S11\\|",
            "0.03",
            f"{gap('stock laminates', 2):.4f}",
            gap("stock laminates", 2) <= 0.03,
        ),
    ]
    phases = np.array(
        [
            [
                _phase(found["graded device"][i][1], f, BUMP.added_length)
                for i, f in enumerate(FREQUENCIES)
            ]
            for _, found in meshes
        ]
    )
    squares = np.array(SIZES) ** 2
    limit = np.polyfit(squares, phases, 1)[1]
    last_two = np.polyfit(squares[1:], phases[1:], 1)[1]
    bars.append(
        Bar(
            "Graded device, phase of S21 from that of the longer straight guide, extrapolated to zero element size over the three meshes",
            "3°",
            f"{np.abs(limit).max():.2f}°",
            np.abs(limit).max() <= 3,
        )
    )
    lines = [
        "| Device | GHz | Coupled modes | "
        + " | ".join(f"{s * 1e3:g} mm" for s in SIZES)
        + f" | Absorbed, {SIZES[-1] * 1e3:g} mm |",
        "|---|---|---|" + "---|" * (len(SIZES) + 1),
    ]
    for name in want:
        for i, f in enumerate(FREQUENCIES):
            cells = " | ".join(f"{abs(found[name][i][0]):.4f}" for _, found in meshes)
            s11, s21 = meshes[-1][1][name][i]
            absorbed = 1 - abs(s11) ** 2 - abs(s21) ** 2
            lines.append(
                f"| {name} | {f / 1e9:g} | {want[name][i]:.4f} | {cells} | {absorbed:.4f} |"
            )
    counts = ", ".join(f"{count:,}" for count, _ in meshes)
    lines += [
        "",
        f"Tetrahedra: {counts}. Elements shrink with the ideal index.",
        "",
        "Phase of S21 of the graded device, in degrees, from that of a straight guide longer by 2A:",
        "",
        "| GHz | "
        + " | ".join(f"{s * 1e3:g} mm" for s in SIZES)
        + " | All three, extrapolated | Finest two, extrapolated | Coupled modes |",
        "|---|" + "---|" * (len(SIZES) + 3),
    ]
    for i, f in enumerate(FREQUENCIES):
        cells = " | ".join(f"{row[i]:.2f}" for row in phases)
        exact = _phase(model["graded device"][i].s21, f, BUMP.added_length)
        lines.append(
            f"| {f / 1e9:g} | {cells} | {limit[i]:.2f} | {last_two[i]:.2f} | {exact:.2f} |"
        )
    lines += [
        "",
        f"The phase bar was set for three meshes. The finest two alone give {np.abs(last_two).max():.2f}°, "
        + "so take the phase as checked to a few degrees and no better.",
    ]
    return bars, "\n".join(lines)


INTRODUCTION = """# Validation

Written by `python benchmarks/validation.py`. Do not edit the numbers by hand.

The bars were set before EdgeFEM was run on any device. The coupled-mode values were fixed before the
EdgeFEM runs they are compared with, and are pinned in `tests/test_waveguide.py`.

"""

LIMITS = """
## What this does and does not show

- EdgeFEM was given the metal walls and one permittivity per tetrahedron. It was not told the map.
  Its element size does follow the ideal index, which affects accuracy and not the answer.
- The coupled-mode solver uses the map for the shape of the guide, so for the graded device it is a
  weaker check than EdgeFEM. For the other devices it is a separate method.
- EdgeFEM uses first-order elements, so the phase of a guide eight widths long converges slowly.
  \\|S11\\| is much less affected. Another set of meshes of the same three sizes gave 3.57° from the
  finest two alone, so part of the phase error is the luck of the mesh.
- Where the material has steps, the coupled-mode \\|S11\\| moves by about 0.001 with the position of its
  grid.
- The device ends at 3.5 widths from the middle. That costs about 0.75° of the phase of the map,
  which the coupled modes show.
- At 12 GHz the reflections of the bare bump and of the 8 levels are too small to rank devices by, so
  only 8.5 and 10 GHz are judged.
- The cylinder is checked against theory only. No field solver in the stack takes tensors yet.
- Nothing here was built or measured.
"""


def table(bars: list[Bar]) -> str:
    """Markdown table of bars."""
    lines = ["| Check | Bar | Result | Met |", "|---|---|---|---|"]
    lines += [
        f"| {b.check} | {b.bar} | {b.result} | {'yes' if b.met else '**no**'} |" for b in bars
    ]
    return "\n".join(lines)


def main() -> None:
    """Run everything and write the page."""
    first = theory()
    second, details = edgefem()
    page = (
        f"{INTRODUCTION}## Theory and references\n\n{table(first)}\n\n"
        f"## EdgeFEM\n\nJudged on the finest mesh.\n\n{table(second)}\n\n"
        f"### \\|S11\\| on each mesh\n\n{details}\n{LIMITS}"
    )
    target = Path(__file__).parents[1] / "docs" / "validation.md"
    target.write_text(page, encoding="utf-8")
    print(page)
    if missed := [b.check for b in first + second if not b.met]:
        raise SystemExit(f"missed: {missed}")


if __name__ == "__main__":
    main()
