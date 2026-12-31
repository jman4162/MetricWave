"""Hide a bump in a WR-90 waveguide, then see what is left with materials one can buy.

    python examples/waveguide_bump.py              # coupled modes, a few seconds
    python examples/waveguide_bump.py --edgefem    # and EdgeFEM, about half a minute

Writes a study file, a table and figures to ``examples/output/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import metricwave as mw
from metricwave.study import GapStudy, guide_study

A = 22.86e-3  # WR-90
BUMP = mw.WaveguideBump(A, height=0.3)
FREQUENCIES = (8.5e9, 10e9, 12e9)
PORT, CUT = 4 * A, 3.5 * A

# Process permittivity and typical loss tangent at 10 GHz, read on 2026-12-30 from
# https://rogerscorp.com/advanced-electronics-solutions/rt-duroid-laminates (5880LZ, 5880, 6002)
# https://rogerscorp.com/advanced-electronics-solutions/ro3000-series-laminates/ro3035-laminates
LAMINATES = {
    "air": 1.0 + 0j,
    "RT/duroid 5880LZ": 2.00 * (1 - 0.0021j),
    "RT/duroid 5880": 2.20 * (1 - 0.0009j),
    "RT/duroid 6002": 2.94 * (1 - 0.0012j),
    "RO3035": 3.50 * (1 - 0.0015j),
}


def devices() -> dict[str, mw.Profile]:
    """The bump without a device, the device of the map, and two ways to round it."""
    ideal = mw.scalar_profile(BUMP, e_axis="y")
    highest = float(1 / np.abs(BUMP.derivative([0, 0, 0])) ** 2)
    return {
        "bare bump": mw.uniform(),
        "graded device": mw.cut(ideal, CUT),
        "8 equal levels": mw.cut(mw.quantize(ideal, np.linspace(1, highest, 8)), CUT),
        "stock laminates": mw.cut(mw.quantize(ideal, list(LAMINATES.values())), CUT),
    }


def study(size: float | None = None) -> GapStudy:
    """Solve all devices, in EdgeFEM too if an element size in metres is given."""
    mesh = None
    if size is not None:
        from metricwave.interop.edgefem import GuideMesh

        mesh = GuideMesh.build(BUMP, PORT, size)
    return guide_study(BUMP, devices(), FREQUENCIES, PORT, mesh=mesh)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--edgefem", action="store_true", help="solve every device in EdgeFEM too")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)

    points = BUMP.forward(
        np.stack(np.meshgrid(np.linspace(0, A, 9), 0, np.linspace(-3 * A, 3 * A, 41)), -1).reshape(
            -1, 3
        )
    )
    report = mw.inspect(BUMP, BUMP.inverse(points))
    print(f"one-to-one: {report.status} ({report.reason})")

    result = study(1.4e-3 if options.edgefem else None)
    result.save(options.output / "waveguide_bump.json")
    print(result.table())

    import matplotlib as mpl

    mpl.use("Agg")
    from metricwave import viz

    top = viz.spaces(BUMP, np.linspace(0, A, 9), np.linspace(-3 * A, 3 * A, 49))
    top[0].figure.savefig(options.output / "spaces.png", dpi=160)
    import matplotlib.pyplot as plt

    names = ("graded device", "8 equal levels", "stock laminates")
    figure, axes = plt.subplots(3, 1, figsize=(8, 5.4), sharex=True, layout="constrained")
    for ax, name in zip(axes, names, strict=True):
        viz.permittivity(BUMP, devices()[name], 3 * A, limits=(1, 3.6), title=name, ax=ax)
    for ax in axes[:-1]:
        ax.set_xlabel("")
    figure.savefig(options.output / "devices.png", dpi=160)
    viz.gap(result, "|S11|")[0].figure.savefig(options.output / "gap.png", dpi=160)
    print(f"wrote {options.output}")


if __name__ == "__main__":
    main()
