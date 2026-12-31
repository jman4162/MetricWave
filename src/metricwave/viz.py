"""Figures: the two spaces, a device, a field, and the gap between devices.

Needs ``pip install "metricwave[viz]"``. Every function draws into axes it is given, or makes a new
figure, and returns the axes. Lengths are shown in millimetres.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from metricwave.conventions import ComplexArray, FloatArray
from metricwave.maps import Conformal2D, Map
from metricwave.media import Profile
from metricwave.study import Evidence, GapStudy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
SERIES = ("#257de0", "#f47230", "#00b894")
BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
SIGNED = ("#1757ac", "#338ced", "#9dc8f7", "#efefef", "#f6a9a9", "#ec4647", "#a32021")


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            'matplotlib is needed for figures: pip install "metricwave[viz]"'
        ) from error
    return plt


def _ramp(colors: tuple[str, ...]) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("metricwave", list(colors))


def _style(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.xaxis.label.set(color=MUTED, fontsize=9)
    ax.yaxis.label.set(color=MUTED, fontsize=9)


def _plane(ax: Axes, title: str) -> None:
    ax.set_aspect("equal")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("x (mm)")
    _style(ax, title)


def section(mapping: Conformal2D, z: float, shape: tuple[int, int] = (61, 601)) -> FloatArray:
    """Physical points on a grid that follows the walls, for abs(virtual z) <= ``z``."""
    x = np.linspace(*mapping.x, shape[0])[:, None]
    return mapping.forward(np.stack(np.broadcast_arrays(x, 0.0, np.linspace(-z, z, shape[1])), -1))


def spaces(
    mapping: Map,
    x: FloatArray,
    z: FloatArray,
    *,
    y: float = 0.0,
    axes: tuple[Axes, Axes] | None = None,
) -> tuple[Axes, Axes]:
    """Grid lines at virtual ``x`` and ``z`` and their images in physical space."""
    if axes is None:
        axes = _pyplot().subplots(2, 1, figsize=(8, 4), sharex=True, layout="constrained")[1]
    virtual, physical = axes
    fine_x, fine_z = np.linspace(x[0], x[-1], 200), np.linspace(z[0], z[-1], 800)
    lines = [np.stack(np.broadcast_arrays(value, y, fine_z), -1) for value in x]
    lines += [np.stack(np.broadcast_arrays(fine_x, y, value), -1) for value in z]
    for index, line in enumerate(lines):
        wall = index in (0, len(x) - 1)
        color, width = (INK, 2.0) if wall else (SERIES[0], 0.8)
        for ax, points in ((virtual, line), (physical, mapping.forward(line))):
            ax.plot(points[:, 2] * 1e3, points[:, 0] * 1e3, color=color, lw=width)
    _plane(virtual, "Virtual space, where the field is known")
    _plane(physical, "Physical space, where the device sits")
    virtual.set_xlabel("")
    return axes


def permittivity(
    mapping: Conformal2D,
    profile: Profile,
    z: float,
    *,
    limits: tuple[float, float] | None = None,
    title: str = "Relative permittivity",
    ax: Axes | None = None,
) -> Axes:
    """Real permittivity of a device over the section for abs(virtual z) <= ``z``."""
    if ax is None:
        ax = _pyplot().subplots(figsize=(8, 2.2), layout="constrained")[1]
    points = section(mapping, z)
    eps = profile(points).eps.real
    low, high = limits or (float(eps.min()), float(eps.max()))
    mesh = ax.pcolormesh(
        points[..., 2] * 1e3,
        points[..., 0] * 1e3,
        eps,
        cmap=_ramp(BLUES),
        vmin=low,
        vmax=high,
        shading="gouraud" if len(np.unique(eps)) > 20 else "nearest",
        rasterized=True,
    )
    bar = ax.figure.colorbar(mesh, ax=ax, pad=0.01, aspect=12)
    bar.set_label("ε", color=MUTED)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_visible(False)
    _plane(ax, title)
    return ax


def electric_field(
    points: FloatArray,
    e: ComplexArray,
    *,
    limit: float = 1.5,
    title: str = "Re E, V/m",
    ax: Axes | None = None,
) -> Axes:
    """Real part of one component of E on a grid from ``section``."""
    if ax is None:
        ax = _pyplot().subplots(figsize=(8, 2.2), layout="constrained")[1]
    mesh = ax.pcolormesh(
        points[..., 2] * 1e3,
        points[..., 0] * 1e3,
        np.ma.masked_invalid(e.real),
        cmap=_ramp(SIGNED),
        vmin=-limit,
        vmax=limit,
        shading="nearest",
        rasterized=True,
    )
    bar = ax.figure.colorbar(mesh, ax=ax, pad=0.01, aspect=12)
    bar.set_label("V/m", color=MUTED)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_visible(False)
    _plane(ax, title)
    return ax


def gap(study: GapStudy, value: str, *, axes: Any = None) -> Any:
    """One value for every device: a panel per frequency, bars per device, a dot if solved.

    Absorbed power of a thousandth or more is written next to |S11|, which loss lowers too.
    """
    rows = [row for row in study.rows if value in row.values]
    if not rows:
        raise ValueError(f"no row of the study has a value named {value!r}")
    frequencies = sorted({row.frequency for row in rows})
    rungs = list(dict.fromkeys(row.rung for row in rows))
    if axes is None:
        size = (3.1 * len(frequencies) + 1.6, 0.55 * len(rungs) + 1.4)
        axes = _pyplot().subplots(
            1, len(frequencies), figsize=size, sharey=True, squeeze=False, layout="constrained"
        )[1][0]
    top = max(row.values[value] for row in rows)
    for ax, f in zip(axes, frequencies, strict=True):
        for place, rung in enumerate(rungs):
            found = {r.evidence: r for r in rows if r.rung == rung and r.frequency == f}
            if not found:
                continue
            solved = found.pop(Evidence.SOLVED, None)
            reference = next(iter(found.values()), None)
            if reference is not None:
                ax.barh(place, reference.values[value], height=0.5, color=SERIES[0], zorder=2)
            if solved is not None:
                look: dict[str, Any] = {"ms": 8, "color": SERIES[1], "mec": SURFACE, "mew": 2}
                ax.plot(solved.values[value], place, "o", zorder=3, clip_on=False, **look)
            best = solved or reference
            assert best is not None
            label = f"{best.values[value]:.3f}"
            absorbed = best.values.get("absorbed", 0.0)
            if value == "|S11|" and absorbed >= 1e-3:
                label += f"\n{absorbed:.1%} absorbed"
            right = max(r.values[value] for r in (reference, solved) if r is not None)
            ax.text(right + 0.05 * top, place, label, va="center", fontsize=8, color=INK)
        ax.set_xlim(0, 1.35 * top)
        ax.set_xlabel(value)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        _style(ax, f"{f / 1e9:g} GHz")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    axes[0].set_yticks(range(len(rungs)), rungs, color=INK)
    axes[0].set_ylim(len(rungs) - 0.5, -0.5)
    _evidence_legend(axes[0].figure, {row.evidence for row in rows})
    return axes


def _evidence_legend(figure: Any, kinds: set[Evidence]) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles: list[Any] = []
    labels = []
    if bars := [str(kind) for kind in (Evidence.EXACT, Evidence.MODEL) if kind in kinds]:
        handles.append(Patch(color=SERIES[0]))
        labels.append(" or ".join(bars))
    if Evidence.SOLVED in kinds:
        look: dict[str, Any] = {"ms": 8, "color": SERIES[1], "mec": SURFACE, "mew": 2}
        handles.append(Line2D([], [], marker="o", ls="", **look))
        labels.append("solved by a field solver" + (" (number shown)" if bars else ""))
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=2,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
    )
