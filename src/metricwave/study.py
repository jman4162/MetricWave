"""Compare a device with its simplifications, and say how each number was obtained."""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from metricwave.maps import WaveguideBump
from metricwave.media import Profile
from metricwave.reference.waveguide import GuideResult, solve_guide

if TYPE_CHECKING:
    from metricwave.interop.edgefem import GuideMesh

SCHEMA = "metricwave.study/1"


class Evidence(StrEnum):
    """How a number was obtained."""

    EXACT = "exact"
    """Closed form or series for the case itself."""
    MODEL = "model"
    """Solved here, with the geometry or the symmetry of the map built in."""
    SOLVED = "solved"
    """A field solver that was given the shape and the materials, and not the map."""


@dataclass(frozen=True)
class Row:
    """One device at one frequency. ``values`` are real numbers by name."""

    rung: str
    frequency: float
    values: Mapping[str, float]
    evidence: Evidence
    source: str
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", Evidence(self.evidence))
        object.__setattr__(self, "values", {k: float(v) for k, v in self.values.items()})
        if not np.all(np.isfinite(list(self.values.values()))):
            raise ValueError(f"{self.rung}: values must be finite")
        if "|S11|" in self.values and "absorbed" not in self.values:
            raise ValueError(
                f"{self.rung}: give the absorbed power with |S11|, since loss lowers it too"
            )

    @classmethod
    def from_guide(cls, rung: str, result: GuideResult, evidence: Evidence, notes: str = "") -> Row:
        """Reflection, transmission and absorbed power of a guide."""
        values = {
            "|S11|": abs(result.s11),
            "|S21|": abs(result.s21),
            "absorbed": result.absorbed,
        }
        return cls(rung, result.frequency, values, evidence, result.source, notes)


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("metricwave", "numpy", "scipy", "edgefem", "gmsh", "metaretrieval"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


@dataclass(frozen=True)
class GapStudy:
    """Rows from the wanted behaviour down to the solved device, with what was assumed."""

    title: str
    assumptions: tuple[str, ...]
    rows: tuple[Row, ...]
    versions: Mapping[str, str] = field(default_factory=_versions)

    def select(self, **wanted: Any) -> tuple[Row, ...]:
        """Rows whose attributes equal the given ones."""
        return tuple(r for r in self.rows if all(getattr(r, k) == v for k, v in wanted.items()))

    def table(self) -> str:
        """Markdown table with one line per row."""
        names = list(dict.fromkeys(name for row in self.rows for name in row.values))
        shown = " | ".join(name.replace("|", r"\|") for name in names)
        lines = [
            f"| Device | GHz | {shown} | Evidence | Source |",
            "|---|---|" + "---|" * (len(names) + 2),
        ]
        for row in self.rows:
            # Adding zero turns a rounded -0.0 into 0.0
            numbers = [
                f"{round(row.values[n], 4) + 0.0:.4f}" if n in row.values else "" for n in names
            ]
            lines.append(
                f"| {row.rung} | {row.frequency / 1e9:g} | {' | '.join(numbers)} "
                f"| {row.evidence} | {row.source} |"
            )
        return "\n".join(lines)

    def save(self, path: str | PathLike[str]) -> None:
        """Write a ``metricwave.study/1`` JSON file."""
        body = {"schema": SCHEMA} | asdict(self)
        text = json.dumps(body, indent=2, allow_nan=False, ensure_ascii=False)
        Path(path).write_text(text + "\n", encoding="utf-8")


def load_study(path: str | PathLike[str]) -> GapStudy:
    """Read a file written by ``GapStudy.save``."""
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if body.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}, got {body.get('schema')!r}")
    return GapStudy(
        body["title"],
        tuple(body["assumptions"]),
        tuple(Row(**row) for row in body["rows"]),
        body["versions"],
    )


def guide_study(
    bump: WaveguideBump,
    devices: Mapping[str, Profile],
    frequencies: Sequence[float],
    half_length: float,
    *,
    mesh: GuideMesh | None = None,
    title: str = "Waveguide with a bump",
) -> GapStudy:
    """Solve every device at every frequency by coupled modes and, given a mesh, in EdgeFEM."""
    rows = []
    for name, profile in devices.items():
        for f in frequencies:
            model = solve_guide(bump, profile, f, half_length)
            rows.append(Row.from_guide(name, model, Evidence.MODEL))
            if mesh is not None:
                rows.append(Row.from_guide(name, mesh.solve(profile, f), Evidence.SOLVED))
    a = bump.width
    assumptions = (
        "TE10 mode, E along the axis on which nothing varies",
        "lossless walls",
        f"width {a * 1e3:g} mm, bump {bump.bump_height / a:.2g} of the width",
        f"ports at z = {-half_length * 1e3:.4g} and {half_length * 1e3:.4g} mm",
        "permittivity the same at every frequency",
        "map {}: {}".format(*bump.one_to_one()),
        f"the map adds {bump.added_length * 1e3:.4g} mm of guide to the phase of S21",
    )
    return GapStudy(title, assumptions, tuple(rows))
