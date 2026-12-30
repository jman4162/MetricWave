"""Save a medium with its sign convention."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import numpy as np

from metricwave.conventions import CONVENTION
from metricwave.media import Medium

SCHEMA = "metricwave.medium/1"


def save_medium(medium: Medium, path: str | PathLike[str]) -> None:
    """Write points in metres and relative tensors to a compressed ``.npz`` file."""
    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError(f"the file name must end in .npz, got {target.name}")
    np.savez_compressed(
        target,
        schema=np.array(SCHEMA),
        convention=np.array(CONVENTION),
        points=medium.points,
        eps=medium.eps,
        mu=medium.mu,
    )


def load_medium(path: str | PathLike[str]) -> Medium:
    """Read a file written by ``save_medium``."""
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"]) if "schema" in data else None
        if schema != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}, got {schema!r}")
        if str(data["convention"]) != CONVENTION:
            raise ValueError(f"the file uses {data['convention']}, not {CONVENTION}")
        return Medium(data["points"], data["eps"], data["mu"])
