"""Materials from MetaRetrieval as entries of a palette.

A material is a number, a ``metaretrieval.Dispersion`` for the permittivity, or a retrieval. The
value at a frequency comes from MetaRetrieval's own export, so its refusals apply: a frequency
outside the data, an ambiguous branch or an unsupported verdict raises ``ExportRefused``.

Needs ``pip install "metricwave[materials]"``, except for plain numbers.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np


class _Recorder:
    """Stands in for EdgeFEM's parameters and keeps what ``set_region`` writes to them."""

    def __init__(self, frequency: float) -> None:
        self.omega = 2 * np.pi * frequency
        self.eps = self.mu = 1 + 0j

    def set_eps_r_region(self, _tag: int, value: complex) -> None:
        self.eps = value

    def set_mu_r_region(self, _tag: int, value: complex) -> None:
        self.mu = value


def permittivity(
    material: Any, frequency: float, *, force: Collection[str] = (), magnetic: float = 0.05
) -> complex:
    """Relative permittivity of a material at a frequency in hertz.

    A palette has permittivities only, so a material with abs(mu - 1) above ``magnetic`` is refused,
    and a smaller departure gives a warning.
    ``force`` is handed to MetaRetrieval.
    """
    if isinstance(material, (int, float, complex, np.number)):
        return complex(material)
    try:
        from metaretrieval import Dispersion
        from metaretrieval.interop.edgefem import set_region
    except ImportError as error:
        raise ImportError(
            'metaretrieval is needed for this material: pip install "metricwave[materials]"'
        ) from error
    pair = (material, Dispersion()) if isinstance(material, Dispersion) else material
    recorder = _Recorder(frequency)
    set_region(recorder, 0, pair, force=force)
    if abs(recorder.mu - 1) > magnetic:
        raise ValueError(
            f"the material has mu = {recorder.mu:.3g} at {frequency:.6g} Hz, and a palette holds "
            "permittivities only"
        )
    if abs(recorder.mu - 1) > 1e-6:
        warnings.warn(f"mu = {recorder.mu:.4g} is taken as 1 at {frequency:.6g} Hz", stacklevel=2)
    return complex(recorder.eps)


def palette(
    materials: Mapping[str, Any], frequency: float, *, force: Collection[str] = ()
) -> dict[str, complex]:
    """Permittivity of each material at a frequency, for ``quantize``."""
    return {name: permittivity(m, frequency, force=force) for name, m in materials.items()}
