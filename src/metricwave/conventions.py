"""Signs, units and constants.

Fields vary as exp(+jωt), so a wave travels as exp(-jkr) and a lossy material has Im ε ≤ 0 and
Im μ ≤ 0. Units are SI, frequencies are in hertz, phasors are peak values. Points and vectors are
Cartesian, with the three components on the last axis. The rest of the antenna stack (EdgeFEM,
EdgeCEM, MetaRetrieval, metasurface-py) uses the same signs. Most papers on transformation optics
use exp(-iωt); pass their materials and fields through ``from_physics_convention``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
EPS0 = 1 / (MU0 * C0**2)
ETA0 = MU0 * C0
CONVENTION = "exp(+jwt)"


def wavenumber(frequency: float) -> float:
    """Free-space wavenumber in rad/m at a frequency in hertz."""
    return float(2 * np.pi * frequency / C0)


def from_physics_convention(values: ArrayLike) -> ComplexArray:
    """Convert materials or phasors written for exp(-iωt)."""
    return np.asarray(np.conj(np.asarray(values, dtype=np.complex128)))
