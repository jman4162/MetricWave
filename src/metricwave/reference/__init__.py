"""Answers that need no mesh, to compare devices and solvers with."""

from metricwave.reference.cylinder import Scattering, pec_scattering, shell_scattering
from metricwave.reference.waveguide import GuideResult, check_band, solve_guide

__all__ = [
    "GuideResult",
    "Scattering",
    "check_band",
    "pec_scattering",
    "shell_scattering",
    "solve_guide",
]
