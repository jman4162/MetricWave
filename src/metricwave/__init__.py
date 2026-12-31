"""Transformation electromagnetics: maps, material targets, and the gap to what can be built."""

from metricwave import conventions
from metricwave.conventions import from_physics_convention, wavenumber
from metricwave.fields import Field, maxwell_residual, plane_wave, poynting, te10, transport
from metricwave.inspection import MapReport, inspect
from metricwave.maps import (
    Affine,
    CallableMap,
    Compose,
    Conformal2D,
    Map,
    MapError,
    MapWarning,
    OneToOne,
    OutsideDomain,
    RadialShell,
    WaveguideBump,
)
from metricwave.media import (
    Medium,
    Profile,
    ReductionRefused,
    ScalarMedium,
    clamp,
    cut,
    pixelate,
    quantize,
    scalar_profile,
    transform_medium,
    uniform,
)

__version__ = "0.1.0"

__all__ = [
    "Affine",
    "CallableMap",
    "Compose",
    "Conformal2D",
    "Field",
    "Map",
    "MapError",
    "MapReport",
    "MapWarning",
    "Medium",
    "OneToOne",
    "OutsideDomain",
    "Profile",
    "RadialShell",
    "ReductionRefused",
    "ScalarMedium",
    "WaveguideBump",
    "clamp",
    "conventions",
    "cut",
    "from_physics_convention",
    "inspect",
    "maxwell_residual",
    "pixelate",
    "plane_wave",
    "poynting",
    "quantize",
    "scalar_profile",
    "te10",
    "transform_medium",
    "transport",
    "uniform",
    "wavenumber",
]
