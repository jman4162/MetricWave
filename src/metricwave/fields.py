"""Reference fields, their transport by a map, and a check against Maxwell's equations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from metricwave.conventions import EPS0, ETA0, MU0, ComplexArray, FloatArray, wavenumber
from metricwave.maps import Map, as_points
from metricwave.media import Medium


@dataclass(frozen=True, eq=False)
class Field:
    """E in V/m and H in A/m at points, as peak phasors.

    ``label`` says where the values come from: an exact reference, the image of one under a map, or
    a solver. A mapped field is what an ideal device would show. It is not a solution for any
    device that was simplified.
    """

    points: FloatArray
    e: ComplexArray
    h: ComplexArray
    frequency: float
    label: str


FieldFunction = Callable[[FloatArray], Field]


def plane_wave(
    frequency: float, direction: ArrayLike = (0, 0, 1), polarization: ArrayLike = (0, 1, 0)
) -> FieldFunction:
    """Plane wave of 1 V/m in air, travelling along ``direction``."""
    k = np.asarray(direction, dtype=np.float64)
    e0 = np.asarray(polarization, dtype=np.complex128)
    if not np.linalg.norm(k) > 0:
        raise ValueError("the direction must not be zero")
    if not np.linalg.norm(e0) > 0:
        raise ValueError("the polarization must not be zero")
    k = k / np.linalg.norm(k)
    e0 = e0 / np.linalg.norm(e0)
    if abs(np.dot(k, e0)) > 1e-9:
        raise ValueError("the polarization must be perpendicular to the direction")
    h0 = np.cross(k, e0) / ETA0

    def field(points: FloatArray) -> Field:
        X = as_points(points)
        phase = np.exp(-1j * wavenumber(frequency) * (X @ k))[..., None]
        return Field(X, phase * e0, phase * h0, frequency, "exact plane wave")

    return field


def te10(frequency: float, width: float) -> FieldFunction:
    """TE10 mode of an empty guide of ``width`` along x, travelling along +z, E along y."""
    kx = np.pi / width
    if not wavenumber(frequency) > kx:
        raise ValueError(f"{frequency:.6g} Hz is below the TE10 cutoff of the guide")
    beta = np.sqrt(wavenumber(frequency) ** 2 - kx**2)

    def field(points: FloatArray) -> Field:
        X = as_points(points)
        phase = np.exp(-1j * beta * X[..., 2])
        ey = np.sin(kx * X[..., 0]) * phase
        zero = np.zeros_like(ey)
        # H = j curl E / (w mu0), with curl(y Ey) = (-dEy/dz, 0, dEy/dx)
        scale = 1j / (2 * np.pi * frequency * MU0)
        h = scale * np.stack([1j * beta * ey, zero, kx * np.cos(kx * X[..., 0]) * phase], -1)
        return Field(X, np.stack([zero, ey, zero], -1), h, frequency, "exact TE10 mode")

    return field


def transport(mapping: Map, reference: FieldFunction) -> FieldFunction:
    """Carry a virtual field into physical space: E = A^-T E_virtual, and the same for H."""
    mapping.warn_if_unproven()

    def field(points: FloatArray) -> Field:
        x = as_points(points)
        X = mapping.inverse(x)
        seen = reference(X)
        turned = np.swapaxes(mapping.jacobian(X), -1, -2)
        both = np.linalg.solve(turned, np.stack([seen.e, seen.h], axis=-1))
        return Field(x, both[..., 0], both[..., 1], seen.frequency, f"mapped from {seen.label}")

    return field


def poynting(field: Field) -> FloatArray:
    """Time-average power flow in W/m^2."""
    return np.asarray(0.5 * np.cross(field.e, np.conj(field.h)).real)


def maxwell_residual(
    field: FieldFunction,
    medium: Callable[[FloatArray], Medium],
    points: ArrayLike,
    step: float,
) -> tuple[float, float]:
    """Relative error of the two curl equations at points, by fourth-order differences.

    Checks curl E = -jw mu H and curl H = jw eps E, so it knows nothing about how the field or the
    medium was found. ``step`` in metres should be a few hundredths of the finest feature.
    """
    x = as_points(points)
    here, tensors = field(x), medium(x)
    omega = 2 * np.pi * here.frequency
    curls = []
    for name in ("e", "h"):
        gradient = []
        for j in range(3):
            d = np.zeros(3)
            d[j] = step
            f1, b1, f2, b2 = (getattr(field(x + s * d), name) for s in (1, -1, 2, -2))
            gradient.append((8 * (f1 - b1) - (f2 - b2)) / (12 * step))
        g = np.stack(gradient, axis=-1)  # g[..., i, j] = d component i / d x_j
        curls.append(
            np.stack(
                [
                    g[..., 2, 1] - g[..., 1, 2],
                    g[..., 0, 2] - g[..., 2, 0],
                    g[..., 1, 0] - g[..., 0, 1],
                ],
                -1,
            )
        )
    right = (
        -1j * omega * MU0 * np.einsum("...ij,...j->...i", tensors.mu, here.h),
        1j * omega * EPS0 * np.einsum("...ij,...j->...i", tensors.eps, here.e),
    )
    errors = [
        float(np.linalg.norm(curl - want) / np.linalg.norm(want))
        for curl, want in zip(curls, right, strict=True)
    ]
    return errors[0], errors[1]
