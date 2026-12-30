"""The medium that makes a map physical, and what is left of it after simplification.

For x = F(X) with Jacobian A, Maxwell's equations keep their form if

    eps = A eps_virtual A^T / det A,    mu = A mu_virtual A^T / det A.

A device that somebody can build is usually simpler. Simplified devices are written here as
profiles: functions from physical points to a scalar permittivity and permeability.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from metricwave.conventions import ComplexArray, FloatArray
from metricwave.maps import BoolArray, Map, MapError, as_points

AXES = {"x": 0, "y": 1, "z": 2}


class ReductionRefused(ValueError):
    """Dropping part of a tensor would change the fields. ``problems`` maps a name to the reason."""

    def __init__(self, problems: Mapping[str, str]) -> None:
        self.problems = dict(problems)
        super().__init__(
            "; ".join(f"{name}: {why}" for name, why in problems.items())
            + f". To accept this, pass force={tuple(problems)!r}."
        )


@dataclass(frozen=True, eq=False)
class ScalarMedium:
    """Relative permittivity and permeability at points. ``forced`` names what was dropped."""

    points: FloatArray
    eps: ComplexArray
    mu: ComplexArray
    forced: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        shape = self.points.shape[:-1]
        for name in ("eps", "mu"):
            values = np.broadcast_to(np.asarray(getattr(self, name), dtype=np.complex128), shape)
            _refuse_gain(name, values.imag, np.abs(values))
            object.__setattr__(self, name, values.copy())


Profile = Callable[[FloatArray], ScalarMedium]


@dataclass(frozen=True, eq=False)
class Medium:
    """Relative permittivity and permeability tensors at points, in Cartesian components."""

    points: FloatArray
    eps: ComplexArray
    mu: ComplexArray

    def __post_init__(self) -> None:
        shape = (*self.points.shape[:-1], 3, 3)
        for name in ("eps", "mu"):
            value = np.asarray(getattr(self, name), dtype=np.complex128)
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
            # Loss is the anti-Hermitian part: (T - T^H) / 2j must have no positive eigenvalue.
            loss = (value - np.conj(np.swapaxes(value, -1, -2))) / 2j
            _refuse_gain(name, np.linalg.eigvalsh(loss)[..., -1], np.abs(value).max(axis=(-1, -2)))
            object.__setattr__(self, name, value)

    def as_scalar(
        self, e_axis: str = "y", *, tolerance: float = 1e-9, force: Collection[str] = ()
    ) -> ScalarMedium:
        """Reduce to scalars for fields that do not vary along ``e_axis`` and have E along it.

        Such fields see eps along the axis and mu across it. The reduction is exact if neither
        tensor couples the axis to the plane and mu is isotropic in the plane; otherwise it is
        refused. The reasons are ``"coupling"`` and ``"anisotropy"``. If ``"anisotropy"`` is forced,
        mu becomes the root of the determinant of its plane block, which keeps the mean index.
        """
        try:
            axis = AXES[e_axis]
        except KeyError:
            raise ValueError(f"e_axis must be x, y or z, got {e_axis!r}") from None
        plane = [i for i in range(3) if i != axis]
        problems = {}
        coupling = 0.0
        for tensor in (self.eps, self.mu):
            cross = np.abs(np.stack([tensor[..., axis, plane], tensor[..., plane, axis]]))
            size = np.abs(tensor).max(axis=(-1, -2))
            coupling = max(coupling, float((cross.max(axis=(0, -1)) / size).max(initial=0)))
        if coupling > tolerance:
            problems["coupling"] = f"{e_axis} is coupled to the plane by up to {coupling:.2g}"
        block = self.mu[..., plane, :][..., :, plane]
        # Half the trace keeps the sign of an isotropic block; the root of the determinant does not.
        half_trace = (block[..., 0, 0] + block[..., 1, 1]) / 2
        off = np.abs(block - half_trace[..., None, None] * np.eye(2)).max(axis=(-1, -2))
        isotropic = off <= tolerance * np.abs(half_trace)
        mean = np.where(isotropic, half_trace, np.sqrt(np.linalg.det(block)))
        rest = np.abs(block - mean[..., None, None] * np.eye(2)).max(axis=(-1, -2))
        spread = float((rest / np.abs(mean)).max(initial=0))
        if spread > tolerance:
            problems["anisotropy"] = f"mu varies by up to {spread:.2g} of its mean in the plane"
        refused = {name: why for name, why in problems.items() if name not in force}
        if refused:
            raise ReductionRefused(refused)
        return ScalarMedium(self.points, self.eps[..., axis, axis], mean, tuple(sorted(problems)))


def _refuse_gain(name: str, imaginary: FloatArray, size: FloatArray) -> None:
    if not np.all(np.isfinite(size)):
        raise ValueError(f"{name} must be finite")
    if np.any(imaginary > 1e-12 * np.maximum(size, 1e-300)):
        raise ValueError(
            f"{name} has gain: with exp(+jwt) a passive material has Im {name} <= 0. If the values "
            "were written for exp(-iwt), use from_physics_convention"
        )


TensorInput = ArrayLike | Callable[[FloatArray], ArrayLike]


def transform_medium(
    mapping: Map, physical: ArrayLike, eps: TensorInput = 1.0, mu: TensorInput = 1.0
) -> Medium:
    """Tensors of the device at physical points.

    ``eps`` and ``mu`` describe virtual space: a number, a 3x3 tensor, or a function of virtual
    points returning one number or one tensor per point. A map that is not proven one-to-one gives
    a ``MapWarning`` unless ``inspect`` found nothing wrong with it.
    """
    mapping.warn_if_unproven()
    x = as_points(physical)
    X = mapping.inverse(x)
    A = mapping.jacobian(X)
    determinant = np.linalg.det(A)
    if np.any(determinant <= 0):
        raise MapError(f"det A <= 0 at {int(np.sum(determinant <= 0))} points: the map folds there")
    turned = np.swapaxes(A, -1, -2)
    size = determinant[..., None, None]
    return Medium(
        x,
        A @ _tensor(eps, X, "eps") @ turned / size,
        A @ _tensor(mu, X, "mu") @ turned / size,
    )


def _tensor(value: TensorInput, X: FloatArray, name: str) -> ComplexArray:
    shape = X.shape[:-1]
    if callable(value):
        out = np.asarray(value(X), dtype=np.complex128)
        if out.shape == shape:
            return np.asarray(out[..., None, None] * np.eye(3))
        if out.shape == (*shape, 3, 3):
            return out
        raise ValueError(f"the {name} function returned shape {out.shape} for {shape} points")
    out = np.asarray(value, dtype=np.complex128)
    if out.shape == ():
        out = out * np.eye(3)
    if out.shape != (3, 3):
        raise ValueError(f"{name} must be a number, a 3x3 tensor or a function")
    return np.asarray(np.broadcast_to(out, (*shape, 3, 3)))


# --- profiles -------------------------------------------------------------------------------------


def uniform(eps: complex = 1.0, mu: complex = 1.0) -> Profile:
    """The same material everywhere. ``uniform()`` is air."""
    return lambda points: ScalarMedium(
        points, np.asarray(eps, np.complex128), np.asarray(mu, np.complex128)
    )


def scalar_profile(mapping: Map, e_axis: str = "y", *, force: Collection[str] = ()) -> Profile:
    """The device of a map in air as scalars, for E along ``e_axis``. See ``Medium.as_scalar``."""
    return lambda points: transform_medium(mapping, points).as_scalar(e_axis, force=force)


def cut(profile: Profile, z: float) -> Profile:
    """Keep the device for abs(z) <= ``z`` and put air beyond."""

    def trimmed(points: FloatArray) -> ScalarMedium:
        full = profile(points)
        keep = np.abs(points[..., 2]) <= z
        return ScalarMedium(
            points, np.where(keep, full.eps, 1.0), np.where(keep, full.mu, 1.0), full.forced
        )

    return trimmed


def clamp(profile: Profile, minimum: float = 1.0) -> Profile:
    """Raise permittivities below ``minimum`` to it. Loss is kept."""

    def raised(points: FloatArray) -> ScalarMedium:
        full = profile(points)
        eps = np.maximum(full.eps.real, minimum) + 1j * full.eps.imag
        return ScalarMedium(points, eps, full.mu, full.forced)

    return raised


def nearest(
    eps: ComplexArray, palette: ArrayLike
) -> np.ndarray[tuple[int, ...], np.dtype[np.intp]]:
    """Index of the palette entry closest in the real part of eps."""
    options = np.asarray(palette, dtype=np.complex128)
    if options.ndim != 1 or options.size == 0:
        raise ValueError("the palette must be a non-empty list of permittivities")
    return np.asarray(np.abs(eps.real[..., None] - options.real).argmin(axis=-1))


def quantize(profile: Profile, palette: ArrayLike) -> Profile:
    """Replace each permittivity by the palette entry closest in its real part."""
    options = np.asarray(palette, dtype=np.complex128)

    def stepped(points: FloatArray) -> ScalarMedium:
        full = profile(points)
        return ScalarMedium(points, options[nearest(full.eps, options)], full.mu, full.forced)

    return stepped


def pixelate(
    profile: Profile, size: float, contains: Callable[[FloatArray], BoolArray], samples: int = 5
) -> Profile:
    """Average the device over cubes with edge ``size``, centred on the origin's grid.

    ``contains`` tells which physical points belong to the device (a map's ``covers``), so a cube cut by a wall averages
    over the part inside. A point in a cube with no sample inside keeps its own value.
    """
    if not size > 0:
        raise ValueError(f"the cube size must be positive, got {size}")
    ticks = (np.arange(samples) + 0.5) / samples - 0.5
    offsets = size * np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), -1).reshape(-1, 3)

    def blocks(points: FloatArray) -> ScalarMedium:
        flat = points.reshape(-1, 3)
        cells, member = np.unique(np.round(flat / size), axis=0, return_inverse=True)
        member = member.reshape(-1)
        cloud = (cells[:, None, :] * size + offsets).reshape(-1, 3)
        inside = np.asarray(contains(cloud), dtype=np.bool_)
        owner = np.repeat(np.arange(len(cells)), len(offsets))[inside]
        found, own = profile(cloud[inside]), profile(flat)
        count = np.bincount(owner, minlength=len(cells))
        empty = count[member] == 0
        means = []
        for name in ("eps", "mu"):
            values = getattr(found, name)
            total = np.bincount(owner, values.real, len(cells)) + 1j * np.bincount(
                owner, values.imag, len(cells)
            )
            mean = (total / np.maximum(count, 1))[member]
            means.append(np.where(empty, getattr(own, name), mean).reshape(points.shape[:-1]))
        return ScalarMedium(points, means[0], means[1], own.forced)

    return blocks
