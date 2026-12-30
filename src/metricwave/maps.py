"""Maps from virtual space to physical space.

A map takes a point X of virtual space, where the wanted field is known, to a point x of physical
space, where the device sits. ``jacobian`` is A with A[i, j] = dx_i/dX_j. Every map refuses points
outside its domain, and a map known to fold or to have a singular point cannot be built.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from metricwave.conventions import ComplexArray, FloatArray

BoolArray = NDArray[np.bool_]
PointFunction = Callable[[FloatArray], FloatArray]


class MapError(ValueError):
    """The map folds, is singular, or could not be inverted."""


class OutsideDomain(MapError):
    """A point lies where the map is not defined."""


class MapWarning(UserWarning):
    """A map is used that is neither proven one-to-one nor inspected."""


class OneToOne(StrEnum):
    """What is known about whether two virtual points can share a physical point."""

    PROVEN = "proven"
    NOT_PROVEN = "not proven"
    FOLDED = "folded"


def as_points(points: ArrayLike) -> FloatArray:
    """Points as a float array with three components on the last axis."""
    out = np.asarray(points, dtype=np.float64)
    if out.ndim == 0 or out.shape[-1] != 3:
        raise ValueError(f"points need three components on the last axis, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("points must be finite")
    return out


class Map(ABC):
    """A smooth map x = F(X). Subclasses fill in the underscored methods."""

    # Set once the map was inspected without findings, or a warning was given.
    _settled: bool = False

    def warn_if_unproven(self) -> None:
        """Warn once per map if nothing shows that it is one-to-one."""
        if self._settled:
            return
        self._settled = True
        status, reason = self.one_to_one()
        if status is not OneToOne.PROVEN:
            warnings.warn(
                f"the map is {status} to be one-to-one: {reason}. Run inspect() on points that "
                "fill the device",
                MapWarning,
                stacklevel=3,
            )

    def forward(self, virtual: ArrayLike) -> FloatArray:
        """Physical points of virtual points."""
        return self._forward(self._inside(as_points(virtual)))

    def inverse(self, physical: ArrayLike) -> FloatArray:
        """Virtual points of physical points."""
        x = as_points(physical)
        return self._inside(self._inverse(x), shown=x)

    def jacobian(self, virtual: ArrayLike) -> FloatArray:
        """A[..., i, j] = dx_i/dX_j at virtual points."""
        return self._jacobian(self._inside(as_points(virtual)))

    def contains(self, virtual: ArrayLike) -> BoolArray:
        """Whether virtual points lie in the domain."""
        return self._contains(as_points(virtual))

    def covers(self, physical: ArrayLike) -> BoolArray:
        """Whether physical points have a virtual point, that is, lie in the device or around it."""
        x = as_points(physical)
        return self._covers(x.reshape(-1, 3)).reshape(x.shape[:-1])

    @abstractmethod
    def one_to_one(self) -> tuple[OneToOne, str]:
        """What is known about injectivity, and why."""

    @abstractmethod
    def _forward(self, X: FloatArray) -> FloatArray: ...

    @abstractmethod
    def _inverse(self, x: FloatArray) -> FloatArray: ...

    @abstractmethod
    def _jacobian(self, X: FloatArray) -> FloatArray: ...

    def _contains(self, X: FloatArray) -> BoolArray:
        return np.ones(X.shape[:-1], dtype=np.bool_)

    def _covers(self, x: FloatArray) -> BoolArray:
        out = np.ones(len(x), dtype=np.bool_)
        for i, point in enumerate(x):
            try:
                self.inverse(point)
            except MapError:
                out[i] = False
        return out

    def _inside(self, X: FloatArray, shown: FloatArray | None = None) -> FloatArray:
        bad = ~self._contains(X)
        if np.any(bad):
            where = (X if shown is None else shown)[bad][0]
            raise OutsideDomain(
                f"{int(np.sum(bad))} of {bad.size} points are outside the map's domain, "
                f"the first at {np.array2string(where, precision=6)} m"
            )
        return X


class Affine(Map):
    """x = M X + offset."""

    def __init__(self, matrix: ArrayLike, offset: ArrayLike = 0.0) -> None:
        self.matrix = np.array(matrix, dtype=np.float64)
        self.offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), (3,)).copy()
        if self.matrix.shape != (3, 3):
            raise ValueError(f"the matrix must be 3x3, got shape {self.matrix.shape}")
        size = float(np.prod(np.linalg.norm(self.matrix, axis=0)))
        determinant = float(np.linalg.det(self.matrix))
        if not determinant > 1e-12 * size:
            raise MapError(f"det = {determinant:.3g}: the map is singular or mirrors space")

    def one_to_one(self) -> tuple[OneToOne, str]:
        """Proven: the determinant is positive and constant."""
        return OneToOne.PROVEN, "affine with a positive determinant"

    def _forward(self, X: FloatArray) -> FloatArray:
        return np.asarray(X @ self.matrix.T + self.offset)

    def _inverse(self, x: FloatArray) -> FloatArray:
        return np.asarray((x - self.offset) @ np.linalg.inv(self.matrix).T)

    def _jacobian(self, X: FloatArray) -> FloatArray:
        return np.broadcast_to(self.matrix, (*X.shape[:-1], 3, 3)).copy()


class Compose(Map):
    """x = outer(inner(X))."""

    def __init__(self, outer: Map, inner: Map) -> None:
        self.outer, self.inner = outer, inner

    def one_to_one(self) -> tuple[OneToOne, str]:
        """The weaker status of the two maps."""
        order = [OneToOne.FOLDED, OneToOne.NOT_PROVEN, OneToOne.PROVEN]
        parts = [self.inner.one_to_one(), self.outer.one_to_one()]
        status = min((p[0] for p in parts), key=order.index)
        return status, "; then ".join(p[1] for p in parts)

    def _contains(self, X: FloatArray) -> BoolArray:
        inside = np.array(self.inner._contains(X))
        inside[inside] = self.outer._contains(self.inner._forward(X[inside]))
        return inside

    def _forward(self, X: FloatArray) -> FloatArray:
        return self.outer._forward(self.inner._forward(X))

    def _inverse(self, x: FloatArray) -> FloatArray:
        return self.inner.inverse(self.outer.inverse(x))

    def _jacobian(self, X: FloatArray) -> FloatArray:
        return np.asarray(self.outer._jacobian(self.inner._forward(X)) @ self.inner._jacobian(X))


class RadialShell(Map):
    """Cylindrical shell about z that shrinks what an observer sees of its core.

    Virtual radii from ``core`` to ``outer`` fill the physical shell from ``inner`` to ``outer``
    linearly; space beyond the shell is untouched. A core of radius zero is the ideal cloak of
    Pendry, Schurig and Smith. Its tensors are singular at the inner wall, so it is refused: use a
    small core and report how small.
    """

    def __init__(self, inner: float, outer: float, core: float) -> None:
        if not 0 < inner < outer:
            raise ValueError(f"need 0 < inner < outer, got {inner} and {outer}")
        if not core > 0:
            raise MapError("a core of radius zero is singular at the inner wall; use a small core")
        if not core < outer:
            raise ValueError(f"the core must be smaller than the shell, got {core} and {outer}")
        self.inner, self.outer, self.core = float(inner), float(outer), float(core)
        self.slope = (self.outer - self.inner) / (self.outer - self.core)

    def one_to_one(self) -> tuple[OneToOne, str]:
        """Proven: the radius grows steadily and the angle is kept."""
        return OneToOne.PROVEN, "the radius increases monotonically at a fixed angle"

    def _contains(self, X: FloatArray) -> BoolArray:
        return np.asarray(np.hypot(X[..., 0], X[..., 1]) >= self.core * (1 - 1e-12))

    def _forward(self, X: FloatArray) -> FloatArray:
        R = np.hypot(X[..., 0], X[..., 1])
        r = np.where(self.outer > R, self.inner + (R - self.core) * self.slope, R)
        return X * np.stack([r / R, r / R, np.ones_like(R)], axis=-1)

    def _inverse(self, x: FloatArray) -> FloatArray:
        r = np.hypot(x[..., 0], x[..., 1])
        if np.any(r < self.inner * (1 - 1e-12)):
            raise OutsideDomain(f"a point lies inside the inner wall at {self.inner:.6g} m")
        depth = np.maximum(r - self.inner, 0.0)
        R = np.where(r < self.outer, self.core + depth / self.slope, r)
        return x * np.stack([R / r, R / r, np.ones_like(r)], axis=-1)

    def _jacobian(self, X: FloatArray) -> FloatArray:
        R = np.hypot(X[..., 0], X[..., 1])
        shell = self.outer > R
        radial = np.where(shell, self.slope, 1.0)
        angular = np.where(shell, (self.inner + (R - self.core) * self.slope) / R, 1.0)
        c, s = X[..., 0] / R, X[..., 1] / R
        out = np.zeros((*R.shape, 3, 3))
        out[..., 0, 0] = radial * c * c + angular * s * s
        out[..., 1, 1] = radial * s * s + angular * c * c
        out[..., 0, 1] = out[..., 1, 0] = (radial - angular) * c * s
        out[..., 2, 2] = 1.0
        return out


ComplexFunction = Callable[[ComplexArray], ComplexArray]


class Conformal2D(Map):
    """Conformal map of the xz plane, the same at every y.

    The plane is read as w = z + jx, and ``f`` with derivative ``df`` must be analytic on the
    rectangle ``z`` by ``x`` (infinite limits are allowed for z). For E along y the medium of such
    a map is an ordinary dielectric, eps = 1/|f'|^2 with mu = 1.

    ``curvature`` is an upper bound on abs(f'') over the rectangle, if you know one. With it, samples
    of f' on the edge can prove that the map is one-to-one; without it they cannot.
    """

    def __init__(
        self,
        f: ComplexFunction,
        df: ComplexFunction,
        *,
        z: tuple[float, float],
        x: tuple[float, float],
        curvature: float | None = None,
    ) -> None:
        if not (z[0] < z[1] and x[0] < x[1] and np.all(np.isfinite(x))):
            raise ValueError("need z[0] < z[1] and finite x[0] < x[1]")
        self.f, self.df, self.z, self.x, self.curvature = f, df, z, x, curvature
        self._starts: tuple[cKDTree, ComplexArray] | None = None
        status, reason = self.one_to_one()
        if status is OneToOne.FOLDED:
            raise MapError(f"the map folds or is singular: {reason}")

    def derivative(self, virtual: ArrayLike) -> ComplexArray:
        """Values of f' at virtual points."""
        X = self._inside(as_points(virtual))
        return self.df(X[..., 2] + 1j * X[..., 0])

    def one_to_one(self, samples: int = 4001) -> tuple[OneToOne, str]:
        """Test f' on the edge of the rectangle.

        An analytic f with Re f' > 0 on a convex domain takes no value twice, and Re f' is smallest
        on the edge because it is harmonic. Between two samples a distance h apart it cannot fall
        by more than ``curvature`` * h / 2. The bound also rules out a pole inside, which samples on
        the edge cannot. If f' turns around zero along the edge, it has a zero or a pole inside.
        """
        if not np.all(np.isfinite(self.z)):
            return OneToOne.NOT_PROVEN, "the rectangle is unbounded, so its edge was not sampled"
        (z0, z1), (x0, x1) = self.z, self.x
        z, x = np.linspace(z0, z1, samples), np.linspace(x0, x1, samples)
        edge = np.concatenate([z + 1j * x0, z1 + 1j * x, z[::-1] + 1j * x1, z0 + 1j * x[::-1]])
        with np.errstate(all="ignore"):
            slope = np.asarray(self.df(edge), dtype=np.complex128)
        size = np.abs(slope)
        if not np.all(np.isfinite(slope)) or size.min() <= 1e-12 * size.max():
            return OneToOne.FOLDED, "f' is zero or infinite on the edge of the rectangle"
        turns = np.angle(slope[1:] / slope[:-1])
        if np.abs(turns).max() > 1.0:
            return OneToOne.NOT_PROVEN, "f' changes too fast along the edge to be sampled"
        around = round(float(turns.sum()) / (2 * np.pi))
        if around != 0:
            what = "zero" if around > 0 else "pole"
            return OneToOne.FOLDED, f"f' has a {what} inside the rectangle"
        lowest = float(slope.real.min())
        if self.curvature is None:
            return (
                OneToOne.NOT_PROVEN,
                f"Re f' >= {lowest:.3g} at samples on the edge, and no bound on f'' was given",
            )
        lowest -= self.curvature * float(np.abs(np.diff(edge)).max()) / 2
        if lowest > 0:
            return OneToOne.PROVEN, f"Re f' >= {lowest:.3g} on the edge of a convex domain"
        return OneToOne.NOT_PROVEN, f"Re f' may fall to {lowest:.3g} on the edge"

    def _contains(self, X: FloatArray) -> BoolArray:
        slack = 1e-9 * (self.x[1] - self.x[0])
        x, z = X[..., 0], X[..., 2]
        return np.asarray(
            (x >= self.x[0] - slack)
            & (x <= self.x[1] + slack)
            & (z >= self.z[0] - slack)
            & (z <= self.z[1] + slack)
        )

    def _plane(self, y: FloatArray, w: ComplexArray) -> FloatArray:
        return np.stack([w.imag, y, w.real], axis=-1)

    def _forward(self, X: FloatArray) -> FloatArray:
        return self._plane(X[..., 1], self.f(X[..., 2] + 1j * X[..., 0]))

    def _solve(self, target: ComplexArray) -> tuple[ComplexArray, BoolArray]:
        W, scale = self._guess(target), self.x[1] - self.x[0]
        with np.errstate(all="ignore"):  # points outside the device may run away
            for _ in range(60):
                step = (self.f(W) - target) / self.df(W)
                W = W - step
                if not np.any(np.abs(step) > 1e-14 * scale):
                    break
            solved = np.abs(self.f(W) - target) <= 1e-11 * scale
        return np.where(solved, W, np.nan), np.asarray(solved)

    def _inverse(self, x: FloatArray) -> FloatArray:
        W, solved = self._solve(x[..., 2] + 1j * x[..., 0])
        if not np.all(solved):
            where = np.array2string(x[~solved][0], precision=6)
            raise MapError(f"no virtual point was found for {where} m; is it inside the device?")
        return self._plane(x[..., 1], W)

    def _covers(self, x: FloatArray) -> BoolArray:
        W, solved = self._solve(x[..., 2] + 1j * x[..., 0])
        return solved & self._contains(self._plane(x[..., 1], W))

    def _guess(self, w: ComplexArray) -> ComplexArray:
        """Start of Newton's method: the point of a coarse grid whose image is nearest."""
        if not np.all(np.isfinite(self.z)):
            return w.copy()
        if self._starts is None:
            z, x = np.linspace(*self.z, 81), np.linspace(*self.x, 81)
            grid = (z[:, None] + 1j * x).ravel()
            image = self.f(grid)
            grid, image = grid[np.isfinite(image)], image[np.isfinite(image)]
            self._starts = cKDTree(np.stack([image.real, image.imag], -1)), grid
        tree, grid = self._starts
        return np.asarray(grid[tree.query(np.stack([w.real, w.imag], -1))[1]])

    def _jacobian(self, X: FloatArray) -> FloatArray:
        slope = self.df(X[..., 2] + 1j * X[..., 0])
        out = np.zeros((*slope.shape, 3, 3))
        out[..., 0, 0] = out[..., 2, 2] = slope.real
        out[..., 0, 2], out[..., 2, 0] = slope.imag, -slope.imag
        out[..., 1, 1] = 1.0
        return out


class WaveguideBump(Conformal2D):
    """Straight guide to a guide with a smooth bump on the wall x = 0.

    f(w) = w - A tanh(k (w - ja)) with w = z + jx and a the ``width``. The wall x = a stays flat.
    ``height`` is A/a and ``steepness`` is c = ka; the bump is A sin 2c / (1 + cos 2c) high, which
    is A for c = pi/4. Far from the bump, z moves by A towards it, so the bumpy guide is 2A shorter
    than the straight guide it imitates (``added_length``).

    f' vanishes nowhere on the strip exactly when Ak < cos^2 c: the largest value of
    Re sech^2(k (w - ja)) there is 1/cos^2 c, at the foot of the bump's centre.
    """

    def __init__(self, width: float, height: float = 0.3, steepness: float = np.pi / 4) -> None:
        if not width > 0:
            raise ValueError(f"the width must be positive, got {width}")
        if not (height > 0 and 0 < steepness < np.pi / 2):
            raise ValueError("need height > 0 and 0 < steepness < pi/2")
        if not height * steepness < np.cos(steepness) ** 2:
            raise MapError(
                f"the map folds: height * steepness = {height * steepness:.3g} must stay below "
                f"cos^2(steepness) = {np.cos(steepness) ** 2:.3g}"
            )
        self.width, self.height, self.steepness = float(width), float(height), float(steepness)
        shift, rate = self.height * self.width, self.steepness / self.width

        def tanh(w: ComplexArray) -> ComplexArray:
            # At 30 it equals 1 in double precision. Beyond, some C libraries report an overflow.
            u = rate * (w - 1j * self.width)
            return np.asarray(np.tanh(np.clip(u.real, -30, 30) + 1j * u.imag))

        def f(w: ComplexArray) -> ComplexArray:
            return w - shift * tanh(w)

        def df(w: ComplexArray) -> ComplexArray:
            return 1 - shift * rate * (1 - tanh(w) ** 2)

        super().__init__(f, df, z=(-np.inf, np.inf), x=(0.0, self.width))

    @property
    def added_length(self) -> float:
        """How much longer the imitated straight guide is than the device, 2A."""
        return 2 * self.height * self.width

    def tail(self, distance: float) -> float:
        """How far abs(f')^2 can be from 1 beyond this virtual distance from the middle."""
        return float(
            8 * self.height * self.steepness * np.exp(-2 * self.steepness * distance / self.width)
        )

    def straight_beyond(self, tolerance: float = 1e-3) -> float:
        """Physical z beyond which the wall is within ``tolerance`` widths of straight."""
        rise = 2 * self.height * np.sin(2 * self.steepness) / tolerance
        return float(self.width * max(np.log(rise) / (2 * self.steepness) - self.height, 0.0))

    @property
    def bump_height(self) -> float:
        """Height of the bump above the flat wall."""
        c = 2 * self.steepness
        return float(self.height * self.width * np.sin(c) / (1 + np.cos(c)))

    def _guess(self, w: ComplexArray) -> ComplexArray:
        return 2 * w - self.f(w)

    def one_to_one(self, samples: int = 0) -> tuple[OneToOne, str]:  # noqa: ARG002
        """Proven in closed form; a folding bump cannot be built."""
        lowest = 1 - self.height * self.steepness / np.cos(self.steepness) ** 2
        return OneToOne.PROVEN, f"Re f' >= {lowest:.3g} on the strip, in closed form"


class CallableMap(Map):
    """A map from functions. The inverse and the Jacobian are found numerically if left out.

    ``step`` is the finite-difference step in metres; the default suits structures of centimetres. A
    step too coarse for the map is refused.
    """

    def __init__(
        self,
        forward: PointFunction,
        inverse: PointFunction | None = None,
        jacobian: PointFunction | None = None,
        contains: Callable[[FloatArray], BoolArray] | None = None,
        step: float = 1e-5,
    ) -> None:
        self._f, self._g, self._a, self._c = forward, inverse, jacobian, contains
        self.step = step

    def one_to_one(self) -> tuple[OneToOne, str]:
        """Never proven: nothing is known about the functions."""
        return OneToOne.NOT_PROVEN, "given as functions, so only samples can be checked"

    def _contains(self, X: FloatArray) -> BoolArray:
        return super()._contains(X) if self._c is None else np.asarray(self._c(X), dtype=np.bool_)

    def _forward(self, X: FloatArray) -> FloatArray:
        return np.asarray(self._f(X), dtype=np.float64)

    def _jacobian(self, X: FloatArray) -> FloatArray:
        if self._a is not None:
            return np.asarray(self._a(X), dtype=np.float64)
        out = finite_difference(self._forward, X, self.step)
        # The golden ratio, because a ripple can fit a whole number of times into two steps whose
        # ratio is a simple fraction, and would vanish from both.
        other = finite_difference(self._forward, X, 0.618034 * self.step)
        if np.any(np.abs(out - other) > 1e-4 * np.abs(out).max(axis=(-1, -2), keepdims=True)):
            raise MapError(
                f"the numerical Jacobian changes with the step of {self.step:.3g} m. Pass a smaller "
                "step, or the Jacobian itself if the map has a kink"
            )
        return out

    def _inverse(self, x: FloatArray) -> FloatArray:
        if self._g is not None:
            return np.asarray(self._g(x), dtype=np.float64)
        if x.size == 0:
            return x.copy()
        X = x.copy()
        scale = max(float(np.ptp(x.reshape(-1, 3), axis=0).max()), 1e3 * self.step)
        for _ in range(60):
            slope = self._jacobian(X) if self._a else finite_difference(self._forward, X, self.step)
            step = np.linalg.solve(slope, (self._forward(X) - x)[..., None])[..., 0]
            X = X - step
            if not np.any(np.abs(step) > 1e-14 * scale):
                break
        if not np.all(np.abs(self._forward(X) - x) <= 1e-11 * scale):
            raise MapError("Newton's method did not invert the map at every point")
        return X


def finite_difference(f: PointFunction, points: FloatArray, step: float) -> FloatArray:
    """Fourth-order central differences, d f_i / d x_j on the last two axes."""
    columns = []
    for j in range(3):
        h = np.zeros(3)
        h[j] = step
        near, far = f(points + h) - f(points - h), f(points + 2 * h) - f(points - 2 * h)
        columns.append((8 * near - far) / (12 * step))
    return np.stack(columns, axis=-1)
