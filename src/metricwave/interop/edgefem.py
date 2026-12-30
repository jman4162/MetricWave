"""Solve a guide with a bump in EdgeFEM, on a mesh of the physical shape.

The solver gets the metal walls and one scalar material per tetrahedron. It is not told the map or
the transformation rule, so agreement with the map is evidence. The one thing the mesh borrows from
the map is its element size, which follows the ideal index.

Needs ``pip install "metricwave[edgefem]"``. EdgeFEM uses exp(+jwt) too, so nothing is converted.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from metricwave.conventions import ComplexArray, FloatArray
from metricwave.maps import WaveguideBump, as_points
from metricwave.media import Profile, ScalarMedium
from metricwave.reference.waveguide import GuideResult, check_band

WALLS, PORT_1, PORT_2, VOLUME, FIRST_TET = 1, 2, 3, 100, 1000


def _import(name: str) -> ModuleType:
    try:
        return __import__(name)
    except ImportError as error:
        raise ImportError(
            f'{name} is needed to run EdgeFEM: pip install "metricwave[edgefem]"'
        ) from error


@dataclass(eq=False)
class GuideMesh:
    """Tetrahedral mesh of a guide with a bump, reusable for any filling and frequency.

    ``centroids`` holds the point of each tetrahedron at which a profile is sampled. Build it with
    ``GuideMesh.build``.
    """

    bump: WaveguideBump
    half_length: float
    size: float
    height: float
    mesh: Any
    nodes: FloatArray
    tets: np.ndarray[Any, np.dtype[np.int64]]
    centroids: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        self.centroids = self.nodes[self.tets].mean(axis=1)

    @classmethod
    def build(
        cls, bump: WaveguideBump, half_length: float, size: float, height: float = 4e-3
    ) -> GuideMesh:
        """Mesh the guide between z = -half_length and z = +half_length.

        ``size`` is the element size in metres in air; it shrinks with the ideal index. The guide
        has the ``height`` along y of a thin slice, since the TE10 field does not vary along y.
        """
        if not 0 < size < bump.width:
            raise ValueError(f"the element size must be between 0 and the width, got {size}")
        if not half_length > 2 * bump.width:
            raise ValueError("the ports must be at least two widths away from the bump")
        em = _import("pyedgefem")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "guide.msh"
            _write_mesh(bump, half_length, size, height, path)
            _tag_each_tet(path)
            mesh = em.load_gmsh(str(path))
        nodes = np.asarray(mesh.node_coords(), dtype=np.float64)
        tets = np.asarray(mesh.tet_nodes(), dtype=np.int64)
        return cls(bump, half_length, size, height, mesh, nodes, tets)

    def solve(self, profile: Profile, frequency: float) -> GuideResult:
        """S-parameters with the guide filled by ``profile``."""
        s, _ = self._run(profile, frequency, fields=False)
        return self._result(s, frequency)

    def electric_field(
        self, profile: Profile, frequency: float, points: ArrayLike
    ) -> tuple[ComplexArray, GuideResult]:
        """E in V/m at physical points for a wave of 1 V/m from port 1, and the S-parameters.

        Points outside the guide give NaN.
        """
        em = _import("pyedgefem")
        x = as_points(points)
        s, solution = self._run(profile, frequency, fields=True)
        result = self._result(s, frequency)
        # The port mode has its own normalization. Past the device only the transmitted wave is
        # left, and it must be S21 sin(pi x / a) at port 2.
        across = np.linspace(0.2, 0.8, 13) * self.bump.width
        plane = np.full_like(across, self.half_length - 1e-6 * self.bump.width)
        probe = np.stack([across, np.full_like(across, 0.5 * self.height), plane], axis=-1)
        seen = self._evaluate(em, solution, probe)[:, 1]
        shape = np.sin(np.pi * across / self.bump.width)
        amplitude = np.sum(seen * shape) / np.sum(shape**2) / result.s21
        e = self._evaluate(em, solution, x.reshape(-1, 3)) / amplitude
        return e.reshape(x.shape), result

    def _materials(self, profile: Profile) -> ScalarMedium:
        medium = profile(self.centroids)
        near = np.abs(np.abs(self.nodes[self.tets][..., 2]) - self.half_length) < 1e-9
        at_port = np.any(near, axis=1)
        for values in (medium.eps, medium.mu):
            if np.abs(values[at_port] - 1).max() > 1e-6:
                raise ValueError("the profile must be air at the ports; see cut()")
        return medium

    def _run(self, profile: Profile, frequency: float, *, fields: bool) -> tuple[Any, Any]:
        em = _import("pyedgefem")
        a = self.bump.width
        check_band(frequency, a)
        medium = self._materials(profile)
        walls = em.build_edge_pec(self.mesh, WALLS)
        section = em.RectWaveguidePort()
        section.a, section.b = a, self.height
        mode = em.solve_te10_mode(section, frequency)
        metal = set(walls.dirichlet_edges)
        ports = [
            em.build_wave_port_2d(self.mesh, tag, mode, metal, (np.pi / a) ** 2)
            for tag in (PORT_1, PORT_2)
        ]
        params = em.MaxwellParams()
        params.omega = 2 * np.pi * frequency
        tags = range(FIRST_TET, FIRST_TET + len(self.tets))
        params.eps_r_regions = dict(zip(tags, medium.eps.tolist(), strict=True))
        params.mu_r_regions = dict(zip(tags, medium.mu.tolist(), strict=True))
        options = em.SolveOptions()
        options.use_direct = True
        if fields:
            s, solutions = em.calculate_sparams_eigenmode_with_fields(
                self.mesh, params, walls, ports, options
            )
            return np.asarray(s), np.asarray(solutions[0])
        return np.asarray(
            em.calculate_sparams_eigenmode(self.mesh, params, walls, ports, options)
        ), None

    def _result(self, s: Any, frequency: float) -> GuideResult:
        if not np.all(np.isfinite(s)):
            raise RuntimeError("EdgeFEM returned no S-parameters")
        source = f"EdgeFEM {version('edgefem')}, {len(self.tets)} tetrahedra"
        return GuideResult(frequency, complex(s[0, 0]), complex(s[1, 0]), self.half_length, source)

    def _evaluate(self, em: ModuleType, solution: ComplexArray, points: FloatArray) -> ComplexArray:
        from scipy.spatial import cKDTree

        _, candidates = cKDTree(self.centroids).query(points, k=min(40, len(self.tets)))
        corners = self.nodes[self.tets[candidates]]  # point, candidate, corner, xyz
        sides = np.swapaxes(corners[:, :, 1:] - corners[:, :, :1], -1, -2)
        local = np.linalg.solve(sides, (points[:, None] - corners[:, :, 0])[..., None])[..., 0]
        lowest = np.minimum(local.min(axis=-1), 1 - local.sum(axis=-1))
        best = lowest.argmax(axis=1)
        rows = np.arange(len(points))
        owner = candidates[rows, best]
        found = lowest[rows, best] > -1e-6
        edges, signs = np.asarray(self.mesh.tet_edges()), np.asarray(self.mesh.tet_edge_orient())
        out = np.full((len(points), 3), np.nan + 0j)
        for i in np.flatnonzero(found):
            t = owner[i]
            out[i] = em.evaluate_edge_field(
                self.nodes[self.tets[t]], signs[t], solution[edges[t]], points[i]
            )
        return out


def _write_mesh(bump: WaveguideBump, half: float, size: float, height: float, path: Path) -> None:
    gmsh = _import("gmsh")
    a = bump.width
    ideal_index = np.sqrt(1 / np.abs(bump.derivative([0.0, 0.0, 0.0])) ** 2)

    # Wall points at equal steps of the virtual coordinate, ended exactly on the port planes.
    virtual = np.zeros((241, 3))
    virtual[:, 2] = np.linspace(-half - bump.height * a, half + bump.height * a, 241)
    wall = bump.forward(virtual)
    x, z = wall[:, 0], wall[:, 2]
    ends = np.interp([-half, half], z, x)
    keep = np.abs(z) < half - 1e-9
    outline = [(ends[0], -half), *zip(x[keep], z[keep], strict=True), (ends[1], half)]

    def element_size(_d: int, _t: int, x: float, _y: float, z: float, _lc: float) -> float:
        # Points of a curved wall can lie a hair outside the guide.
        point = np.array([min(x, a), 0.0, z])
        if bump.covers(point):
            slope = float(np.abs(bump.derivative(bump.inverse(point))))
            return size * min(1.0, slope)
        return float(size / ideal_index)

    started = not gmsh.isInitialized()
    if started:
        gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("metricwave guide")
        occ, model = gmsh.model.occ, gmsh.model
        points = [occ.addPoint(px, 0, pz) for px, pz in outline]
        far = [occ.addPoint(a, 0, half), occ.addPoint(a, 0, -half)]
        lines = [
            occ.addBSpline(points),
            occ.addLine(points[-1], far[0]),
            occ.addLine(far[0], far[1]),
            occ.addLine(far[1], points[0]),
        ]
        face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        occ.extrude([(2, face)], 0, height, 0)
        occ.synchronize()
        groups: dict[int, list[int]] = {WALLS: [], PORT_1: [], PORT_2: []}
        for _, tag in model.getEntities(2):
            centre = occ.getCenterOfMass(2, tag)[2]
            at_1, at_2 = abs(centre + half) < 1e-7, abs(centre - half) < 1e-7
            groups[PORT_1 if at_1 else PORT_2 if at_2 else WALLS].append(tag)
        for physical, members in groups.items():
            model.addPhysicalGroup(2, members, physical)
        model.addPhysicalGroup(3, [tag for _, tag in model.getEntities(3)], VOLUME)
        model.mesh.setSizeCallback(element_size)
        for name, value in (
            ("MeshSizeMax", size),
            ("MeshSizeMin", size / 3),
            ("MeshSizeExtendFromBoundary", 0),
            ("MeshSizeFromPoints", 0),
            ("MshFileVersion", 2.2),
        ):
            gmsh.option.setNumber(f"Mesh.{name}", value)
        model.mesh.generate(3)
        gmsh.write(str(path))
        model.mesh.removeSizeCallback()
        model.remove()
    finally:
        if started:
            gmsh.finalize()


def _tag_each_tet(path: Path) -> None:
    """Give each tetrahedron its own region tag, in file order: EdgeFEM has materials by region."""
    lines = path.read_text().split("\n")
    start = lines.index("$Elements") + 2
    tag = FIRST_TET
    for i in range(start, start + int(lines[start - 1])):
        parts = lines[i].split()
        if parts[1] == "4":
            parts[3] = str(tag)
            tag += 1
            lines[i] = " ".join(parts)
    path.write_text("\n".join(lines))
