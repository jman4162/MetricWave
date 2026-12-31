# MetricWave

Transformation electromagnetics in Python: from a coordinate map to the materials it calls for, and
from there to how much of the result is left with materials that exist.

You say how space should be bent. MetricWave computes the permittivity and permeability that do it,
simplifies them to something realistic, and measures the difference, with its own mesh-free
references and with [EdgeFEM](https://github.com/jman4162/EdgeFEM), a finite-element solver that is
given the device and not the map.

```bash
pip install metricwave                       # NumPy and SciPy only
pip install "metricwave[viz,edgefem,materials]"
```

EdgeFEM has wheels for macOS and Linux (x86-64) on Python 3.11 to 3.13. Everything else also runs on
Windows and Python 3.14.

## A bump that a waveguide mode does not see

A smooth bump fills 30% of the width of a WR-90 guide. A conformal map from the straight guide gives
a graded dielectric, with no magnetism, that removes its reflection.

```python
import metricwave as mw
from metricwave.reference import solve_guide

a = 22.86e-3  # WR-90 width in metres
bump = mw.WaveguideBump(a, height=0.3)
device = mw.cut(mw.scalar_profile(bump), 3.5 * a)  # air beyond 3.5 widths

bare = solve_guide(bump, mw.uniform(), 10e9, half_length=4 * a)
graded = solve_guide(bump, device, 10e9, half_length=4 * a)
print(f"{abs(bare.s11):.3f} {abs(graded.s11):.3f}")  # 0.335 0.002
```

The same device on an EdgeFEM mesh of the bumpy guide:

```python
from metricwave.interop.edgefem import GuideMesh

mesh = GuideMesh.build(bump, half_length=4 * a, size=1.4e-3)
print(abs(mesh.solve(device, 10e9).s11) < 0.03)  # True
```

Then the materials. Rounding the ideal permittivity (1.0 to 3.58) to eight equal steps, or to the
nearest of four stock laminates and air, gives in EdgeFEM (1.4 mm mesh):

![Reflection of four devices at three frequencies](https://raw.githubusercontent.com/jman4162/MetricWave/main/docs/figures/gap.png)

At 10 and 12 GHz the version made of stock laminates reflects **more** than the bump with nothing
around it. Finding that out before cutting laminate is what this package is for.

![Permittivity of the three devices](https://raw.githubusercontent.com/jman4162/MetricWave/main/docs/figures/devices.png)

`python examples/waveguide_bump.py --edgefem` reproduces the figures. The device removes the
reflection and not the delay: the guide looks 13.7 mm longer than it is.

## Your own map

```python
import numpy as np


def bend(X):
    """Shift x by up to 3 mm along z."""
    x, y, z = np.moveaxis(X, -1, 0)
    return np.stack([x + 3e-3 * np.sin(2 * np.pi * z / 0.1), y, z], axis=-1)


mapping = mw.CallableMap(bend)  # inverse and Jacobian are found numerically
points = np.random.default_rng(0).uniform(-0.05, 0.05, (200, 3))
report = mw.inspect(mapping, points)
print(report.status, report.usable)  # not proven True

medium = mw.transform_medium(mapping, mapping.forward(points))
print(medium.eps.shape)  # (200, 3, 3)
```

This one needs anisotropic materials, and MetricWave does not hide it:

```python
try:
    medium.as_scalar("y")
except mw.ReductionRefused as refused:
    print(list(refused.problems))  # ['anisotropy']
```

`Affine`, `Compose`, `RadialShell`, `Conformal2D` and `WaveguideBump` are built in. They refuse
parameters for which they fold or become singular. For a map of your own, `inspect` looks for folds
and for a wrong inverse or Jacobian at the points you give it. Samples cannot prove that there is no
fold, so such a map stays `not proven`, and using it without inspection gives a warning.

## How far to trust it

Every row of a study says how its number was obtained: `exact`, `model` (solved here, with the map's
geometry built in) or `solved` (a field solver that was not told the map). The bars, the results on
three meshes and the limits are in [docs/validation.md](https://github.com/jman4162/MetricWave/blob/main/docs/validation.md).

| Check | Result |
|---|---|
| Graded device in EdgeFEM on the finest mesh (1 mm), 8.5 to 12 GHz | \|S11\| ≤ 0.003 |
| Bare bump, eight levels and stock laminates, the same mesh against coupled modes | within 0.008 in \|S11\| |
| Cylindrical shell with full tensors against the Bessel series | 3e-12 |
| The textbook reduced shell | still scatters 28% of the bare cylinder's width |

Not in this version: arbitrary bumps by numerical conformal mapping, surface waves, metasurface
sheets, and full tensors in EdgeFEM. Nothing here was built or measured, and neither example is a
free-space invisibility cloak.

## With the rest of the antenna stack

[EdgeFEM](https://github.com/jman4162/EdgeFEM) solves the devices and
[MetaRetrieval](https://github.com/jman4162/MetaRetrieval) supplies measured or fitted materials for
a palette. [docs/integration.md](https://github.com/jman4162/MetricWave/blob/main/docs/integration.md)
has both, what is planned with the other packages, and the open requests.
[docs/theory.md](https://github.com/jman4162/MetricWave/blob/main/docs/theory.md) has the equations.

Fields vary as exp(+jωt), so a lossy material has Im ε < 0. Units are SI and frequencies are in
hertz. Most papers on transformation optics use exp(−iωt): pass their values through
`from_physics_convention`.

Apache-2.0.
