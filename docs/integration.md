# With the rest of the antenna stack

MetricWave computes targets and measures gaps. It has no field solver for general shapes, no material
retrieval and no antenna synthesis, because other packages of the
[antenna stack](https://john-hodge.com/antenna-stack/) have them. All of them use exp(+jωt) and SI
units, so nothing is conjugated on the way.

## Now

**EdgeFEM** (`pip install "metricwave[edgefem]"`) solves a guide with a bump and any scalar filling.

```python
import metricwave as mw
from metricwave.interop.edgefem import GuideMesh

a = 22.86e-3
bump = mw.WaveguideBump(a)
mesh = GuideMesh.build(bump, half_length=4 * a, size=2e-3)
bare = mesh.solve(mw.uniform(), 10e9)
print(0.30 < abs(bare.s11) < 0.36)  # True
```

One mesh serves every device and frequency. Each tetrahedron gets the value of the profile at its
centroid. `mesh.electric_field(profile, frequency, points)` gives the field for comparison with
`transport`. The ports must lie where the guide is straight to a thousandth of its width, with air next
to them. An open Gmsh session keeps its models and options, but loses its mesh size callback.

**MetaRetrieval** (`pip install "metricwave[materials]"`) supplies materials: a fitted `Dispersion`, or
a retrieval of a measured or simulated sample. Its refusals apply, for instance outside the measured
band.

```python
import metaretrieval as mr
from metricwave.interop.metaretrieval import palette

foam = mr.Dispersion(1.5)
absorber = mr.Dispersion(2.0, (mr.Debye(0.4, 5e-12),))
values = palette({"air": 1.0, "foam": foam, "absorber": absorber}, 10e9)
device = mw.quantize(mw.scalar_profile(bump), list(values.values()))
print(round(values["absorber"].real, 3))  # 2.364
```

A palette is evaluated at one frequency, so build it again for the next one.

## Files

- `GapStudy.save` writes `metricwave.study/1`: JSON with the assumptions, the versions of the packages
  and one row per device and frequency.
- `save_medium` writes `metricwave.medium/1`: `.npz` with `points` in metres and complex `eps` and `mu`
  of shape (n, 3, 3), Cartesian, with the sign convention stored in the file.

## Requests to other packages

Version 0.1 waits for none of these.

| Package | Request | What it would allow |
|---|---|---|
| EdgeFEM | [Full 3×3 ε and μ per region](https://github.com/jman4162/EdgeFEM/issues/29) | Solving shells, rotators and any map that is not conformal |
| EdgeFEM | [Mesh and materials from arrays](https://github.com/jman4162/EdgeFEM/issues/30) | No detour through a file with one region per tetrahedron |
| MetaRetrieval | [Load a dispersion model from JSON](https://github.com/jman4162/MetaRetrieval/issues/5) | Palettes from files |
| MetaRetrieval | [Cell geometry for a wanted ε](https://github.com/jman4162/MetaRetrieval/issues/6) | Going from a graded target to something one can drill |
| metasurface-py | [Publish 0.3.0](https://github.com/jman4162/metasurface-py/issues/1) | Depending on its leaky-wave functions |

## Planned

- **metasurface-py**: a map that bends a surface wave gives a wanted propagation constant at each point.
  metasurface-py turns that into a modulated reactance and radiates the aperture.
- **EdgeCEM**: near fields of a device as the incident field on a metal structure.
- **phased-array-modeling**: the pattern of an aperture designed here as an element pattern.
