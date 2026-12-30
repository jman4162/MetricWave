# Validation

Written by `python benchmarks/validation.py`. Do not edit the numbers by hand.

The bars were set before EdgeFEM was run on any device. The coupled-mode values were fixed before the
EdgeFEM runs they are compared with, and are pinned in `tests/test_waveguide.py`.

## Theory and references

| Check | Bar | Result | Met |
|---|---|---|---|
| Inverse of affine, shell and composed maps | 1e-10 | 3e-16 | yes |
| Maxwell residual of a plane wave carried through a smooth 3-D map | < 1e-5 | 8e-10 | yes |
| The same with the Jacobian transposed (must fail) | > 1e-2 | 0.04 | yes |
| Shell in the radial equation against the Bessel series of its virtual core, core over inner radius 0.3 to 0.01 | 1e-6 relative | 3e-12 | yes |
| Coupled modes, bare bump: finer steps and more modes, or a longer model | 0.05 dB | 0.017 dB | yes |

## EdgeFEM

Judged on the finest mesh.

| Check | Bar | Result | Met |
|---|---|---|---|
| Bare bump at 8.5, 10 and 12 GHz, difference in \|S11\| from coupled modes | 0.02 | 0.0014 | yes |
| Graded device at all three, \|S11\| | 0.03 | 0.0026 | yes |
| 8 equal levels at 8.5 and 10 GHz, difference in \|S11\| | 0.03 | 0.0014 | yes |
| Stock laminates at 8.5 and 10 GHz, difference in \|S11\| | 0.03 | 0.0018 | yes |
| Graded device, phase of S21 from that of the longer straight guide, extrapolated to zero element size over the three meshes | 3° | 0.29° | yes |

### \|S11\| on each mesh

| Device | GHz | Coupled modes | 2 mm | 1.4 mm | 1 mm | Absorbed, 1 mm |
|---|---|---|---|---|---|---|
| bare bump | 8.5 | 0.8887 | 0.8877 | 0.8883 | 0.8885 | 0.0000 |
| bare bump | 10 | 0.3349 | 0.3370 | 0.3354 | 0.3343 | 0.0001 |
| bare bump | 12 | 0.0633 | 0.0459 | 0.0606 | 0.0619 | 0.0001 |
| graded device | 8.5 | 0.0022 | 0.0017 | 0.0028 | 0.0019 | 0.0000 |
| graded device | 10 | 0.0025 | 0.0088 | 0.0035 | 0.0026 | 0.0001 |
| graded device | 12 | 0.0021 | 0.0058 | 0.0012 | 0.0015 | 0.0001 |
| 8 equal levels | 8.5 | 0.2070 | 0.2174 | 0.2110 | 0.2084 | 0.0000 |
| 8 equal levels | 10 | 0.1421 | 0.1423 | 0.1451 | 0.1409 | 0.0001 |
| 8 equal levels | 12 | 0.0323 | 0.0146 | 0.0196 | 0.0249 | 0.0001 |
| stock laminates | 8.5 | 0.5477 | 0.5592 | 0.5492 | 0.5458 | 0.0185 |
| stock laminates | 10 | 0.4821 | 0.4518 | 0.4738 | 0.4804 | 0.0157 |
| stock laminates | 12 | 0.3337 | 0.3449 | 0.3348 | 0.3310 | 0.0205 |

Tetrahedra: 13,640, 38,296, 94,566. Elements shrink with the ideal index.

Phase of S21 of the graded device, in degrees, from that of a straight guide longer by 2A:

| GHz | 2 mm | 1.4 mm | 1 mm | All three, extrapolated | Finest two, extrapolated | Coupled modes |
|---|---|---|---|---|---|---|
| 8.5 | -4.22 | -2.41 | -0.86 | 0.02 | 0.75 | 0.73 |
| 10 | -6.23 | -3.53 | -1.40 | -0.09 | 0.83 | 0.72 |
| 12 | -10.48 | -5.92 | -2.51 | -0.29 | 1.05 | 0.77 |

The phase bar was set for three meshes. The finest two alone give 1.05°, so take the phase as checked to a few degrees and no better.

## What this does and does not show

- EdgeFEM was given the metal walls and one permittivity per tetrahedron. It was not told the map.
  Its element size does follow the ideal index, which affects accuracy and not the answer.
- The coupled-mode solver uses the map for the shape of the guide, so for the graded device it is a
  weaker check than EdgeFEM. For the other devices it is a separate method.
- EdgeFEM uses first-order elements, so the phase of a guide eight widths long converges slowly.
  \|S11\| is much less affected. Another set of meshes of the same three sizes gave 3.57° from the
  finest two alone, so part of the phase error is the luck of the mesh.
- Where the material has steps, the coupled-mode \|S11\| moves by about 0.001 with the position of its
  grid.
- The device ends at 3.5 widths from the middle. That costs about 0.75° of the phase of the map,
  which the coupled modes show.
- At 12 GHz the reflections of the bare bump and of the 8 levels are too small to rank devices by, so
  only 8.5 and 10 GHz are judged.
- The cylinder is checked against theory only. No field solver in the stack takes tensors yet.
- Nothing here was built or measured.
