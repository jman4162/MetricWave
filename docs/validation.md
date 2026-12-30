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
| Coupled modes, bare bump: finer steps and more modes, or a longer model | 0.05 dB | 0.002 dB | yes |

## EdgeFEM

Judged on the finest mesh.

| Check | Bar | Result | Met |
|---|---|---|---|
| Bare bump at 8.5, 10 and 12 GHz, difference in \|S11\| from coupled modes | 0.02 | 0.0005 | yes |
| Graded device at all three, \|S11\| | 0.03 | 0.0025 | yes |
| 8 equal levels at 8.5 and 10 GHz, difference in \|S11\| | 0.03 | 0.0030 | yes |
| Stock laminates at 8.5 and 10 GHz, difference in \|S11\| | 0.03 | 0.0037 | yes |
| Graded device, phase of S21 from that of the longer straight guide, extrapolated to zero element size over the three meshes | 3° | 0.12° | yes |

### \|S11\| on each mesh

| Device | GHz | Coupled modes | 2 mm | 1.4 mm | 1 mm |
|---|---|---|---|---|---|
| bare bump | 8.5 | 0.8888 | 0.8863 | 0.8882 | 0.8884 |
| bare bump | 10 | 0.3349 | 0.3201 | 0.3356 | 0.3346 |
| bare bump | 12 | 0.0632 | 0.0638 | 0.0536 | 0.0627 |
| graded device | 8.5 | 0.0021 | 0.0071 | 0.0009 | 0.0015 |
| graded device | 10 | 0.0024 | 0.0127 | 0.0033 | 0.0025 |
| graded device | 12 | 0.0023 | 0.0337 | 0.0009 | 0.0009 |
| 8 equal levels | 8.5 | 0.2071 | 0.2170 | 0.2077 | 0.2067 |
| 8 equal levels | 10 | 0.1429 | 0.1665 | 0.1415 | 0.1399 |
| 8 equal levels | 12 | 0.0313 | 0.0290 | 0.0275 | 0.0258 |
| stock laminates | 8.5 | 0.5475 | 0.5469 | 0.5468 | 0.5489 |
| stock laminates | 10 | 0.4822 | 0.4816 | 0.4754 | 0.4785 |
| stock laminates | 12 | 0.3335 | 0.3354 | 0.3261 | 0.3344 |

Tetrahedra: 13,063, 34,139, 90,484. Elements shrink with the ideal index.

Phase of S21 of the graded device, in degrees, from that of a straight guide longer by 2A:

| GHz | 2 mm | 1.4 mm | 1 mm | All three, extrapolated | Finest two, extrapolated | Coupled modes |
|---|---|---|---|---|---|---|
| 8.5 | -5.31 | -3.33 | -0.83 | 0.12 | 1.77 | 0.74 |
| 10 | -7.89 | -4.96 | -1.37 | 0.03 | 2.36 | 0.73 |
| 12 | -13.25 | -8.31 | -2.49 | -0.12 | 3.57 | 0.77 |

The phase bar was set for three meshes. The finest two alone give 3.57°, so take the phase as checked to a few degrees and no better.

## What this does and does not show

- EdgeFEM was given the metal walls and one permittivity per tetrahedron. It was not told the map.
  Its element size does follow the ideal index, which affects accuracy and not the answer.
- The coupled-mode solver uses the map for the shape of the guide, so for the graded device it is a
  weaker check than EdgeFEM. For the other devices it is a separate method.
- EdgeFEM uses first-order elements, so the phase of a guide eight widths long converges slowly.
  \|S11\| is much less affected.
- The device ends at 3.5 widths from the middle. That costs about 0.75° of the phase of the map,
  which the coupled modes show.
- At 12 GHz the reflections of the bare bump and of the 8 levels are too small to rank devices by, so
  only 8.5 and 10 GHz are judged.
- The cylinder is checked against theory only. No field solver in the stack takes tensors yet.
- Nothing here was built or measured.
