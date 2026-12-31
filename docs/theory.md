# Theory

## The rule

A map x = F(X) takes a point X of virtual space to a point x of physical space, with Jacobian
A = ∂x/∂X. If E and H solve Maxwell's equations in virtual space with ε and μ, then

    E' = A⁻ᵀ E,    H' = A⁻ᵀ H

solve them in physical space with

    ε' = A ε Aᵀ / det A,    μ' = A μ Aᵀ / det A.

This is exact at every frequency at which the medium has these values. `transform_medium` and
`transport` apply it, and `maxwell_residual` checks a field and a medium against the two curl
equations by finite differences, without using the rule.

Time dependence is exp(+jωt). Real maps leave the sign of Im ε alone, so a lossy virtual material
stays lossy. Values with gain are refused, because they nearly always come from a paper that uses
exp(−iωt).

## When a map is usable

Two virtual points must never share a physical point, and det A must stay positive. A positive
determinant at sampled points does not prove the first: w ↦ w² has a positive determinant wherever it
is not zero, and takes w and −w to the same point. So a map has one of three states:

- `proven`: affine maps, shells whose radius grows steadily, the bump below, and conformal maps with a
  known bound on |f″| for which Re f′ > 0 on the boundary of a rectangle. An analytic function with
  Re f′ > 0 on a convex domain takes no value twice, and Re f′ is harmonic, so its minimum lies on the
  boundary. The bound says how far Re f′ can fall between two samples, and rules out a pole inside.
- `not proven`: anything else. It can be used, with a warning unless `inspect` found nothing wrong.
- `folded`: f′ turns around zero along the boundary, is zero on it, or det A ≤ 0 at a sample. Such a
  conformal map cannot be built, and `transform_medium` raises where det A ≤ 0.

## The bump

With the guide's plane read as w = z + jx and width a,

    f(w) = w − A tanh(κ(w − ja)).

On the wall x = a the argument is real, so that wall stays flat. The wall x = 0 rises to
A sin 2κa / (1 + cos 2κa), which is A for κa = π/4. Far away z moves by ∓A, so the straight guide is
longer than the bumpy one by 2A, and S21 of an ideal device has the phase of that longer guide.

The derivative is f′ = 1 − Aκ sech²(κ(w − ja)). The largest value of Re sech² on the strip is
1/cos²(κa), reached at the wall under the bump, so f′ has no zero exactly when

    Aκ < cos²(κa).

`WaveguideBump` refuses anything else. The default has Aκ = 0.236 against 0.5.

For a conformal map of the plane, the plane blocks of ε′ and μ′ are unit matrices, and along the third
axis both are 1/|f′|². A field with E along that axis, and no variation along it, sees ε along the axis
and μ in the plane. So for TE10, and every other TEn0 mode, the device is an ordinary dielectric. A
mode with H along the axis would need a graded μ instead.

## Dropping part of a tensor

`as_scalar(e_axis)` keeps ε along the axis and one number for μ. That is exact if nothing varies along
the axis, no tensor couples the axis to the plane, and μ is isotropic in the plane. Otherwise it raises
`ReductionRefused` with the reasons. A forced reduction uses the root of the determinant of the plane
block of μ and records what was forced.

## Coupled modes

In virtual coordinates the bumpy guide is straight, and E along y obeys

    (∂²/∂X² + ∂²/∂Z² + k₀² q) E = 0,    q = ε(x) |f′|²,

where ε is what is really there. An ideal device has q = 1. `solve_guide` expands E in the sine modes
of the straight guide and solves the coupled equations by second-order differences, with the exact
radiation condition of each mode at the ends. It works for any dielectric filling. The model is made
long enough for the tails of the bump, which fall as exp(−2κ|Z|), so shallow bumps need long models.

Where the material has steps, |S11| changes by about 0.001 with the position of the grid. Smooth
devices do better than 0.0001.

## The shell

`RadialShell(a, b, δ)` maps virtual radii from δ to b linearly onto a to b. The conducting cylinder of
radius a then scatters exactly like one of radius δ. The ideal shell has δ = 0, and its tensors are
singular at the inner wall, so MetricWave asks for a small δ and reports the scattering that comes
with it: 3.2% of the bare width for δ = 0.01 a and k₀b = 4π, because a thin wire scatters strongly for
this polarization.

`shell_scattering` integrates the radial equation of each azimuthal order and matches it to Hankel
functions. It takes any medium with rotational symmetry, so it can also judge the reduced parameters
of Cummer et al., which keep the path of each ray but not the impedance.

## Sources

- J. B. Pendry, D. Schurig, D. R. Smith, "Controlling electromagnetic fields", Science 312, 1780
  (2006), [10.1126/science.1125907](https://doi.org/10.1126/science.1125907)
- S. A. Cummer, B.-I. Popa, D. Schurig, D. R. Smith, J. Pendry, "Full-wave simulations of
  electromagnetic cloaking structures", Phys. Rev. E 74, 036621 (2006),
  [10.1103/PhysRevE.74.036621](https://doi.org/10.1103/PhysRevE.74.036621)
- J. Li, J. B. Pendry, "Hiding under the carpet: a new strategy for cloaking", Phys. Rev. Lett. 101,
  203901 (2008), [10.1103/PhysRevLett.101.203901](https://doi.org/10.1103/PhysRevLett.101.203901)
