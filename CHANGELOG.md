# Changelog

## 0.1.0 (2026-12-30)

First version.

- Maps: `Affine`, `Compose`, `RadialShell`, `Conformal2D`, `WaveguideBump`, `CallableMap`, and
  `inspect` for folds, wrong inverses and wrong Jacobians. A map that is neither proven one-to-one nor
  inspected gives a `MapWarning`.
- Media: `transform_medium`, reduction to scalars with named reasons for a refusal, and profiles that
  cut, clamp, average and round a device.
- Fields: plane wave and TE10 references, transport through a map, and a Maxwell residual.
- References without a mesh: coupled modes for a guide with a bump, and a radial equation for a
  conducting cylinder in a shell.
- EdgeFEM: `GuideMesh` solves a guide with a bump on a mesh of its physical shape, with any scalar
  filling, and returns S-parameters and fields.
- MetaRetrieval: dispersion models and retrievals as palette entries.
- `GapStudy`: devices against frequencies, with the evidence behind each number and the absorbed power
  next to the reflection. File formats `metricwave.study/1` and `metricwave.medium/1`.
- Figures of the two spaces, the permittivity, the field and the gap.
- Examples: a bump hidden in a WR-90 guide, and a conducting cylinder in a shell.
