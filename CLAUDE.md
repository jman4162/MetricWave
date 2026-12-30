# MetricWave

Coordinate maps to material targets, and the measured gap between the ideal device, realistic
materials and an independent solver. Read `docs/theory.md` before changing a law and
`docs/validation.md` for what is known about accuracy.

## Commands

```bash
uv sync --all-extras --group dev
uv run pytest -n 4 -m "not slow"       # about 15 seconds
uv run pytest -m slow                  # three EdgeFEM meshes, about a minute
uv run ruff check . && uv run ruff format --check . && uv run mypy
PYTHONPATH=examples uv run python benchmarks/validation.py   # rewrites docs/validation.md
uv run python examples/waveguide_bump.py --edgefem
```

`.venv` is a symlink to `~/.venvs/metricwave`: virtual environments break inside iCloud folders.

## Rules

- Conventions are fixed: `exp(+jωt)`, SI, hertz, Im ε ≤ 0 for loss. Points are `(..., 3)`, Cartesian.
  A guide's plane is w = z + jx, and E is along y.
- Do not rebuild what the stack has. Leaky waves, modulated surfaces and aperture radiation are in
  metasurface-py; retrieval and dispersion fits in MetaRetrieval; field solvers in EdgeFEM and EdgeCEM.
- NumPy and SciPy only at import. Everything else is imported inside a function, with the extra named
  in the error.
- Never loosen a bar to pass. A missed bar is a strict `xfail` and a "no" in `docs/validation.md`.
- A mapped field is a reference, not a solution. Keep the evidence label on every number.
- Give absorbed power next to |S11|. Loss lowers reflection too.
- `PROVEN` needs a proof. Samples can only show that a map folds.
- The repository is public. `local/`, `docs/superpowers/`, `*.local.md` and PDFs stay out of git.

## Traps

- The coupled-mode model must reach about six widths from the bump. A shorter one is off by 0.1 dB at
  12 GHz.
- The cut at 3.5 widths costs 0.75° of phase. That is the device and not the solver.
- `reference/cylinder.py` needs an absolute tolerance far above the smallest float, or SciPy's first
  step overflows.
- hatchling 1.32 writes metadata that twine rejects; the pin in `pyproject.toml` is deliberate.
