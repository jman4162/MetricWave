"""Values of the coupled-mode solver, fixed before EdgeFEM was run; see docs/validation.md.

The 8 levels were fixed at 0.208, 0.142 and 0.030 on one grid. The steps in the material make the
result depend on the grid by about 0.001; the values here are averages over grids up to 1600 steps
per width.
"""

import numpy as np
import pytest

import metricwave as mw
from metricwave.reference import solve_guide

A = 22.86e-3
BUMP = mw.WaveguideBump(A)
IDEAL = mw.cut(mw.scalar_profile(BUMP), 3.5 * A)
TOP = 1 / (1 - 0.6 * np.pi / 4) ** 2
PORT = 4 * A
F = (8.5e9, 10e9, 12e9)


def reflection(profile, **options):
    return np.array([abs(solve_guide(BUMP, profile, f, PORT, **options).s11) for f in F])


def test_bare_bump_converges():
    coarse = reflection(mw.uniform())
    np.testing.assert_allclose(20 * np.log10(coarse), [-1.03, -9.50, -23.98], atol=0.05)
    for finer in ({"modes": 12, "per_width": 700}, {"reach": 8.0}):
        change = 20 * np.log10(reflection(mw.uniform(), **finer) / coarse)
        assert np.abs(change).max() < 0.05


def test_devices():
    assert reflection(IDEAL).max() < 0.003
    eight = mw.cut(mw.quantize(mw.scalar_profile(BUMP), np.linspace(1, TOP, 8)), 3.5 * A)
    np.testing.assert_allclose(reflection(eight), [0.2070, 0.1428, 0.0316], atol=0.0015)
    stock = mw.cut(mw.quantize(mw.scalar_profile(BUMP), [1, 2.1, 2.54, 3.0, 3.5]), 3.5 * A)
    np.testing.assert_allclose(reflection(stock), [0.391, 0.583, 0.110], atol=0.002)


def test_stock_laminates():
    """Fixed on 2026-12-30, before EdgeFEM was given this device."""
    from waveguide_bump import LAMINATES

    stock = mw.cut(mw.quantize(mw.scalar_profile(BUMP), list(LAMINATES.values())), 3.5 * A)
    results = [solve_guide(BUMP, stock, f, PORT) for f in F]
    np.testing.assert_allclose([abs(r.s11) for r in results], [0.5475, 0.4822, 0.3335], atol=5e-4)
    np.testing.assert_allclose([r.absorbed for r in results], [0.0184, 0.0156, 0.0203], atol=5e-4)


def phase_error(profile, frequency, half_length=PORT, **options):
    """Degrees by which S21 departs from the phase of the straight guide the map imitates."""
    beta = np.sqrt(mw.wavenumber(frequency) ** 2 - (np.pi / A) ** 2)
    s21 = solve_guide(BUMP, profile, frequency, half_length, **options).s21
    return np.angle(s21 * np.exp(1j * beta * (2 * half_length + BUMP.added_length)), deg=True)


@pytest.mark.parametrize("frequency", F)
def test_the_device_adds_the_length_of_the_map(frequency):
    """Nearly the whole device gives the phase of the map; the cut at 3.5a costs under a degree."""
    whole = mw.cut(mw.scalar_profile(BUMP), 9 * A)
    assert abs(phase_error(whole, frequency, 9.5 * A)) < 0.05
    assert 0.6 < phase_error(IDEAL, frequency) < 0.9


def test_loss_is_absorbed_and_lossless_is_not():
    lossless = solve_guide(BUMP, mw.uniform(), F[1], PORT)
    assert abs(lossless.absorbed) < 1e-9
    lossy = mw.cut(mw.quantize(mw.scalar_profile(BUMP), [1, 2.2 - 0.02j, 3.5 - 0.04j]), 3.5 * A)
    assert 0.01 < solve_guide(BUMP, lossy, F[1], PORT).absorbed < 0.2


@pytest.mark.parametrize("frequency", [6e9, 14e9, 10])
def test_frequencies_outside_the_single_mode_band_are_refused(frequency):
    with pytest.raises(ValueError, match=r"6\.557e\+09 to 1\.311e\+10 Hz"):
        solve_guide(BUMP, mw.uniform(), frequency, PORT)


def test_profiles_it_cannot_handle_are_refused():
    with pytest.raises(ValueError, match="mu != 1"):
        solve_guide(BUMP, mw.uniform(1, 2), F[0], PORT)
    with pytest.raises(ValueError, match="air from the ports"):
        solve_guide(BUMP, mw.uniform(2.2), F[0], PORT)
    with pytest.raises(ValueError, match="reach"):
        solve_guide(BUMP, mw.uniform(), F[0], 9 * A, reach=8)
