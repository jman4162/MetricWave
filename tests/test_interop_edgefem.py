"""EdgeFEM against the values fixed in tests/test_waveguide.py. The bars are those of the design."""

import sys

import numpy as np
import pytest

import metricwave as mw
from metricwave.interop.edgefem import GuideMesh
from metricwave.reference import solve_guide

A = 22.86e-3
BUMP = mw.WaveguideBump(A)
PROFILE = mw.scalar_profile(BUMP)
IDEAL = mw.cut(PROFILE, 3.5 * A)
TOP = 1 / (1 - 0.6 * np.pi / 4) ** 2
EIGHT = mw.cut(mw.quantize(PROFILE, np.linspace(1, TOP, 8)), 3.5 * A)


@pytest.fixture(scope="module")
def guide():
    pytest.importorskip("pyedgefem")
    pytest.importorskip("gmsh")
    return GuideMesh.build(BUMP, 4 * A, 1.4e-3)


@pytest.mark.consumers
@pytest.mark.parametrize(("frequency", "bare"), [(8.5e9, 0.889), (10e9, 0.335)])
def test_guide_against_coupled_modes(guide, frequency, bare):
    found = guide.solve(mw.uniform(), frequency)
    assert abs(found.s11) == pytest.approx(bare, abs=0.02)
    assert abs(found.absorbed) < 1e-3
    assert "EdgeFEM" in found.source
    assert abs(guide.solve(IDEAL, frequency).s11) < 0.03
    eight = solve_guide(BUMP, EIGHT, frequency, 4 * A)
    assert abs(guide.solve(EIGHT, frequency).s11) == pytest.approx(abs(eight.s11), abs=0.03)


@pytest.mark.consumers
def test_field_is_the_mapped_mode(guide):
    """The whole field of the device, not just its S-parameters, is that of the map."""
    f = 10e9
    rng = np.random.default_rng(5)
    n = 400
    virtual = np.stack(
        [rng.uniform(0.15, 0.85, n) * A, np.full(n, 2e-3), rng.uniform(-3, 3, n) * A], -1
    )
    x = BUMP.forward(virtual)
    e, result = guide.electric_field(IDEAL, f, x)
    assert np.isfinite(e).all()
    want = mw.transport(BUMP, mw.te10(f, A))(x).e[:, 1]
    # Port 1 sits at the virtual plane -(half_length + A), where the incident wave has phase zero.
    beta = np.sqrt(mw.wavenumber(f) ** 2 - (np.pi / A) ** 2)
    want = want * np.exp(-1j * beta * (4 * A + BUMP.added_length / 2))
    assert np.sqrt(np.mean(np.abs(e[:, 1] - want) ** 2)) < 0.08
    bare, _ = guide.electric_field(mw.uniform(), f, x)
    assert np.sqrt(np.mean(np.abs(bare[:, 1] - want) ** 2)) > 0.5
    assert np.abs(e[:, [0, 2]]).max() < 0.2
    outside, _ = guide.electric_field(IDEAL, f, [0.05 * A, 2e-3, 0])
    assert np.isnan(outside).all()
    assert abs(result.s11) < 0.03


@pytest.mark.consumers
def test_bad_fillings_and_sizes_are_refused(guide):
    with pytest.raises(ValueError, match="air at the ports"):
        guide.solve(mw.uniform(2.2), 10e9)
    with pytest.raises(ValueError, match="Hz"):
        guide.solve(IDEAL, 10)
    with pytest.raises(ValueError, match="element size"):
        GuideMesh.build(BUMP, 4 * A, 1.4)
    with pytest.raises(ValueError, match="two widths"):
        GuideMesh.build(BUMP, A, 1.4e-3)


def test_missing_package_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyedgefem", None)
    with pytest.raises(ImportError, match=r"metricwave\[edgefem\]"):
        GuideMesh.build(BUMP, 4 * A, 1.4e-3)
