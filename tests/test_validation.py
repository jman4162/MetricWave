"""The bars of docs/validation.md, measured again."""

import pytest


def test_theory_bars():
    import validation

    missed = [bar for bar in validation.theory() if not bar.met]
    assert missed == []


@pytest.mark.slow
@pytest.mark.consumers
def test_edgefem_bars():
    pytest.importorskip("pyedgefem")
    pytest.importorskip("gmsh")
    import validation

    bars, _ = validation.edgefem()
    assert len(bars) == 5
    assert [bar for bar in bars if not bar.met] == []
