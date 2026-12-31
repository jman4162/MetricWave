import sys

import numpy as np
import pytest

import metricwave as mw
from metricwave.interop.metaretrieval import palette, permittivity

F = 10e9


def test_numbers_need_no_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "metaretrieval", None)
    assert palette({"air": 1, "foam": 1.1 - 0.001j}, F) == {"air": 1, "foam": 1.1 - 0.001j}
    with pytest.raises(ImportError, match=r"metricwave\[materials\]"):
        permittivity(object(), F)


@pytest.mark.consumers
def test_dispersion_and_magnetism():
    mr = pytest.importorskip("metaretrieval")
    model = mr.Dispersion(2.2, (mr.Lorentz(0.5, 20e9, 1e9),))
    assert permittivity(model, F) == pytest.approx(complex(model(np.array([F]))[0]))
    assert permittivity(model, F).imag < 0
    with pytest.warns(UserWarning, match="taken as 1"):
        assert permittivity((mr.Dispersion(2.0), mr.Dispersion(1.04)), F) == 2.0
    with pytest.raises(ValueError, match="permittivities only"):
        permittivity((mr.Dispersion(2.0), mr.Dispersion(1.5)), F)


@pytest.mark.consumers
def test_retrieval_as_a_material_and_its_refusals():
    """A slab simulated and retrieved by MetaRetrieval becomes a palette entry."""
    mr = pytest.importorskip("metaretrieval")
    from metaretrieval.interop.dielectric import ExportRefused

    f = np.linspace(8e9, 12e9, 41)
    slab = mr.Stack([mr.Layer(3e-3, 2.94 * (1 - 0.0012j), 1.0)])
    result = mr.retrieve(slab.scattering(f, mr.TEM()), 3e-3)
    entries = palette({"air": 1.0, "retrieved": result}, F)
    assert entries["retrieved"] == pytest.approx(2.94 * (1 - 0.0012j), rel=1e-6)
    device = mw.quantize(mw.uniform(2.5), list(entries.values()))
    assert device(np.zeros((1, 3))).eps[0] == pytest.approx(entries["retrieved"])
    with pytest.raises(ExportRefused, match="outside the data"):
        permittivity(result, 14e9)
