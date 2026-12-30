import numpy as np
import pytest

import metricwave as mw


def test_constants():
    impedance = mw.conventions.ETA0
    assert impedance == pytest.approx(376.730, abs=1e-3)
    assert mw.wavenumber(10e9) == pytest.approx(209.58, abs=0.01)
    assert mw.__version__ == "0.1.0"


def test_physics_convention_conjugates():
    np.testing.assert_array_equal(mw.from_physics_convention([2 + 0.1j]), [2 - 0.1j])
