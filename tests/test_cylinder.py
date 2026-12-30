import numpy as np
import pytest

import metricwave as mw
from metricwave.reference import pec_scattering, shell_scattering

INNER, OUTER = 0.05, 0.1
K0 = 4 * np.pi / OUTER
BARE = pec_scattering(INNER, K0)


@pytest.mark.parametrize("ratio", [0.3, 0.1, 0.03, 0.01])
def test_a_shell_looks_like_its_virtual_core(ratio):
    """The tensors go through an equation that does not know the transformation rule."""
    core = ratio * INNER
    shell = mw.RadialShell(INNER, OUTER, core)
    found = shell_scattering(lambda x: mw.transform_medium(shell, x), INNER, OUTER, K0)
    exact = pec_scattering(core, K0, len(found.coefficients))
    assert found.width == pytest.approx(exact.width, rel=1e-6)
    np.testing.assert_allclose(found.coefficients, exact.coefficients, atol=1e-7)


def test_air_in_the_shell_changes_nothing():
    air = shell_scattering(lambda x: mw.transform_medium(mw.Affine(np.eye(3)), x), INNER, OUTER, K0)
    assert air.width == pytest.approx(BARE.width, rel=1e-8)


def reduced(x):
    """Textbook reduced set for E along z, from the ideal map with a core of zero."""
    r = np.hypot(x[..., 0], x[..., 1])
    radial = np.stack([x[..., 0] / r, x[..., 1] / r, 0 * r], -1)
    outer = radial[..., :, None] * radial[..., None, :]
    mu_r = np.maximum(((r - INNER) / r) ** 2, 1e-9)[..., None, None]
    return mw.Medium(
        x,
        (OUTER / (OUTER - INNER)) ** 2 * np.ones_like(mu_r) * np.eye(3),
        np.eye(3) + (mu_r - 1) * outer,
    )


def test_reduced_parameters_still_scatter():
    """0.275965 also comes from a series start at the wall, E ~ (r - a)^s with s(s - 1) = m^2."""
    width = shell_scattering(reduced, INNER, OUTER, K0).width / BARE.width
    assert width == pytest.approx(0.275965, abs=2e-5)


def test_media_without_the_symmetry_are_refused():
    tilted = mw.transform_medium
    turn = mw.Affine([[1, 0, 0.2], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="not diagonal"):
        shell_scattering(lambda x: tilted(turn, x), INNER, OUTER, K0)
    stretch = mw.Affine(np.diag([1.2, 1, 1]))
    with pytest.raises(ValueError, match="rotational symmetry"):
        shell_scattering(lambda x: tilted(stretch, x), INNER, OUTER, K0)
    with pytest.raises(ValueError, match="inner < outer"):
        shell_scattering(reduced, OUTER, INNER, K0)
