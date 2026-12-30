import json
import sys

import numpy as np
import pytest

import metricwave as mw
from metricwave.io import load_medium, save_medium
from metricwave.study import Evidence, GapStudy, Row, load_study

A = 22.86e-3
BUMP = mw.WaveguideBump(A)


@pytest.fixture(scope="module")
def bump_study():
    import waveguide_bump

    return waveguide_bump.study()


def test_example_tells_the_devices_apart(bump_study):
    at_10 = {r.rung: r.values for r in bump_study.select(frequency=10e9)}
    assert at_10["graded device"]["|S11|"] < 0.003
    assert (
        at_10["stock laminates"]["|S11|"]
        > at_10["bare bump"]["|S11|"]
        > at_10["8 equal levels"]["|S11|"]
    )
    assert at_10["stock laminates"]["absorbed"] == pytest.approx(0.0156, abs=5e-4)
    assert {r.evidence for r in bump_study.rows} == {Evidence.MODEL}


def test_round_trip(bump_study, tmp_path):
    bump_study.save(tmp_path / "s.json")
    back = load_study(tmp_path / "s.json")
    assert back == bump_study
    assert back.versions["metricwave"] == mw.__version__
    body = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    body["schema"] = "metricwave.study/2"
    (tmp_path / "s.json").write_text(json.dumps(body))
    with pytest.raises(ValueError, match="study/1"):
        load_study(tmp_path / "s.json")


def test_table_shows_absorbed_power_next_to_reflection(bump_study):
    header = bump_study.table().split("\n")[0]
    assert header == r"| Device | GHz | \|S11\| | \|S21\| | absorbed | Evidence | Source |"
    with pytest.raises(ValueError, match="absorbed"):
        Row("x", 1e9, {"|S11|": 0.1}, Evidence.MODEL, "test")
    with pytest.raises(ValueError, match="finite"):
        Row("x", 1e9, {"width": np.nan}, Evidence.MODEL, "test")
    with pytest.raises(ValueError, match="measured"):
        Row("x", 1e9, {}, "measured", "test")


def test_cylinder_example():
    import cylinder_shell

    width = {r.rung: r.values["width / bare"] for r in cylinder_shell.study().rows}
    assert width["full tensors"] == pytest.approx(width["virtual core alone"], rel=1e-6)
    assert width["full tensors"] == pytest.approx(0.0318, abs=1e-4)
    assert width["reduced tensors"] == pytest.approx(0.27597, abs=2e-5)


def test_medium_file(tmp_path):
    medium = mw.transform_medium(BUMP, BUMP.forward([[0.01, 0, 0], [0.02, 0, 0.01]]), eps=2 - 0.1j)
    save_medium(medium, tmp_path / "m.npz")
    back = load_medium(tmp_path / "m.npz")
    for name in ("points", "eps", "mu"):
        np.testing.assert_array_equal(getattr(back, name), getattr(medium, name))
    np.savez(tmp_path / "other.npz", points=medium.points)
    with pytest.raises(ValueError, match="medium/1"):
        load_medium(tmp_path / "other.npz")
    np.savez(tmp_path / "sign.npz", schema="metricwave.medium/1", convention="exp(-iwt)")
    with pytest.raises(ValueError, match="exp"):
        load_medium(tmp_path / "sign.npz")
    with pytest.raises(ValueError, match="npz"):
        save_medium(medium, tmp_path / "m.txt")


def test_figures(bump_study):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from metricwave import viz

    top, bottom = viz.spaces(BUMP, np.linspace(0, A, 5), np.linspace(-2 * A, 2 * A, 9))
    assert bottom.get_xlabel() == "z (mm)"
    assert max(line.get_xdata().max() for line in top.lines) == pytest.approx(2 * A * 1e3)
    ax = viz.permittivity(BUMP, mw.scalar_profile(BUMP), 2 * A)
    assert ax.get_ylabel() == "x (mm)"
    points = viz.section(BUMP, 2 * A, (11, 41))
    viz.electric_field(points, mw.transport(BUMP, mw.te10(10e9, A))(points).e[..., 1])
    solved = [Row(r.rung, r.frequency, r.values, Evidence.SOLVED, "test") for r in bump_study.rows]
    both = GapStudy("t", (), (*bump_study.rows, *solved))
    panels = viz.gap(both, "|S11|")
    assert [ax.get_title(loc="left") for ax in panels] == ["8.5 GHz", "10 GHz", "12 GHz"]
    assert len(panels[0].figure.legends) == 1
    texts = [t.get_text() for t in panels[1].texts]
    assert "1.6% absorbed" in texts[-1]
    assert "absorbed" not in texts[0]
    with pytest.raises(ValueError, match="width"):
        viz.gap(both, "width")
    for number in plt.get_fignums():
        plt.figure(number).canvas.draw()
    plt.close("all")


def test_missing_matplotlib_names_the_extra(monkeypatch):
    from metricwave import viz

    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"metricwave\[viz\]"):
        viz.permittivity(BUMP, mw.uniform(), A)
