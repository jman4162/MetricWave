"""Run the code in the README and the docs, and compare what it prints with its comments."""

import contextlib
import io
import re
from pathlib import Path

import pytest

import metricwave as mw

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.consumers


def blocks(name):
    return re.findall(r"```python\n(.*?)```", (ROOT / name).read_text(encoding="utf-8"), re.DOTALL)


@pytest.mark.parametrize("name", ["README.md", "docs/integration.md"])
def test_code_prints_what_it_says(name):
    scope = {}
    found = blocks(name)
    assert found
    for code in found:
        for package in ("edgefem", "metaretrieval"):
            if f"interop.{package}" in code:
                pytest.importorskip({"edgefem": "pyedgefem"}.get(package, package))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, name, "exec"), scope)  # noqa: S102
        promised = re.findall(r"^ *print\(.*\)  # (.*)$", code, re.MULTILINE)
        assert out.getvalue().splitlines() == promised


def test_version_is_the_same_everywhere():
    for name, pattern in (
        ("CITATION.cff", r"^version: (.+)$"),
        ("CHANGELOG.md", r"^## (\S+)"),
        ("pyproject.toml", r'^version = "(.+)"$'),
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert re.search(pattern, text, re.MULTILINE).group(1) == mw.__version__


def test_no_bar_is_missed_in_the_published_page():
    page = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8")
    assert page.count("| yes |") == 10
    assert "**no**" not in page
