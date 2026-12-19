"""Tests that keep the documentation's expensive examples from going stale.

The examples named ``run_*.py`` are solved only by ``make docs-full``, and what they
print and plot is committed, so a normal build of the documentation would not notice
them break.

Test cases:
- Each script still runs, its solves cut to a few steps
- The output committed for each was made by the script as it is now
"""

import dataclasses
import hashlib
import runpy
import urllib.error
from pathlib import Path

import pytest

import ember.solver

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "examples").glob("run_*.py"))


def test_there_are_examples():
    """The tests below would pass on none."""
    assert SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example_runs(script, monkeypatch):
    """Nothing the script calls has changed under it."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solve, n_solve = ember.solver.Solver.run, []

    def solve_briefly(self, grid):
        n_solve.append(self.n_step)
        return solve(dataclasses.replace(self, n_step=2, n_step_avg=1), grid)

    monkeypatch.setattr(ember.solver.Solver, "run", solve_briefly)
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        runpy.run_path(str(script))
    except urllib.error.URLError as error:
        pytest.skip(f"Could not download a mesh: {error}")
    finally:
        plt.close("all")
    assert n_solve


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example_output_is_of_this_script(script):
    """sphinx-gallery leaves a hash of each script it has run beside its output."""
    made = ROOT / "docs" / "auto_examples" / f"{script.name}.md5"
    now = hashlib.md5(script.read_text(encoding="utf-8").encode()).hexdigest()
    assert made.exists() and made.read_text() == now, (
        f"The output of {script.name} in the documentation is missing or out of date: "
        "run `make docs-full` and commit docs/auto_examples/run_*."
    )
