"""Tests that keep the documentation's expensive examples from going stale.

The examples named ``run_*.py`` are solved only by ``make docs-full``, and what they
print and plot is committed, so a normal build of the documentation would not notice
them break.

Test cases:
- Each script still runs, its solves cut to a few steps
- The output committed for each was made by the script as it is now
- It was made with the solver's defaults as they are now
- A build that runs the examples reruns those made with other defaults, and no others
"""

import dataclasses
import hashlib
import importlib.util
import json
import runpy
import sys
import urllib.error
from pathlib import Path

import pytest

import ember.implicit
import ember.solver

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "examples").glob("run_*.py"))
MADE = ROOT / "docs" / "auto_examples"


def _load_extension():
    """The documentation's own extension, which is on no import path but its build's."""
    path = ROOT / "docs" / "_ext" / "example_defaults.py"
    spec = importlib.util.spec_from_file_location("example_defaults", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


example_defaults = _load_extension()


def test_there_are_examples():
    """The tests below would pass on none."""
    assert SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example_runs(script, monkeypatch):
    """Nothing the script calls has changed under it."""
    if sys.platform == "emscripten" and "fetch(" in script.read_text(encoding="utf-8"):
        pytest.skip("Pyodide has no TLS to download a mesh with")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_solve = []

    def shorten(solver, **settings):
        solve = solver.run

        def solve_briefly(self, grid):
            n_solve.append(self.n_step)
            return solve(dataclasses.replace(self, n_step=2, **settings), grid)

        monkeypatch.setattr(solver, "run", solve_briefly)

    shorten(ember.solver.Solver, n_step_avg=1)
    shorten(ember.implicit.ImplicitSolver, n_levels=0)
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
    made = MADE / f"{script.name}.md5"
    now = hashlib.md5(script.read_text(encoding="utf-8").encode()).hexdigest()
    assert made.exists() and made.read_text() == now, (
        f"The output of {script.name} in the documentation is missing or out of date: "
        "run `make docs-full` and commit docs/auto_examples/run_*."
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_example_output_is_of_these_defaults(script):
    """The scripts leave most settings alone, so a new default changes their output."""
    made = example_defaults.read_record(MADE, script)
    assert made is not None, f"No solver settings recorded for {script.name}."
    # Through JSON, as the record went
    now = json.loads(json.dumps(example_defaults.solver_defaults(script)))
    assert now, f"{script.name} makes no solver that is known of."
    assert made.keys() == now.keys(), f"{script.name} now makes other solvers."
    changed = [
        f"{kind}.{key}: {made[kind].get(key)} -> {now[kind].get(key)}"
        for kind in now
        for key in sorted(made[kind].keys() | now[kind].keys())
        if made[kind].get(key, "absent") != now[kind].get(key, "absent")
    ]
    assert not changed, (
        f"The output of {script.name} in the documentation was made with other solver "
        f"defaults ({', '.join(changed)}): run `make docs-full` and commit "
        "docs/auto_examples/run_*."
    )


@pytest.mark.parametrize(
    "call, kind", [("Solver()", "solver"), ("ImplicitSolver()", "implicit_solver")]
)
def test_changed_default_reruns_example(call, kind, tmp_path, monkeypatch):
    """A build drops the hash of what it must rerun, and records what has been run."""
    script = tmp_path / "run_it.py"
    script.write_text(f"{call}\n")
    hashed = tmp_path / "run_it.py.md5"
    # Of the text, as sphinx-gallery does: Windows writes another line ending
    digest = hashlib.md5(script.read_text(encoding="utf-8").encode()).hexdigest()

    hashed.write_text(digest)
    example_defaults.write_records(tmp_path, [script])
    example_defaults.drop_stale(tmp_path, [script])
    assert hashed.exists()

    defaults = example_defaults.solver_defaults(script)
    assert list(defaults) == [kind, kind.replace("solver", "soft")]
    defaults[kind]["cfl"] += 1.0
    monkeypatch.setattr(example_defaults, "solver_defaults", lambda script: defaults)
    example_defaults.drop_stale(tmp_path, [script])
    assert not hashed.exists()

    # Not run through, so the record stays that of the output there is
    example_defaults.write_records(tmp_path, [script])
    assert example_defaults.read_record(tmp_path, script) != defaults
    hashed.write_text(digest)
    example_defaults.write_records(tmp_path, [script])
    assert example_defaults.read_record(tmp_path, script) == defaults
