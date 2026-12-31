"""Grid.smooth, and so the solver, refuses blocks too thin for its kernels.

The smoothing kernels need 5 nodes in every direction and Fortran-stop on
fewer, which ends the Python process with exit code 0 and no exception. Without
the guard that would take pytest down too, so the refusal is checked in a
subprocess.

- test_a_block_under_five_nodes_across_is_refused: 3 nodes across the
  span raises, smoothed directly or by a run, with both smoothers (the duct builder takes odd counts only, so
  not 4, and its inlet refuses 3 across the pitch itself)
- test_five_nodes_across_runs: the smallest block allowed marches
"""

import subprocess
import sys

import pytest

import ember.solver
from ember.cases import build_duct_grid

NCELL = 10_000

_SCRIPT = """
import ember.solver
from ember.cases import build_duct_grid

grid = build_duct_grid({ncell}, nj=3, nk=17)
conf = ember.solver.Solver(
    n_step=2, n_step_log=1, n_step_avg=1, cfl=0.4, n_stage=0, n_levels=0,
    adaptive_smoothing={adaptive},
)
try:
    {call}
except ValueError as err:
    print("REFUSED", err)
"""


@pytest.mark.skipif(sys.platform == "emscripten", reason="Pyodide has no subprocesses")
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(
    "call",
    ["conf.run(grid)", "grid.smooth(0.01, 0.005, adaptive=conf.adaptive_smoothing)"],
    ids=["run", "smooth"],
)
def test_a_block_under_five_nodes_across_is_refused(call, adaptive):
    script = _SCRIPT.format(ncell=NCELL, adaptive=adaptive, call=call)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert "REFUSED" in proc.stdout, proc.stdout + proc.stderr
    assert "at least 5 nodes" in proc.stdout


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(("nj", "nk"), [(5, 17), (17, 5)])
def test_five_nodes_across_runs(nj, nk, adaptive):
    grid = build_duct_grid(NCELL, nj=nj, nk=nk)
    conf = ember.solver.Solver(
        n_step=2,
        n_step_log=1,
        n_step_avg=1,
        cfl=0.4,
        n_stage=0,
        n_levels=0,
        adaptive_smoothing=adaptive,
    )
    assert not conf.run(grid).diverged
