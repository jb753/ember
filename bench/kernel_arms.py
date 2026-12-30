"""What the harness times: the hot kernels of a time step, called as the solver does.

Each arm is one call through :class:`ember.grid.Grid` or the solver, so what it times is
what ships, and a change to a kernel's arguments does not break it. A competing version is
a build of its own, swapped in by ``run_so_ab.sh``.
"""

import numpy as np

import ember.solver
from ember.cases import build_duct_grid

# 20 MB of L3 a socket on the machine this was written for
FLUSH_MB = 48
_flush = None


def flush_llc():
    """Stream a buffer past the last cache, so that nothing of the call before is left."""
    global _flush
    if _flush is None:
        _flush = np.ones(FLUSH_MB * 1024 * 1024 // 4, dtype=np.float32)
    _flush += 1.0


def build_case(ncell, periodic_k=None):
    """A duct with all that the kernels read filled in, after two steps of a march."""
    grid = build_duct_grid(ncell, periodic_k=periodic_k)
    ember.solver.Solver(n_step=2, n_step_log=10**9, n_step_avg=0, cfl=1.0).run(grid)
    return grid


def callers(grid):
    """For each arm, what to time and what to do untimed before it, or None."""
    conf = ember.solver.Solver(n_step=1, lag_mgrid=0.0)
    grid.update_residual(conf.sf_resid, sum_cells=True)
    start = [block.conserved_nd.copy(order="F") for block in grid]
    for block, cons in zip(grid, start, strict=True):
        block.store[...] = cons

    def restore():
        # The smoothing works in place
        for block, cons in zip(grid, start, strict=True):
            block.conserved_nd[...] = cons

    return {
        "residual": (lambda: grid.update_residual(conf.sf_resid), None),
        "unsmoothed": (lambda: grid.update_residual(0.0), None),
        "stage": (lambda: ember.solver._advance_rk_stage_mg(grid, conf, 0, 0), None),
        "viscous": (lambda: grid.update_sources(False), None),
        "smooth": (lambda: grid.smooth(0.01, 0.002), restore),
    }
