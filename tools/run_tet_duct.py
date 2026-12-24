#!/usr/bin/env -S uv run
"""Inviscid square duct on tetrahedra, or on the hexahedra they are split from.

Runs the duct of ``ember.cases.build_duct_grid`` with ``ember.tet_solver.TetSolver``,
every hexahedral cell split into six tetrahedra, or with the structured solver on
the same nodes, and reports the time per node per step and the state of
convergence. ``--solver hex`` strips the structured solver to what the tetrahedral
one has: Runge-Kutta or scree, and constant smoothing. ``--solver hex-default`` runs
it with its own defaults, on inviscid flow.
"""

import argparse
import sys
import time

import numpy as np

import ember.solver
from ember.cases import build_duct_grid
from ember.tet_solver import Inlet, Outlet, TetSolver
from ember.unstructured import UnstructuredBlock


def split_duct(grid):
    """The duct of :func:`ember.cases.build_duct_grid` as a volume of tetrahedra."""
    block = grid[0]
    inlet, outlet = block.patches["inlet"], block.patches["outlet"]
    fluid = block.fluid
    # The stagnation state the inlet prescribes, uniform over it
    rho, u = fluid.set_h_s(np.mean(inlet.ho_nd), np.mean(inlet.s_nd))
    tets = UnstructuredBlock.from_structured(block)
    tets.bconds["i0"] = Inlet(
        Po=float(fluid.get_P(rho, u) * fluid.P_ref),
        To=float(fluid.get_T(rho, u) * fluid.T_ref),
    )
    tets.bconds["i1"] = Outlet(P=float(np.mean(outlet.P)))
    return tets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver", choices=("tet", "hex", "hex-default"), default="tet")
    p.add_argument("--ncell", type=int, default=1_000_000, help="Hexahedral cells")
    p.add_argument("--n-step", type=int, default=100)
    p.add_argument("--n-step-log", type=int, default=50)
    p.add_argument("--n-stage", type=int, default=4, help="0 for scree")
    p.add_argument("--cfl", type=float, help="Default: that of the solver")
    p.add_argument("--sf4", type=float, default=0.008)
    p.add_argument("--sf2", type=float, default=0.002)
    p.add_argument("--uniform", action="store_true", help="Do not cluster to walls")
    args = p.parse_args()

    grid = build_duct_grid(args.ncell, cluster=not args.uniform)
    n_node = grid.size
    kwargs = {"n_step": args.n_step, "n_step_log": args.n_step_log}
    if args.cfl is not None:
        kwargs["cfl"] = args.cfl
    if args.solver != "hex-default":
        kwargs |= {"n_stage": args.n_stage, "sf4": args.sf4, "sf2": args.sf2}

    t0 = time.perf_counter()
    if args.solver == "tet":
        case, solver = split_duct(grid), TetSolver(**kwargs)
        print(f"{n_node} nodes, {case.n_cell} tetrahedra, {case.n_face} faces")
    else:
        if args.solver == "hex":
            kwargs |= {"n_levels": 0, "sf_resid": 0.0, "adaptive_smoothing": False}
        case, solver = grid, ember.solver.Solver(inviscid=True, **kwargs)
        print(f"{n_node} nodes, shape {grid[0].shape}")
    print(f"{time.perf_counter() - t0:.1f} s to set up")
    print(solver)

    hist = solver.run(case)
    if hist.diverged:
        print(f"Diverged after {hist.i_log + 1} records")
        sys.exit(1)
    # From record to record, which leaves out what each run sets up
    if hist.i_log > 0:
        ms = float(hist.time[-1] - hist.time[0]) / float(hist.i_step[-1])
        print(f"{ms:.1f} ms/step, {1e3 * ms / n_node:.3f} us/node/step")
    print("step      change in rhoe  mass flow error  entropy rise")
    for i in range(hist.i_log + 1):
        print(
            f"{int(hist.i_step[i]):<9d} {hist.residual[i, 4]:<15.3e} "
            f"{hist.err_mdot[i]:<+16.3e} {hist.zeta[i]:+.3e}"
        )


if __name__ == "__main__":
    main()
