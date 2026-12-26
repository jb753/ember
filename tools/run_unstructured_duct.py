#!/usr/bin/env -S uv run
"""Inviscid square duct on an unstructured mesh, or on the structured one it is from.

Runs the duct of ``ember.cases.build_duct_grid`` and reports the time per node per
step and the state of convergence. The solvers are:

- ``tet``: unstructured, every hexahedral cell split into six tetrahedra
- ``hex``: unstructured, on the hexahedra as they are
- ``struct``: structured, stripped to what the unstructured one has, that is
  Runge-Kutta or scree and constant smoothing
- ``struct-default``: structured with its own defaults, on inviscid flow
"""

import argparse
import sys
import time

import numpy as np

import ember.solver
from ember.cases import build_duct_grid
from ember.unstructured import UnstructuredBlock
from ember.unstructured_solver import Inlet, Outlet, UnstructuredSolver


SOLVERS = ("tet", "hex", "struct", "struct-default")


def unstructured_duct(grid, split):
    """The duct of :func:`ember.cases.build_duct_grid` as an unstructured volume, of
    tetrahedra if `split` or else hexahedra."""
    block = grid[0]
    inlet, outlet = block.patches["inlet"], block.patches["outlet"]
    fluid = block.fluid
    # The stagnation state the inlet prescribes, uniform over it
    rho, u = fluid.set_h_s(np.mean(inlet.ho_nd), np.mean(inlet.s_nd))
    out = UnstructuredBlock.from_structured(block, split=split)
    out.bconds["i0"] = Inlet(
        Po=float(fluid.get_P(rho, u) * fluid.P_ref),
        To=float(fluid.get_T(rho, u) * fluid.T_ref),
    )
    out.bconds["i1"] = Outlet(P=float(np.mean(outlet.P)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver", choices=SOLVERS, default="tet")
    p.add_argument("--ncell", type=int, default=1_000_000, help="Hexahedral cells")
    p.add_argument("--n-step", type=int, default=100)
    p.add_argument("--n-step-log", type=int, default=50)
    p.add_argument("--n-stage", type=int, default=4, help="0 for scree")
    p.add_argument("--cfl", type=float, help="Default: that of the solver")
    p.add_argument("--sf4", type=float, default=0.008)
    p.add_argument("--sf2", type=float, default=0.002)
    p.add_argument("--adaptive", action="store_true", help="Smoothing by default")
    p.add_argument("--sf-resid", type=float, help="Default: that of the solver")
    p.add_argument("--n-levels", type=int, help="Default: that of the solver")
    p.add_argument("--fac-mgrid", type=float, help="Default: that of the solver")
    p.add_argument("--uniform", action="store_true", help="Do not cluster to walls")
    args = p.parse_args()

    grid = build_duct_grid(args.ncell, cluster=not args.uniform)
    n_node = grid.size
    kwargs = {"n_step": args.n_step, "n_step_log": args.n_step_log}
    for key in ("cfl", "sf_resid", "n_levels", "fac_mgrid"):
        if getattr(args, key) is not None:
            kwargs[key] = getattr(args, key)
    if args.solver != "struct-default":
        kwargs["n_stage"] = args.n_stage
        if not args.adaptive:
            kwargs |= {"sf4": args.sf4, "sf2": args.sf2, "adaptive_smoothing": False}

    t0 = time.perf_counter()
    if args.solver in ("tet", "hex"):
        case = unstructured_duct(grid, split=args.solver == "tet")
        solver = UnstructuredSolver(**kwargs)
        print(f"{n_node} nodes, {case.n_cell} cells, {case.n_face} faces")
    else:
        if args.solver == "struct":
            kwargs = {"n_levels": 0, "sf_resid": 0.0, **kwargs}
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
