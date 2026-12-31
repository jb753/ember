"""Time ember and SU2 to a settled loss on a turbine, from the same initial guess.

    python benchmarks/lisa.py /path/to/SU2_CFD

The case is the one-and-a-half stage LISA turbine of ``examples/run_stage.py``: the
same mesh, boundary conditions and guess for both solvers. It needs matplotlib, the
plugin at https://github.com/jb753/ember-cfd-su2, and SU2 v8.5.0 built with OpenMP and
with the patch from there. Its option ``-Denable-mixedprec=true`` makes it about 20% faster.
Results are discussed in ``docs/benchmarks.rst``.

Loss is the entropy rise through the machine. It has settled once it is within a
tolerance of its converged value, and stays so to the end of the run. Each solver is
held to its own converged value, the mean over the last quarter of its records, as the
two do not agree on it exactly.

ember is marched until it stops by itself, and then for 500 steps more to find that
value. Its times are of the whole call to ``run``, with the start on a coarser grid.
Those of SU2 are from its first step, without the reading of its files.

SU2 holds the outlet pressure at mid-span and ember holds it at the hub, so SU2 is
given the pressure that ember found at mid-span.
"""

import argparse
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("su2", help="path to SU2_CFD")
parser.add_argument("--threads", type=int, default=8, help="for each solver")
parser.add_argument("--cfl", type=float, default=200.0, help="CFL number of SU2")
parser.add_argument("--steps", type=int, default=400, help="steps of SU2")
parser.add_argument("--workdir", default="lisa_su2", help="for the files of SU2")
parser.add_argument("--figure", default="lisa.pdf", help="file to plot to")
args = parser.parse_args()

# Read when ember is imported
os.environ["OMP_NUM_THREADS"] = str(args.threads)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import ember.fluid  # noqa: E402
import ember.grid  # noqa: E402
import ember.patch  # noqa: E402
from ember.cases import fetch  # noqa: E402
from ember.implicit import ImplicitSolver  # noqa: E402
from ember.plugins.su2 import SU2Solver  # noqa: E402

TOLERANCES = (0.05, 0.02, 0.01)


def build_grid():
    """The turbine and its initial guess, as explained in examples/run_stage.py."""
    n_block = (8, 10, 8)
    grid = ember.grid.Grid.read_plot3d(
        fetch("lisa.p3d"), fetch("lisa.fvbnd"), Nb=np.repeat((36, 54, 36), n_block)
    )
    ends = np.cumsum((0, *n_block))
    rows = [grid[a:b] for a, b in zip(ends, ends[1:])]
    for block in rows[1]:
        block.patches.append(ember.patch.RotatingPatch(j=-1))
        block.patches[-1].set_Omega(0.0)
        block.set_Omega(2700.0 * 2.0 * np.pi / 60.0)

    # Mean line, at the inlet and the exit of each row
    P = np.array([138.2e3, 117.4e3, 100.3e3, 87.5e3])
    T = np.array([326.9, 312.0, 303.2, 291.5])
    Vx = np.array([49.5, 55.6, 63.3, 69.7])
    Vt = np.array([0.0, 171.2, -43.0, 156.6])

    cp, gamma = 1005.0, 1.4
    Rgas = cp * (gamma - 1.0) / gamma
    fluid = ember.fluid.PerfectFluid(cp=cp, gamma=gamma, mu=1.95e-5, Pr=0.72)
    fluid = fluid.change_datum(P.mean(), T.mean())
    fluid = fluid.change_ref((P / (Rgas * T)).mean(), np.hypot(Vx, Vt).mean(), Rgas)
    grid.set_fluid(fluid)
    grid.set_L_ref(0.05)
    grid.calculate_wdist(limit_pitch=0.03)

    Po1, To1 = 1.4e5, 328.15
    (inlet,), (outlet,) = grid.patches.inlet, grid.patches.outlet
    d_wall = np.minimum(inlet.spf, 1.0 - inlet.spf)
    deficit = 0.005 * np.clip(1.0 - d_wall / 0.2, 0.0, 1.0) ** 2
    inlet.set_Po_To(Po1 * (1.0 - deficit[None, :, None]), To1)
    inlet.set_Alpha(0.0)
    inlet.set_Beta(0.0)
    outlet.set_P(Po1 / 1.64)
    outlet.set_adjustment(radial_equilibrium=True)

    x_edge = []
    for row in rows:
        x_edge.extend((row[0].x[:, :, 0].min(), row[0].x[:, :, 0].max()))
    station = [0, 1, 1, 2, 2, 3]
    for block in grid:
        P_block, T_block, Vx_block, Vt_block = (
            np.interp(block.x, x_edge, value[station]) for value in (P, T, Vx, Vt)
        )
        block.set_P_T(P_block, T_block)
        block.set_Vx(Vx_block)
        block.set_Vr(0.0)
        block.set_Vt(Vt_block)
        # ember finds this from the flow, but SU2 starts from it, and diverges from less
        block.set_mu_turb(np.full(block.shape, 100.0 * np.mean(block.mu), dtype="f4"))
    return grid


def run(solver, grid, workdir=None):
    """March, and return the history and the wall time of the whole call [s]."""
    start = time.perf_counter()
    history = solver.run(grid, workdir)
    if history.diverged:
        raise SystemExit(f"{type(solver).__name__} diverged")
    return history, time.perf_counter() - start


def monitors(history):
    """Time [s], and mass flow, stagnation enthalpy and entropy at each station."""
    values = history.time / 1e3, history.mdot_nd, history.ho_nd, history.s_nd
    return [np.array(value, dtype=float) for value in values]


def race_ember(grid):
    """Monitors of a march that stops by itself, and of 500 steps more."""
    marches, start = [], 0.0
    for solver in (
        ImplicitSolver(n_step=1000),
        ImplicitSolver(n_step=500, tol_settle=0.0).restart(),
    ):
        history, wall = run(solver, grid)
        t, *flow = monitors(history)
        # The history's clock starts after the march on the coarser grid
        marches.append([start + wall - t[-1] + t, *flow])
        start += wall
        print(f"ember: {int(history.i_step[-1])} steps in {wall:.1f} s", flush=True)
    return [np.concatenate(parts) for parts in zip(*marches)]


def race_su2(grid):
    """Monitors of a march of SU2."""
    solver = SU2Solver(
        executable=args.su2, n_threads=args.threads, cfl=args.cfl, n_step=args.steps
    )
    history, wall = run(solver, grid, args.workdir)
    print(f"SU2: {int(history.i_step[-1])} steps in {wall:.1f} s", flush=True)
    return monitors(history)


def converged(values):
    """Mean over the last quarter of the records."""
    return values[-(len(values) // 4) :].mean(axis=0)


def settling_time(t, loss, tol):
    """First time after which loss stays within `tol` of its converged value."""
    outside = np.flatnonzero(np.abs(loss / converged(loss) - 1.0) > tol)
    if not len(outside):
        return t[0]
    return t[outside[-1] + 1] if outside[-1] + 1 < len(t) else np.nan


ember_grid = build_grid()
results = {"ember": race_ember(ember_grid)}

su2_grid = build_grid()
P = ember_grid.patches.outlet[0].P[0]  # From hub to casing
su2_grid.patches.outlet[0].set_P(float(P[P.shape[0] // 2, 0]))
results["SU2"] = race_su2(su2_grid)

print(f"\nWall time to settle [s], {args.threads} threads    ember     SU2   ratio")
loss = {name: s[:, -1] - s[:, 0] for name, (t, mdot, ho, s) in results.items()}
for tol in TOLERANCES:
    a, b = (settling_time(results[k][0], loss[k], tol) for k in results)
    print(f"Loss within {tol:4.0%}                       {a:7.1f} {b:7.1f} {b / a:7.1f}")

fluid, L_ref = ember_grid[0].fluid, ember_grid[0].L_ref
table = []
for t, mdot, ho, s in results.values():
    mdot, ho, s = (converged(value) for value in (mdot, ho, s))
    ds = (s[1::2] - s[::2]) * fluid.Rgas_ref
    table.append(
        [mdot[-1] * fluid.rhoV_ref * L_ref**2, (ho[0] - ho[-1]) * fluid.u_ref / 1e3, *ds]
    )
names = ["Mass flow [kg/s]", "Work [kJ/kg]"]
names += [f"Entropy rise, {row} [J/kg/K]" for row in ("stator 1", "rotor", "stator 2")]
print("\nConverged values                       ember     SU2")
for name, a, b in zip(names, *table):
    print(f"{name:36s} {a:7.3f} {b:7.3f} {b / a - 1.0:+7.1%}")

fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
for name, color in (("SU2", "0.55"), ("ember", "C1")):
    ax.plot(results[name][0], loss[name] / converged(loss[name]), color=color, label=name)
ax.axhspan(0.99, 1.01, color="0.9", zorder=0, label="Within 1%")
ax.set_ylim(0.6, 1.4)
ax.set_xlim(0.0, 250.0)
ax.set_xlabel(f"Wall time on {args.threads} cores [s]")
ax.set_ylabel("Loss / converged loss")
ax.legend()
fig.savefig(args.figure)
print(f"\nPlotted to {Path(args.figure).resolve()}")
