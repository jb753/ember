r"""
Turbine stage
=============

A one-and-a-half stage axial turbine: a stator, a rotor with a gap over its tips,
and a second stator. The mesh is read from files, as it would be from another
program, and what they cannot hold is added: numbers of blades, rotation, the
working fluid and the operating point.

The case is the LISA research turbine at ETH Zurich, at the design point given by
Behr (Diss. ETH No. 17283, 2007).
"""

import matplotlib.pyplot as plt
import numpy as np

import ember.average
import ember.cut
import ember.fluid
import ember.grid
import ember.patch
import ember.solver
from ember.cases import fetch

# %%
# Reading the mesh
# ----------------
#
# The coordinates are in a Plot3D file, and a list of which faces are inlets, outlets,
# mixing planes and periodic in an FVBND file. Both are downloaded the first time.
#
# Neither says how many blades there are, which sets the pitch each
# passage repeats over, so we give that for every block. The stators have eight
# blocks each and the rotor ten, the last two of them filling its tip gap.

n_blade = (36, 54, 36)
n_block = (8, 10, 8)

grid = ember.grid.Grid.read_plot3d(
    fetch("lisa.p3d"), fetch("lisa.fvbnd"), Nb=np.repeat(n_blade, n_block)
)

ends = np.cumsum((0, *n_block))
stator1, rotor, stator2 = (grid[a:b] for a, b in zip(ends, ends[1:]))
print(f"{sum(block.size for block in grid)} nodes in {len(grid)} blocks")

# %%
# In each row the first block is an O-mesh wrapped round the blade, whose surface is
# where its last index is zero. Here are the three blades at mid-span.

fig, ax = plt.subplots()
for row in (stator1, rotor, stator2):
    O = row[0]
    j = O.nj // 2
    ax.plot(O.x[:, j, 0], O.r[:, j, 0] * O.t[:, j, 0])
ax.set_aspect("equal")
ax.set_xlabel("Axial distance [m]")
ax.set_ylabel("Tangential distance [m]")
plt.show()

# %%
# Rotation
# --------
#
# Every block is solved in a frame that turns at its own angular velocity, and its
# walls turn with it. The casing over the rotor does not, so it needs a patch that
# says so.

Omega = 2700.0 * 2.0 * np.pi / 60.0  # Rotor angular velocity [rad/s]

for block in rotor:
    block.patches.append(ember.patch.RotatingPatch(j=-1))
    block.patches[-1].set_Omega(0.0)
    block.set_Omega(Omega)

# %%
# Mean line
# ---------
#
# The design gives the flow at four stations: the inlet, and the exit of each row.
# We use it to choose the scales of the fluid, and to guess the flow field.

P = np.array([138.2e3, 117.4e3, 100.3e3, 87.5e3])  # Static pressure [Pa]
T = np.array([326.9, 312.0, 303.2, 291.5])  # Static temperature [K]
Vx = np.array([49.5, 55.6, 63.3, 69.7])  # Axial velocity [m/s]
Vt = np.array([0.0, 171.2, -43.0, 156.6])  # Tangential velocity [m/s]

cp, gamma = 1005.0, 1.4
Rgas = cp * (gamma - 1.0) / gamma

fluid = ember.fluid.PerfectFluid(cp=cp, gamma=gamma, mu=1.95e-5, Pr=0.72)
fluid = fluid.change_datum(P.mean(), T.mean())
fluid = fluid.change_ref((P / (Rgas * T)).mean(), np.hypot(Vx, Vt).mean(), Rgas)
grid.set_fluid(fluid)
grid.set_L_ref(0.05)

# %%
# The turbulence model needs the distance to the nearest wall, capped at 3% of the
# blade pitch.

grid.calculate_wdist(limit_pitch=0.03)

# %%
# Boundary conditions
# -------------------
#
# Air enters along the axis, with a little less stagnation pressure in the boundary
# layers over the fifth of the span next to the hub and the casing.

Po1, To1 = 1.4e5, 328.15  # Inlet stagnation pressure [Pa] and temperature [K]

(inlet,), (outlet,) = grid.patches.inlet, grid.patches.outlet

d_wall = np.minimum(inlet.spf, 1.0 - inlet.spf)  # Span fraction from the nearer wall
deficit = 0.005 * np.clip(1.0 - d_wall / 0.2, 0.0, 1.0) ** 2
inlet.set_Po_To(Po1 * (1.0 - deficit[None, :, None]), To1)
inlet.set_Alpha(0.0)
inlet.set_Beta(0.0)

# %%
# The flow leaves with a swirl, which makes the pressure rise from hub to casing. We
# fix it at the hub and have the solver find the rest from radial equilibrium.

outlet.set_P(Po1 / 1.64)
outlet.set_adjustment(radial_equilibrium=True)

# %%
# Initial guess
# -------------
#
# Along each blade, the flow goes steadily from one station of the mean line to the
# next, and between blades it stays the same.

x_edge = []
for row in (stator1, rotor, stator2):
    x_edge.extend((row[0].x[:, :, 0].min(), row[0].x[:, :, 0].max()))
station = [0, 1, 1, 2, 2, 3]  # At the leading and trailing edge of each blade

for block in grid:
    P_block, T_block, Vx_block, Vt_block = (
        np.interp(block.x, x_edge, value[station]) for value in (P, T, Vx, Vt)
    )
    block.set_P_T(P_block, T_block)
    block.set_Vx(Vx_block)
    block.set_Vr(0.0)
    block.set_Vt(Vt_block)

# %%
# Solution
# --------
#
# The guess is too far from the answer to start with the solver's default settings,
# which suited :doc:`the cascade <run_cascade>`: the mixing planes between the rows
# take time to settle. So first comes a short march with
# :meth:`~ember.solver.Solver.soft`, the same solver made slower and more robust.

solver = ember.solver.Solver(n_step=1000, n_step_avg=250)

solver.soft(n_step=500).run(grid)
history = solver.run(grid)
assert not history.diverged
print(f"Mass flow error: {history.err_mdot[-1]:.2%}")

# %%
# Saving and restarting
# ---------------------
#
# That is only loosely converged: more flow leaves than enters. A grid is saved with
# everything needed to carry on from it, the mesh, the patches, the fluid and the flow,
# and can be read back in another session.

grid.write_emb("lisa.emb")
grid = ember.grid.Grid.read_emb("lisa.emb")

# %%
# :meth:`~ember.solver.BaseSolver.restart` gives the solver set up to continue a solution,
# rather than to start from a guess. Another 500 steps all but close the mass flow.

solver = ember.solver.Solver(n_step=500, n_step_avg=250)
history = solver.restart().run(grid)
assert not history.diverged
print(f"Mass flow error: {history.err_mdot[-1]:.2%}")

# %%
# Performance
# -----------
#
# The performance is judged at three stations: the inlet, behind the rotor, and the
# exit. :func:`ember.cut.structured_traverse` cuts the grid along a meridional line,
# here from hub to casing at one axial distance, into a structured sheet that runs once
# round the pitch, whichever blocks it crosses. The functions of :mod:`ember.average`
# then reduce a sheet to single values.

stage_in, rotor_out, stage_out = (
    ember.cut.structured_traverse(grid, [[x, 0.33], [x, 0.40]])
    for x in (0.13, 0.32, 0.45)  # Axial distance [m]
)
Po = np.array([ember.average.mass_average(c.Po, c) for c in (stage_in, rotor_out)])
To = np.array([ember.average.mass_average(c.To, c) for c in (stage_in, rotor_out)])
U = Omega * 0.365  # Blade speed at mid-span [m/s]
psi = cp * (To[0] - To[1]) / U**2
eta = (1.0 - To[1] / To[0]) / (1.0 - (Po[1] / Po[0]) ** (1.0 - 1.0 / gamma))
mdot = ember.average.flow_mass(stage_out) * stage_out.Nb

print("                          ember  measured")
print(f"Mass flow [kg/s]          {mdot:5.2f}    11.70")
print(f"Stage loading             {psi:5.2f}     2.26")
print(f"Stage pressure ratio      {Po[0] / Po[1]:5.3f}    1.350")
print(f"Stage efficiency          {eta:5.3f}    0.910")

# %%
# The mesh is a coarse one, with its first cells at a :math:`y^+` of about 30.
#
# Flow field
# ----------
#
# :func:`ember.cut.structured_multiblock` cuts the grid along a meridional line as
# :func:`~ember.cut.structured_traverse` does, but where the cut meets a blade it splits
# into several sheets. A line at constant radius through the whole machine gives the
# blade-to-blade surface at mid-span, here coloured by the relative Mach number over two
# passages of each row. Each sheet carries the number of blades of its row.

b2b = ember.cut.structured_multiblock(grid, [[0.12, 0.365], [0.46, 0.365]])

fig, ax = plt.subplots(figsize=(8.0, 4.0))
for cut in b2b:
    for n in (0, 1):
        theta = cut.t + n * 2.0 * np.pi / cut.Nb
        contours = ax.contourf(
            cut.x,
            cut.r * theta,
            cut.Ma_rel,
            np.linspace(0.0, 0.8, 17),
            extend="max",
        )
ax.set_aspect("equal")
ax.set_xlabel("Axial distance [m]")
ax.set_ylabel("Tangential distance [m]")
fig.colorbar(contours, label="Relative Mach number")
plt.show()
