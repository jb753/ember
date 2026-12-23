r"""
Turbine cascade
===============

A complete solution, from the coordinates of a mesh to a comparison with
measurements. The case is the LS-89, a transonic turbine vane tested in a
linear cascade at the von Karman Institute by Arts, Lambert de Rouvroit and
Rutherford (Technical Note 174, 1990), at their condition MUR43.

The flow at mid-span is two-dimensional, so one blade-to-blade plane of mesh is
enough. It is extruded a short way across the span, the faces of the block are
given their boundary conditions, and the flow is marched to a steady state.
"""

import matplotlib.pyplot as plt
import numpy as np

import ember.average
import ember.block
import ember.fluid
import ember.grid
import ember.patch
import ember.solver
from ember.cases import fetch

# %%
# From a plane of mesh to a block
# -------------------------------
#
# The mesh is one H block covering one blade passage. Its first index runs along the
# stream, from the inlet to the outlet, and its last across the passage, from the
# suction side of one blade to the pressure side of the next. The file holds the axial
# and tangential coordinates of each node, and is downloaded the first time.

x, rt = np.moveaxis(np.load(fetch("ls89.npy")), -1, 0)
ni, nk = x.shape

chord = 67.647e-3  # True chord [m]
cx = 36.985e-3  # Axial chord [m]
pitch = 0.85 * chord  # Distance between blades [m]

# %%
# ember works in cylindrical polar coordinates, :math:`(x, r, \theta)`. A linear
# cascade is one blade passage of an annulus so large that its curvature does not
# matter: here one of 1257 blades, at a radius of 11.5 m. We need only a few nodes
# across the span, as nothing varies that way.

Nb = 1257  # Number of blades
r_mid = Nb * pitch / (2.0 * np.pi)  # Mid-span radius [m]
nj = 5
r = r_mid + np.linspace(-5e-3, 5e-3, nj)  # Across a 10 mm slice of span

block = ember.block.Block(shape=(ni, nj, nk))
block.set_x(x[:, None, :])
block.set_r(r[None, :, None])
block.set_t(rt[:, None, :] / r_mid)
block.set_Nb(Nb)

# %%
# Patches
# -------
#
# A face of a block is a solid wall unless a patch says otherwise. The blade runs from
# node 32 to node 99 along the stream, so there the two faces across the passage are
# left as walls. Ahead of and behind it, the flow leaving one face enters the other:
# these parts are periodic.
#
# The trailing edge is blunt, and the mesh closes the space behind it with a
# cusp, five cells long. Its two sides exchange flow as if they touched.

i_LE, i_TE, i_cusp = 32, 99, 104

for k in (0, -1):
    block.patches.extend(
        [
            ember.patch.PeriodicPatch(i=(0, i_LE), k=k),
            ember.patch.CuspPatch(i=(i_TE, i_cusp), k=k),
            ember.patch.PeriodicPatch(i=(i_cusp, -1), k=k),
        ]
    )

# %%
# The ends of the slice of span are slip walls, on which no boundary layer
# grows. That leaves the inlet and the outlet.

inlet = ember.patch.InletPatch(i=0)
outlet = ember.patch.OutletPatch(i=-1)
slip = [ember.patch.InviscidPatch(j=j) for j in (0, -1)]
block.patches.extend([inlet, outlet, *slip])

grid = ember.grid.Grid([block])

# %%
# Operating point
# ---------------
#
# The tests fix the inlet stagnation state, the Mach number the flow would leave at if
# it expanded without loss, and the Reynolds number at the exit. The exit static
# pressure follows from the first two, and from all three the viscosity.

Po1 = 1.435e5  # Inlet stagnation pressure [Pa]
To1 = 420.0  # Inlet stagnation temperature [K]
Ma2 = 0.84  # Isentropic exit Mach number [-]
Re2 = 1e6  # Exit Reynolds number on chord [-]
Alpha2 = -74.5  # Measured exit flow angle [deg]

cp, gamma = 1005.0, 1.4
Rgas = cp * (gamma - 1.0) / gamma

T2 = To1 / (1.0 + 0.5 * (gamma - 1.0) * Ma2**2)
P2 = Po1 * (T2 / To1) ** (gamma / (gamma - 1.0))
rho2 = P2 / (Rgas * T2)
V2 = Ma2 * np.sqrt(gamma * Rgas * T2)
mu = rho2 * V2 * chord / Re2

# %%
# The solver works in single precision on non-dimensional variables, so the fluid
# carries reference scales that make them of order one, and a datum state near
# the flow's.

fluid = ember.fluid.PerfectFluid(cp=cp, gamma=gamma, mu=mu, Pr=0.72)
fluid = fluid.change_datum(P2, T2).change_ref(rho2, V2, Rgas)
grid.set_fluid(fluid)
grid.set_L_ref(chord)

inlet.set_Po_To(Po1, To1)
inlet.set_Alpha(0.0)
inlet.set_Beta(0.0)
outlet.set_P(P2)

# %%
# The turbulence model needs the distance from each node to the nearest wall, which
# is capped at 3% of the pitch to limit the size of eddies in the middle of the
# passage. The slip walls do not count.

grid.calculate_wdist(limit_pitch=0.03, ignore_inviscid=True)

# %%
# Initial guess
# -------------
#
# The march needs somewhere to start. A crude guess will do: the axial velocity
# of the exit everywhere, the flow turning steadily between the edges of the
# blade, and no loss.

Vx = V2 * np.cos(np.radians(Alpha2))
Alpha = Alpha2 * np.clip(block.x / cx, 0.0, 1.0)
Vt = Vx * np.tan(np.radians(Alpha))
T = To1 - 0.5 * (Vx**2 + Vt**2) / cp
block.set_P_T(Po1 * (T / To1) ** (gamma / (gamma - 1.0)), T)
block.set_Vx(Vx)
block.set_Vr(0.0)
block.set_Vt(Vt)

# %%
# Solution
# --------
#
# The solver's default settings suit most cases: four-stage Runge--Kutta and multigrid,
# with second-order smoothing only where the pressure changes sharply, and a filter
# that damps the shedding of vortices from the trailing edge, so that the flow can be
# steady. All we choose is how long to march for, and how many of the last
# steps to average the solution over.

solver = ember.solver.Solver(n_step=1000, n_step_avg=250)
history = solver.run(grid)
assert not history.diverged

# %%
# Convergence
# -----------
#
# The solver returns a history of the march, recorded every few steps. Two things show
# whether it has settled: the residual, how much the flow is still changing each step,
# here of the density, and the difference between the mass flows out and in.

fig, (ax_res, ax_mdot) = plt.subplots(2, 1, sharex=True)
ax_res.semilogy(history.i_step, history.residual[:, 0])
ax_res.set_ylabel("Density residual")
ax_mdot.plot(history.i_step, history.err_mdot * 100.0)
ax_mdot.set_ylim(-5.0, 5.0)
ax_mdot.set_ylabel("Mass flow error [%]")
ax_mdot.set_xlabel("Time step")
plt.show()

# %%
# Results
# -------
#
# At the end of the march, as much flow leaves as enters. Averaging the exit plane
# gives the flow angle, against 74.5 degrees measured.

mdot_in, mdot_out = (ember.average.flow_mass(block[i]) for i in (0, -1))
print(f"Mass flow error: {mdot_out / mdot_in - 1.0:.2%}")

out = block[-1]
Vx_out, Vt_out = (ember.average.mass_average(V, out) for V in (out.Vx, out.Vt))
print(f"Exit flow angle: {np.degrees(np.arctan2(Vt_out, Vx_out)):.1f} deg")

# %%
# The pressure on the blade is usually given as an isentropic Mach number, what the
# flow there would have if it had come from the inlet without loss. It follows
# the measurements closely, a little low over the rear of the suction side.


def Ma_isen(P):
    """Mach number at static pressure `P` with no loss from the inlet."""
    ratio = np.maximum(Po1 / P, 1.0) ** ((gamma - 1.0) / gamma)
    return np.sqrt((ratio - 1.0) * 2.0 / (gamma - 1.0))


j = nj // 2
blade = slice(i_LE, i_TE + 1)

fig, ax = plt.subplots()
ax.plot(block.x[blade, j, 0] / cx, Ma_isen(block.P[blade, j, 0]), "C0", label="ember")
ax.plot(block.x[blade, j, -1] / cx, Ma_isen(block.P[blade, j, -1]), "C0")
ax.plot(*np.loadtxt(fetch("ls89_mach.txt")).T, "ko", mfc="none", label="Measured")
ax.set_xlabel("Axial chord fraction")
ax.set_ylabel("Isentropic Mach number")
ax.legend()
plt.show()

# %%
# Last, the Mach number over two passages. The second is the first moved round by
# one pitch.

fig, ax = plt.subplots()
for n in (0, 1):
    contours = ax.contourf(
        block.x[:, j] / cx,
        (r_mid * block.t[:, j] + n * pitch) / cx,
        block.Ma[:, j],
        np.linspace(0.0, 1.1, 23),
    )
ax.set_aspect("equal")
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(-2.0, 3.0)
ax.set_xlabel("Axial distance over axial chord")
ax.set_ylabel("Tangential distance over axial chord")
fig.colorbar(contours, label="Mach number")
plt.show()
