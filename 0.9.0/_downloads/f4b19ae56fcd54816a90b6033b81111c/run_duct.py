r"""
Annular duct
============

The shortest complete solution: flow through one sector of an annular duct.
Everything a case needs is here, the mesh, the working fluid, the boundary conditions,
and an initial guess. The boundary layers on the four walls thicken along the duct,
and the stagnation pressure they lose gives a loss coefficient.
"""

import matplotlib.pyplot as plt
import numpy as np

import ember.average
import ember.block
import ember.fluid
import ember.grid
import ember.patch
import ember.solver

# %%
# Mesh
# ----
#
# ember works in cylindrical polar coordinates, :math:`(x, r, \theta)`, on
# structured blocks of nodes. This block is a sector of an annulus, a
# 60th of the way round. The number of sectors has to be a whole
# one, and is set on the block.

Nb = 60
x = np.linspace(0.0, 0.2, 25)  # Axial [m]
r = np.linspace(0.45, 0.55, 17)  # Radial [m]
t = np.linspace(-0.5, 0.5, 17) * 2.0 * np.pi / Nb  # Circumferential [rad]
xrt = np.stack(np.meshgrid(x, r, t, indexing="ij"), axis=-1)

block = ember.block.Block(shape=xrt.shape[:-1])
block.set_xrt(xrt)
block.set_Nb(Nb)

# %%
# Working fluid
# -------------
#
# Air, as a perfect gas of constant viscosity.

fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
block.set_fluid(fluid)

# %%
# Boundary conditions
# -------------------
#
# A face of a block is a solid wall unless it has a patch. The first and last planes
# along the duct are its inlet, where we set the stagnation state and direction of
# the flow, and its outlet, where we set the static pressure.

Po1, To1, P2 = 1e5, 300.0, 0.9e5  # Pressures [Pa] and temperature [K]

block.patches["inlet"] = ember.patch.InletPatch(i=0)
block.patches["inlet"].set_Po_To(Po1, To1)
block.patches["inlet"].set_Alpha(0.0)
block.patches["inlet"].set_Beta(0.0)

block.patches["outlet"] = ember.patch.OutletPatch(i=-1)
block.patches["outlet"].set_P(P2)

# %%
# Initial guess
# -------------
#
# Uniform flow along the duct.

block.set_P_T(P2, To1)
block.set_Vx(100.0)
block.set_Vr(0.0)
block.set_Vt(0.0)

# %%
# Solution
# --------
#
# The turbulence model needs the distance from each node to the nearest wall. Then we
# march to a steady state, with the solver's default settings.

grid = ember.grid.Grid([block])
grid.calculate_wdist()

solver = ember.solver.Solver(n_step=500)
history = solver.run(grid)
assert not history.diverged

# %%
# Results
# -------
#
# A block slices like a numpy array, and has the properties of the flow as attributes.
# As much flow leaves as enters, less some of its stagnation pressure.

inlet, outlet = block[0], block[-1]
mdot_in, mdot_out = (ember.average.flow_mass(cut) for cut in (inlet, outlet))
print(f"Mass flow error: {mdot_out / mdot_in - 1.0:.2%}")

Po_in, Po_out = (ember.average.mass_average(c.Po, c) for c in (inlet, outlet))
Yp = (Po_in - Po_out) / (Po_in - P2)
print(f"Loss coefficient: {Yp:.3f}")

# %%
# At the outlet, the stagnation pressure is lost next to the walls.

fig, ax = plt.subplots()
contours = ax.contourf(outlet.r * outlet.t, outlet.r, outlet.Po / Po1, 20)
ax.set_aspect("equal")
ax.set_xlabel("Circumferential distance [m]")
ax.set_ylabel("Radius [m]")
fig.colorbar(contours, label="Stagnation pressure over inlet's")
plt.show()
