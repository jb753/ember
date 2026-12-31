r"""
Real-gas compressor cascade
===========================

A compressor blade in carbon dioxide just above its critical point, where it is
nothing like a perfect gas, and then throttled to a lower mass flow. This is the
working fluid of a supercritical CO2 power cycle, whose compressor runs close to
the critical point because the gas is dense there and takes little work to
compress.

The flow is fitted with an equation of state from CoolProp, which then stands in
for the perfect gas of :doc:`the turbine cascade <run_cascade>` everywhere else:
nothing in setting up or solving the flow asks which equation of state it is.
"""

import CoolProp.CoolProp as CP
import matplotlib.pyplot as plt
import numpy as np

import ember.average
import ember.cut
import ember.fluid
import ember.grid
import ember.patch
from ember.cases import fetch
from ember.implicit import ImplicitSolver
from ember.realgas_fit import fit, sample_coolprop

# %%
# Fitting the equation of state
# -----------------------------
#
# The gas enters at 7.8 MPa and 315 K, above the critical point of CO2 at 7.38 MPa
# and 304 K. Its compressibility factor :math:`Z = p / \rho R T` is about a half
# there, and its specific heat four times that of CO2 as a perfect gas.

Po1, To1 = 7.8e6, 315.0  # Inlet stagnation pressure [Pa] and temperature [K]

print(f"Inlet Z = {CP.PropsSI('Z', 'P', Po1, 'T', To1, 'CO2'):.2f}")

# %%
# :class:`~ember.fluid.RealFluid` is a polynomial surface fitted over a box of density
# and internal energy, outside which it means nothing. The box has to hold every state
# in the flow: here from the inlet stagnation state down to the static state at about
# Mach 0.75, with a margin for the entropy that losses add. Expanding much further
# would take the gas into the two-phase dome, where no smooth fit holds; the sampler
# drops any points that fall inside it. Internal energy is on CoolProp's own datum.

result = fit(
    **sample_coolprop("CO2", rho_lim=(176.0, 264.0), u_lim=(3.762e5, 3.888e5), ni=80)
)
print(f"Fit residual in Z: {result.info_Z.rmse:.1e}")

# %%
# The fit carries the gas constant it was made with, and the viscosity and
# conductivity of the gas as well. Its speed of sound and specific heat at the inlet
# agree with CoolProp's.

fluid = ember.fluid.RealFluid(**result.kwargs)
Rgas = result.kwargs["Rgas"]

rho, u = fluid.set_P_T(Po1, To1)
for name, ours in (("A", fluid.get_a(rho, u)), ("C", fluid.get_cp(rho, u))):
    theirs = CP.PropsSI(name, "P", Po1, "T", To1, "CO2")
    print(f"{name}: fit {float(ours):.1f}, CoolProp {theirs:.1f}")

# %%
# Reading the mesh
# ----------------
#
# The mesh is one passage of the cascade: an O-mesh wrapped round the blade, whose
# surface is where its last index is zero, inside seven H-blocks. As for
# :doc:`the turbine cascade <run_cascade>`, the passage is one of many round an
# annulus so large that it might as well be straight, here 366 blades at a radius of
# 5 m, and only a thin slab of span is meshed. The files give the coordinates and the
# inlet, outlet and periodic patches, but not the blade count.

grid = ember.grid.Grid.read_plot3d(
    fetch("sco2_cascade.p3d"), fetch("sco2_cascade.fvbnd"), Nb=[366] * 8
)
O = grid[0]
cx = O.x[:, :, 0].max() - O.x[:, :, 0].min()  # Axial chord [m]

# %%
# The ends of the slab are slip walls, which the files do not say.

for block in grid:
    block.patches.extend([ember.patch.InviscidPatch(j=j) for j in (0, -1)])

# %%
# The datum of the fluid is put at the inlet stagnation state, so that the entropy and
# internal energy of the gas there are zero. Reference scales of the order of the
# flow's make the variables the solver works in of order one.

fluid = fluid.change_datum(Po1, To1)
rho1 = float(fluid.set_P_T(Po1, To1)[0])  # Inlet stagnation density [kg/m^3]
fluid = fluid.change_ref(rho1, 75.0, Rgas)
grid.set_fluid(fluid)
grid.set_L_ref(cx)
grid.calculate_wdist(limit_pitch=0.03, ignore_inviscid=True)

# %%
# Boundary conditions
# -------------------
#
# The flow arrives at 51.6 degrees and leaves into the pressure the design calls for.

P2 = 7.298e6  # Exit static pressure [Pa]

(inlet,), (outlet,) = grid.patches.inlet, grid.patches.outlet
inlet.set_Po_To(Po1, To1)
inlet.set_Alpha(51.55)
inlet.set_Beta(0.0)
outlet.set_P(P2)

# %%
# Initial guess
# -------------
#
# As for the turbine cascade, the axial velocity is the same everywhere and the flow
# turns steadily between the edges of the blade, here from 51.6 to 37.5 degrees. With
# no loss, the entropy everywhere is the inlet's, zero, and the enthalpy the
# stagnation enthalpy less the kinetic energy. The fluid finds the state from those
# two, which for a perfect gas would have been a formula.

ho1 = Po1 / rho1  # Stagnation enthalpy [J/kg], the internal energy there being zero
Vx = 52.0  # Axial velocity [m/s]

for block in grid:
    Alpha = np.interp(block.x / cx, (0.0, 1.0), (51.55, 37.5))
    Vt = Vx * np.tan(np.radians(Alpha))
    block.set_h_s(ho1 - 0.5 * (Vx**2 + Vt**2), 0.0)
    block.set_Vx(Vx)
    block.set_Vr(0.0)
    block.set_Vt(Vt)

# %%
# Solution
# --------
#
# The implicit solver, :class:`~ember.implicit.ImplicitSolver`, takes any fluid, and stops
# by itself once the flow has settled. Its CFL number rises to 1000 over the first steps.
# By default it starts from 10, but the flow would then stray outside the box of the fit
# while it is finding its way from the guess, so here it starts from 1.

solver = ImplicitSolver(n_step=1000, cfl_start=1.0)
history = solver.run(grid)
assert not history.diverged

print(f"Settled in {int(history.i_step[-1])} steps")
print(f"Mass flow error: {history.err_mdot[-1]:.2%}")

# %%
# Performance
# -----------
#
# Cuts from hub to casing half a chord ahead of the blade and half a chord behind it
# give the pressure rise and the loss, each as a fraction of the inlet dynamic head.
# They will be wanted again once the cascade is throttled.

r_hub, r_tip = 4.9749, 5.0250  # Radii of the slab's ends [m]


def performance(grid):
    """Static pressure rise and loss coefficients, and the mass flow per passage."""
    up, down = (
        ember.cut.structured_traverse(grid, [[x, r_hub], [x, r_tip]])
        for x in (-0.5 * cx, 1.5 * cx)
    )
    Po_1, P_1 = (ember.average.mass_average(v, up) for v in (up.Po, up.P))
    Po_2, P_2 = (ember.average.mass_average(v, down) for v in (down.Po, down.P))
    head = Po_1 - P_1
    return (P_2 - P_1) / head, (Po_1 - Po_2) / head, ember.average.flow_mass(down)


Cp_design, Yp_design, mdot_design = performance(grid)
print(f"Pressure rise {Cp_design:.3f}, loss {Yp_design:.4f}, mass flow {mdot_design:.2f} kg/s")

# %%
# Flow field
# ----------
#
# A cut at constant radius through the middle of the slab gives the blade-to-blade
# surface, here coloured by Mach number over two passages. The flow speeds up round
# the leading edge, most on the suction side, and then slows towards the exit.

b2b = ember.cut.structured_multiblock(grid, [[-cx, 5.0], [2.0 * cx, 5.0]])

fig, ax = plt.subplots()
for cut in b2b:
    for n in (0, 1):
        contours = ax.contourf(
            cut.x / cx,
            cut.r * (cut.t + n * 2.0 * np.pi / cut.Nb) / cx,
            cut.Ma,
            np.linspace(0.0, 0.7, 15),
            extend="max",
        )
ax.set_aspect("equal")
ax.set_xlabel("Axial distance over axial chord")
ax.set_ylabel("Tangential distance over axial chord")
fig.colorbar(contours, label="Mach number")
plt.show()

# %%
# A perfect gas has one specific heat. Here it varies by more than a tenth over the
# passage, and is highest where the gas speeds up over the front of the suction side.
# The compressibility factor, by contrast, hardly varies: the gas is everywhere about
# half as compressible as a perfect gas would be, which changes the flow without
# showing in a picture of it.

fig, ax = plt.subplots()
for cut in b2b:
    for n in (0, 1):
        contours = ax.contourf(
            cut.x / cx,
            cut.r * (cut.t + n * 2.0 * np.pi / cut.Nb) / cx,
            cut.cp / 1e3,
            np.linspace(3.4, 4.2, 17),
            extend="both",
        )
ax.set_aspect("equal")
ax.set_xlabel("Axial distance over axial chord")
ax.set_ylabel("Tangential distance over axial chord")
fig.colorbar(contours, label="Specific heat at constant pressure [kJ/kg/K]")
plt.show()

# %%
# The reason is where the gas is. On the plane of pressure and temperature, the state
# at every node of that surface lies just past the critical point, near which the
# specific heat grows without bound. Round the leading edge the gas expands to below
# the critical temperature, but at a pressure under that of saturation, so it stays a
# vapour: this is the corner of the dome the fit box was chosen to keep clear of.

T_sat = np.linspace(290.0, CP.PropsSI("Tcrit", "CO2"), 50)
P_sat = [CP.PropsSI("P", "T", T, "Q", 1, "CO2") for T in T_sat]

fig, ax = plt.subplots()
ax.plot(T_sat, np.array(P_sat) / 1e6, "k", label="Saturation")
ax.plot(T_sat[-1], P_sat[-1] / 1e6, "ko", label="Critical point")
for cut in b2b:
    ax.plot(cut.T.ravel(), cut.P.ravel() / 1e6, "C0.", ms=1)
ax.plot([], [], "C0.", label="Flow at mid-span")
ax.set_xlabel("Temperature [K]")
ax.set_ylabel("Pressure [MPa]")
ax.legend()
plt.show()

# %%
# Throttling
# ----------
#
# So far the outlet has held a pressure, and the flow through the passage was
# whatever that pressure let through. To find how the cascade behaves at less flow,
# for a compressor towards stall, :meth:`~ember.patch.OutletPatch.set_throttle`
# instead has the outlet find the pressure that passes a mass flow we ask for. Here we
# ask for 5% less, and carry on from the solution we have.

outlet.set_throttle(0.95 * mdot_design)
history = solver.restart().run(grid)
assert not history.diverged

# %%
# The history records the mass flow the throttle measured, which falls slightly past the
# target and then settles on it, as the outlet pressure finds its new level.

fig, ax = plt.subplots()
ax.plot(history.i_step, history.mdot_throttle, label="Measured")
ax.axhline(0.95 * mdot_design, color="k", ls="--", label="Target")
ax.set_xlabel("Time step")
ax.set_ylabel("Mass flow per passage [kg/s]")
ax.legend()
plt.show()

# %%
# The outlet pressure has risen to choke back the flow. The inlet static pressure has
# risen with it, as the gas arrives more slowly at the same angle. As fractions of the
# inlet dynamic head, the pressure rise across the blade and the loss are much as they
# were.

Cp, Yp, mdot = performance(grid)
print(f"Outlet pressure {P2 / 1e6:.3f} -> {outlet.P_throttle / 1e6:.3f} MPa")
print(f"Mass flow       {mdot_design:.2f} -> {mdot:.2f} kg/s")
print(f"Pressure rise   {Cp_design:.3f} -> {Cp:.3f}")
print(f"Loss            {Yp_design:.4f} -> {Yp:.4f}")
