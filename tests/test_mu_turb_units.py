"""Tests for the units of the turbulent viscosity, and the frame of its vorticity.

Modules tested: ember.block (mu_turb, set_mu_turb, set_fluid, set_L_ref),
ember.grid (update_sources, interp_from_grid), ember._visc

The kernels work on nondimensional numbers and write theirs straight to the block, so a
getter that does not convert gives the wrong viscosity after a run and the right one
after `set_mu_turb`. Every block here has reference scales far from one.

Test cases:
- What is set comes back in kg/m/s, and is stored on the scale of `mu_nd`
- It survives a change of fluid or length scale, set in any order
- The solver's own is the mixing length formula in SI units, whatever the scales
- The time step that it limits is the same whatever the scales
- It is zero in fluid that turns with the block, and not in fluid at rest outside it
- It crosses to a grid with other scales
"""

import numpy as np
import pytest

from ember.block import Block
from ember.fluid import PerfectFluid
from ember.grid import Grid
from ember.util import linmesh3

SHAPE = (9, 7, 8)
MU = 1.8e-5
WDIST = 1e-3


# Density, velocity and length scales. The first are those of SI units
SCALES = [(1.0, 1.0, 1.0), (1.2, 100.0, 0.03), (0.4, 340.0, 2.0)]


def make_fluid(rho_ref, V_ref):
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=MU, Pr=0.72)
    return fluid.change_ref(rho_ref=rho_ref, V_ref=V_ref, Rgas_ref=287.0)


def make_block(scales=SCALES[1], Omega=0.0, swirl=0.0):
    """Air at uniform pressure and temperature, in solid body rotation at `swirl`."""
    block = Block(SHAPE)
    rho_ref, V_ref, L_ref = scales
    block.set_L_ref(L_ref)
    block.set_xrt(linmesh3((0.0, 0.1), (0.4, 0.5), (0.0, 0.2), SHAPE))
    block.set_fluid(make_fluid(rho_ref, V_ref))
    block.set_Nb(31)
    block.set_Omega(Omega)
    block.set_P_T(1e5, 300.0)
    block.set_Vx(0.0)
    block.set_Vr(0.0)
    block.set_Vt(swirl * block.r)
    block.set_wdist(np.full(SHAPE, WDIST))
    return block


def solve_mu_turb(block):
    """Turbulent viscosity of each cell from the viscous kernel, as users read it."""
    Grid([block]).update_sources(inviscid=False)
    return block.mu_turb[:-1, :-1, :-1]


@pytest.mark.parametrize("scales", SCALES)
def test_set_and_get(scales):
    """A viscosity comes back as set, and is stored as the molecular one is."""
    block = make_block(scales)
    mu_turb = MU * np.linspace(1.0, 50.0, block.size).reshape(SHAPE)
    block.set_mu_turb(mu_turb)
    np.testing.assert_allclose(block.mu_turb, mu_turb, rtol=1e-6)

    block.set_mu_turb(block.mu)
    stored = block._get_data_by_keys(("mu_turb",))
    np.testing.assert_allclose(stored, block.mu_nd, rtol=1e-6)


def test_getter_is_read_only():
    block = make_block()
    block.set_mu_turb(MU)
    with pytest.raises(ValueError, match="read-only"):
        block.mu_turb[...] = 0.0


def test_unset_raises():
    with pytest.raises(ValueError, match="mu_turb"):
        _ = make_block().mu_turb


def test_survives_change_of_scales():
    """A new fluid and length scale keep the viscosity in kg/m/s."""
    block = make_block(SCALES[1])
    block.set_mu_turb(3.0 * MU)
    rho_ref, V_ref, L_ref = SCALES[2]
    block.set_fluid(make_fluid(rho_ref, V_ref))
    np.testing.assert_allclose(block.mu_turb, 3.0 * MU, rtol=1e-6)
    block.set_L_ref(L_ref)
    np.testing.assert_allclose(block.mu_turb, 3.0 * MU, rtol=1e-6)


def test_set_before_fluid():
    """The viscosity may be set before there is a fluid to scale it by."""
    block = Block(SHAPE)
    block.set_mu_turb(3.0 * MU)
    np.testing.assert_allclose(block.mu_turb, 3.0 * MU, rtol=1e-6)
    block.set_L_ref(0.03)
    block.set_fluid(make_fluid(1.2, 100.0))
    np.testing.assert_allclose(block.mu_turb, 3.0 * MU, rtol=1e-6)


@pytest.mark.parametrize("scales", SCALES)
def test_solver_gives_si_units(scales):
    """The viscous pass gives rho (0.41 d)^2 |curl V|, in kg/m/s.

    Solid body rotation has the same vorticity everywhere, twice its speed.
    """
    swirl = 80.0
    block = make_block(scales, swirl=swirl)
    expected = block.rho.mean() * (0.41 * WDIST) ** 2 * 2.0 * swirl
    # Not at the cap, where the value would be of the molecular viscosity alone
    assert expected < 1000.0 * MU
    np.testing.assert_allclose(solve_mu_turb(block), expected, rtol=1e-3)


def test_vorticity_is_relative_to_block():
    """Fluid turning with the block has no vorticity, and fluid at rest has."""
    Omega = 500.0
    still = solve_mu_turb(make_block(Omega=Omega, swirl=0.0))
    block = make_block(Omega=Omega, swirl=Omega)
    turning = solve_mu_turb(block)
    expected = block.rho.mean() * (0.41 * WDIST) ** 2 * 2.0 * Omega
    np.testing.assert_allclose(still, expected, rtol=1e-3)
    assert turning.max() < 1e-3 * expected


def test_timestep_does_not_depend_on_scales():
    """A viscosity that is set limits the time step by its value in kg/m/s."""
    steps = []
    for scales in SCALES:
        block = make_block(scales)
        grid = Grid([block])
        _, V_ref, L_ref = scales
        grid.update_timestep(rf=1.0)
        convective = block.dt_vol_nd.copy()
        block.set_mu_turb(1e6 * MU)
        grid.update_timestep(rf=1.0)
        assert np.all(block.dt_vol_nd < 0.9 * convective)
        steps.append(block.dt_vol_nd / (V_ref * L_ref**2))
    for step in steps[1:]:
        np.testing.assert_allclose(step, steps[0], rtol=1e-4)


def test_interpolates_between_scales():
    """A solution keeps its viscosity on a grid with other reference scales."""
    source = make_block(SCALES[1], swirl=80.0)
    solve_mu_turb(source)
    source.set_mu_turb(np.full(SHAPE, source.mu_turb[0, 0, 0]))
    target = make_block(SCALES[2])
    Grid([target]).interp_from_grid(Grid([source]))
    np.testing.assert_allclose(target.mu_turb, source.mu_turb, rtol=1e-5)
