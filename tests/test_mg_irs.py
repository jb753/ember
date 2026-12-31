"""Multigrid in a Runge--Kutta stage: that the settings of the solver reach the march.

What the compiled march does to a block is held to its definition in ``test_march.py``.
"""

import numpy as np
import pytest

import ember
import ember.grid
import ember.solver
from ember.block import Block
from ember.fluid import PerfectFluid

NP = 5


def _conf(**kwargs):
    """Settings of one bare step: no multigrid, smoothing or limiter unless asked."""
    settings = {
        "n_step": 1,
        "cfl": 0.4,
        "n_stage": 1,
        "n_levels": 0,
        "fac_mgrid": 0.0,
        "lag_mgrid": 0.0,
        "sf_resid": 0.0,
        "dampin": 0.0,
    }
    settings.update(kwargs)
    return ember.solver.Solver(**settings)


def _make_block(shape):
    """Minimal block for exercising ember.solver._advance_rk_stage_mg directly.

    Only geometry/fluid/thermodynamic state are set up (mirrors
    conftest._make_block); residual_nd/dt_vol_nd/store are poked directly
    with synthetic data below rather than derived from a real flow solve, so
    this only exercises the multigrid RK-stage wiring, not the physics.
    """
    block = Block(shape=shape)
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
    block.set_fluid(fluid)
    _, nj, nk = shape
    x = np.linspace(0.0, 1.0, nj).reshape(1, -1, 1) * np.ones(shape)
    r = np.ones(shape) * 0.5
    t = np.linspace(0.0, 0.2, nk).reshape(1, 1, -1) * np.ones(shape)
    block.set_x(x)
    block.set_r(r)
    block.set_t(t)
    block.set_P_T(101325.0, 300.0)
    return block


def test_advance_rk_stage_mg_sf_irs_wiring():
    """ember.solver._advance_rk_stage_mg threads sf_resid through to the kernel."""
    ni, nj, nk = 17, 17, 17  # divisible by 2**1
    n_levels = 1
    rng = np.random.default_rng(3)
    # Drawn once and reused across the three builds below -- each _build() call
    # must see identical residual/dt_vol data, not fresh draws from a shared rng.
    residual_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol_data = 0.5 + rng.random((ni - 1, nj - 1, nk - 1))

    def _build():
        block = _make_block((ni, nj, nk))
        block.residual_nd.flags.writeable = True
        block.residual_nd[...] = residual_data
        block.residual_nd.flags.writeable = False
        block.dt_vol_nd.flags.writeable = True
        block.dt_vol_nd[...] = dt_vol_data
        block.dt_vol_nd.flags.writeable = False
        block.store[...] = block.conserved_nd
        return ember.grid.Grid([block])

    grid_zero = _build()
    conf = _conf(fac_mgrid=0.2, n_levels=n_levels, sf_resid=0.0)
    ember.solver._advance_rk_stage_mg(grid_zero, conf, i_stage=0, i_step=0)
    cons_zero = grid_zero[0].conserved_nd.copy()

    grid_irs = _build()
    conf = _conf(fac_mgrid=0.2, n_levels=n_levels, sf_resid=0.6)
    ember.solver._advance_rk_stage_mg(grid_irs, conf, i_stage=0, i_step=0)
    cons_irs = grid_irs[0].conserved_nd.copy()
    assert not np.array_equal(cons_zero, cons_irs)


def test_advance_rk_stage_mg_fac_mgrid_zero_skips_coarse():
    """fac_mgrid=0 with n_levels>0 must collapse to a plain RK stage.

    The coarse correction scales by fac_mgrid, so fac_mgrid=0 contributes
    nothing; the dispatch sets n_levels_eff=0 and marches without them, giving a
    result byte-identical to passing n_levels=0 -- even with sf_resid>0, which is
    inert then.
    """
    ni, nj, nk = 17, 17, 17
    n_levels = 2
    rng = np.random.default_rng(31)
    residual_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol_data = 0.5 + rng.random((ni - 1, nj - 1, nk - 1))

    def _build():
        block = _make_block((ni, nj, nk))
        block.residual_nd.flags.writeable = True
        block.residual_nd[...] = residual_data
        block.residual_nd.flags.writeable = False
        block.dt_vol_nd.flags.writeable = True
        block.dt_vol_nd[...] = dt_vol_data
        block.dt_vol_nd.flags.writeable = False
        block.store[...] = block.conserved_nd
        return ember.grid.Grid([block])

    grid_off = _build()
    conf = _conf(fac_mgrid=0.2, n_levels=0)
    ember.solver._advance_rk_stage_mg(grid_off, conf, i_stage=0, i_step=0)
    cons_off = grid_off[0].conserved_nd.copy()

    grid_zero_strength = _build()
    conf = _conf(fac_mgrid=0.0, n_levels=n_levels)
    ember.solver._advance_rk_stage_mg(grid_zero_strength, conf, i_stage=0, i_step=0)
    np.testing.assert_array_equal(cons_off, grid_zero_strength[0].conserved_nd)

    grid_zero_irs = _build()
    conf = _conf(fac_mgrid=0.0, n_levels=n_levels, sf_resid=0.6)
    ember.solver._advance_rk_stage_mg(grid_zero_irs, conf, i_stage=0, i_step=0)
    np.testing.assert_array_equal(cons_off, grid_zero_irs[0].conserved_nd)


if __name__ == "__main__":
    pytest.main([__file__])
