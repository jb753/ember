"""Tests for the lagged total-change multigrid correction, Solver.lag_mgrid.

The smoothing filter acts outside the residual, so at a converged state the
residual balances it instead of vanishing, and plain block-sum multigrid keeps
pushing. The correction replaces the level-1 sums ``s`` of the fine quantity by
``s + L``, ``L`` following ``A - s_prev`` with a relaxation factor, ``A`` the
previous step's realised change less its coarse part, converted back to residual
units, so that the coarse correction vanishes at a converged state.

Test cases:
- test_default, test_out_of_range_raises: the setting
- test_first_step_runs_multigrid_free: the first step only records, with no
  coarse correction, scree and RK
- test_each_march_starts_afresh: nothing in the persistent stores reaches the
  next march, scree and RK
- test_lag_holds_a_converged_state: from a state converged without multigrid,
  multigrid with the lag ends where multigrid off does, scree and RK; without
  it, it drifts

The sums that it takes, and what it adds, are held to their definition in
``test_march.py``.
"""

import logging

import numpy as np
import pytest

import ember.grid
import ember.solver
from ember.cases import build_duct_grid, er_for_duct_yplus


def test_default():
    assert ember.solver.Solver(n_step=1).lag_mgrid == 0.5


@pytest.mark.parametrize("factor", [-0.1, 1.1])
def test_out_of_range_raises(factor):
    with pytest.raises(ValueError, match="lag_mgrid"):
        ember.solver.Solver(n_step=1, lag_mgrid=factor)


def _duct(ncell=2048, nj=9, nk=9):
    settings = {"ncell": ncell, "nj": nj, "nk": nk}
    return build_duct_grid(
        cluster=True, ER=er_for_duct_yplus(30.0, **settings), **settings
    )


def _conf(**kwargs):
    settings = {
        "n_step": 1,
        "n_step_log": 1,
        "n_step_avg": 1,
        "cfl": 0.8,
        "n_stage": 0,
        "sf_resid": 1.0,
        "n_levels": 2,
        "fac_mgrid": 0.4,
        "sf4": 0.008,
        "sf2": 0.002,
        "adaptive_smoothing": False,
        "dampin": 0.0,
        "gain_filt": 0.0,
        "n_step_dt": 5,
    }
    settings.update(kwargs)
    return ember.solver.Solver(**settings)


@pytest.mark.parametrize("n_stage", [0, 4], ids=["scree", "rk4"])
def test_first_step_runs_multigrid_free(n_stage):
    """With nothing captured yet, the first step marches as multigrid off.

    On a converged field the plain sums are the whole persistent push, so a
    first step of plain multigrid would kick the field where it is most
    fragile; the lag's first step records its sums and W with a zero coarse
    correction instead. The kernel's zero correction rides the multigrid path,
    so this is to rounding rather than bitwise.
    """
    off, on = _duct(), _duct()
    _conf(n_stage=n_stage, n_levels=0, fac_mgrid=0.0).run(off)
    _conf(n_stage=n_stage, lag_mgrid=0.5).run(on)
    np.testing.assert_allclose(
        on[0].conserved_nd, off[0].conserved_nd, rtol=1e-6, atol=1e-7
    )


@pytest.mark.parametrize("first", [0, 4], ids=["after_scree", "after_rk4"])
@pytest.mark.parametrize("n_stage", [0, 4], ids=["scree", "rk4"])
def test_each_march_starts_afresh(n_stage, first):
    """A second march on a grid never reads what the first left in its stores.

    The two integrators share ``Block.store``, which holds the flow in one and
    the residual of the step before in the other.
    """
    before = _conf(n_stage=first, n_step=3, lag_mgrid=0.5)
    conf = _conf(n_stage=n_stage, n_step=3, lag_mgrid=0.5)
    grid, spoiled = _duct(), _duct()
    before.run(grid)
    before.run(spoiled)
    assert spoiled[0].store_mgrid.any()
    for name in ("store", "store_coarse", "store_mgrid"):
        getattr(spoiled[0], name).fill(np.nan)

    conf.run(grid)
    hist = conf.run(spoiled)

    assert not hist.diverged
    np.testing.assert_array_equal(spoiled[0].conserved_nd, grid[0].conserved_nd)


@pytest.fixture(scope="module")
def converged_duct(tmp_path_factory):
    """A small clustered duct marched to near its multigrid-off fixed point."""
    logging.disable(logging.CRITICAL)
    try:
        grid = _duct()
        hist = _conf(n_step=3000, n_step_log=100, n_levels=0, fac_mgrid=0.0).run(grid)
    finally:
        logging.disable(logging.NOTSET)
    assert not hist.diverged
    path = tmp_path_factory.mktemp("lag") / "duct.emb"
    grid.write_emb(str(path))
    return path


def _rms(x):
    return np.sqrt(np.mean(x * x))


def _march(path, **kwargs):
    """The state 200 steps on from the saved one, and the saved one."""
    grid = ember.grid.Grid.read_emb(str(path))
    u0 = np.array(grid[0].conserved_nd, dtype=np.float64)
    logging.disable(logging.CRITICAL)
    try:
        hist = _conf(n_step=200, n_step_log=100, **kwargs).run(grid)
    finally:
        logging.disable(logging.NOTSET)
    assert not hist.diverged
    return u0, np.array(grid[0].conserved_nd, dtype=np.float64)


@pytest.mark.parametrize("factor", [1.0, 0.5])
@pytest.mark.parametrize(
    "integrator",
    [{"n_stage": 0, "cfl": 0.8}, {"n_stage": 4, "cfl": 1.0}],
    ids=["scree", "rk4"],
)
def test_lag_holds_a_converged_state(converged_duct, integrator, factor):
    """From a converged state, multigrid with the lag ends where multigrid off does.

    The state is scree's fixed point and not exactly converged, so multigrid
    off moves a little, further for RK, which converges to its own. Measured
    against that movement, the lag ends 0.2 to 0.3 of it away from where
    multigrid off ends, at 1 level and 2, and plain multigrid 13 to 16 times
    it away. The duct is 8 cells across, so it takes 2 levels at most.
    """
    u0, off = _march(converged_duct, n_levels=0, fac_mgrid=0.0, **integrator)
    scale = _rms(off - u0)
    for n_levels in (1, 2):
        _, lag = _march(
            converged_duct, lag_mgrid=factor, n_levels=n_levels, **integrator
        )
        assert _rms(lag - off) < 0.6 * scale
    _, plain = _march(converged_duct, lag_mgrid=0.0, **integrator)
    assert _rms(plain - off) > 5.0 * scale
