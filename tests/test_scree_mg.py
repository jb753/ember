"""Multigrid in the scree march (``Solver.n_stage = 0``), through the solver.

What the compiled march does to a block is held to its definition in ``test_march.py``.
These are of what the solver asks of it: that the settings reach it, how many levels a
block gets, and that marches of a duct converge, and faster with multigrid.
"""

import numpy as np
import pytest

import ember.block
import ember.fluid
import ember.grid
import ember.patch
import ember.set_iterative
import ember.solver
from ember import _buffers, util
from ember.block import Block
from ember.fluid import PerfectFluid
from ember.nonreflecting import UnsupportedMeanStateWarning

NP = 5
CFL = 0.4


def _make_block(shape):
    """Minimal block for exercising ember.solver._scree_step directly.

    Only geometry/fluid/thermodynamic state are set up (mirrors
    tests/conftest.py's _make_block); residual_nd/dt_vol_nd/store are poked
    directly with synthetic data below rather than derived from a real flow
    solve, so this only exercises the multigrid scree-step wiring, not the
    physics.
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


def _conf(**kwargs):
    """Settings of one bare step: no multigrid, smoothing or limiter unless asked."""
    settings = {
        "n_step": 1,
        "cfl": CFL,
        "n_stage": 0,
        "n_levels": 0,
        "fac_mgrid": 0.0,
        "lag_mgrid": 0.0,
        "sf_resid": 0.0,
        "dampin": 0.0,
    }
    settings.update(kwargs)
    return ember.solver.Solver(**settings)


def test_scree_step_mg_changes_result():
    """ember.solver._scree_step selects the mg kernel when n_levels>0."""
    ni, nj, nk = 17, 17, 17  # 16 cells, divisible by 2**2
    rng = np.random.default_rng(4)
    residual_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol_data = 0.5 + rng.random((ni - 1, nj - 1, nk - 1))
    store_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))

    def _build():
        block = _make_block((ni, nj, nk))
        block.residual_nd.flags.writeable = True
        block.residual_nd[...] = residual_data
        block.residual_nd.flags.writeable = False
        block.dt_vol_nd.flags.writeable = True
        block.dt_vol_nd[...] = dt_vol_data
        block.dt_vol_nd.flags.writeable = False
        store_cell = _buffers.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_plain = _build()
    conf = _conf(fac_mgrid=0.0, n_levels=0)
    ember.solver._scree_step(grid_plain, conf, i_step=0)
    cons_plain = grid_plain[0].conserved_nd.copy()

    grid_mg = _build()
    conf = _conf(fac_mgrid=0.2, n_levels=2)
    ember.solver._scree_step(grid_mg, conf, i_step=0)
    cons_mg = grid_mg[0].conserved_nd.copy()

    assert not np.array_equal(cons_plain, cons_mg)


def test_scree_step_sf_irs_wiring():
    """ember.solver._scree_step threads sf_resid through to the fused kernel."""
    ni, nj, nk = 17, 17, 17  # 16 cells, divisible by 2**2
    n_levels = 2
    rng = np.random.default_rng(9)
    residual_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol_data = 0.5 + rng.random((ni - 1, nj - 1, nk - 1))
    store_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))

    def _build():
        block = _make_block((ni, nj, nk))
        block.residual_nd.flags.writeable = True
        block.residual_nd[...] = residual_data
        block.residual_nd.flags.writeable = False
        block.dt_vol_nd.flags.writeable = True
        block.dt_vol_nd[...] = dt_vol_data
        block.dt_vol_nd.flags.writeable = False
        store_cell = _buffers.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_zero = _build()
    conf = _conf(fac_mgrid=0.2, n_levels=n_levels, sf_resid=0.0)
    ember.solver._scree_step(grid_zero, conf, i_step=0)
    cons_zero = grid_zero[0].conserved_nd.copy()

    grid_irs = _build()
    conf = _conf(fac_mgrid=0.2, n_levels=n_levels, sf_resid=0.6)
    ember.solver._scree_step(grid_irs, conf, i_step=0)
    cons_irs = grid_irs[0].conserved_nd.copy()

    assert not np.array_equal(cons_zero, cons_irs)


def test_scree_step_fac_mgrid_zero_skips_coarse():
    """fac_mgrid=0 with n_levels>0 must collapse to a plain scree step.

    The coarse correction scales by fac_mgrid, so fac_mgrid=0 contributes
    nothing; the dispatch sets n_levels_eff=0 and marches without them, giving a
    result byte-identical to passing n_levels=0 -- even with sf_resid>0, inert then.
    """
    ni, nj, nk = 17, 17, 17
    n_levels = 2
    rng = np.random.default_rng(14)
    residual_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol_data = 0.5 + rng.random((ni - 1, nj - 1, nk - 1))
    store_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))

    def _build():
        block = _make_block((ni, nj, nk))
        block.residual_nd.flags.writeable = True
        block.residual_nd[...] = residual_data
        block.residual_nd.flags.writeable = False
        block.dt_vol_nd.flags.writeable = True
        block.dt_vol_nd[...] = dt_vol_data
        block.dt_vol_nd.flags.writeable = False
        store_cell = _buffers.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_off = _build()
    conf = _conf(fac_mgrid=0.0, n_levels=0)
    ember.solver._scree_step(grid_off, conf, i_step=0)
    cons_off = grid_off[0].conserved_nd.copy()

    grid_zero_strength = _build()
    conf = _conf(fac_mgrid=0.0, n_levels=n_levels)
    ember.solver._scree_step(grid_zero_strength, conf, i_step=0)
    np.testing.assert_array_equal(cons_off, grid_zero_strength[0].conserved_nd)

    grid_zero_irs = _build()
    conf = _conf(fac_mgrid=0.0, n_levels=n_levels, sf_resid=0.5)
    ember.solver._scree_step(grid_zero_irs, conf, i_step=0)
    np.testing.assert_array_equal(cons_off, grid_zero_irs[0].conserved_nd)


def test_validate_mg_still_triggers_for_scree():
    """Strict, as for the full multigrid start, _validate_mg refuses a block
    whose cells do not divide into the levels asked, for scree as for RK."""
    ni, nj, nk = 10, 10, 10  # 9 cells, not divisible by 2**2
    block = _make_block((ni, nj, nk))
    grid = ember.grid.Grid([block])

    with pytest.raises(ValueError, match="multiple"):
        ember.solver._validate_mg(grid, n_levels=2, strict=True)


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((17, 17, 17), 4),  # 16 cells every way
        ((10, 10, 10), 0),  # 9 cells: odd
        ((13, 17, 17), 2),  # 12 cells one way: 4 divides all
        ((149, 21, 17), 2),  # a tip gap block: 148, 20, 16
        ((209, 9, 9), 3),  # 8 cells two ways
    ],
)
def test_n_levels_max_is_the_power_of_two_dividing_every_cell_count(shape, expected):
    assert _make_block(shape).n_levels_max == expected


def test_validate_mg_says_which_blocks_run_shallower(caplog):
    """Not strict, as for a march, a block that divides into fewer levels than
    asked is logged, not refused; one that divides into enough is not."""
    grid = ember.grid.Grid([_make_block((17, 17, 17)), _make_block((13, 17, 17))])
    with caplog.at_level("INFO", logger="ember.solver"):
        ember.solver._validate_mg(grid, n_levels=3)
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1
    assert "Block 1" in messages[0] and "runs with 2" in messages[0]


def _synthetic_grid(shape, seed):
    """One block with synthetic residual, timestep and history, as
    :func:`test_scree_step_mg_changes_result` builds, for comparing steps."""
    ni, nj, nk = shape
    rng = np.random.default_rng(seed)
    residual_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol_data = 0.5 + rng.random((ni - 1, nj - 1, nk - 1))
    store_data = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))

    def _build():
        block = _make_block(shape)
        block.residual_nd.flags.writeable = True
        block.residual_nd[...] = residual_data
        block.residual_nd.flags.writeable = False
        block.dt_vol_nd.flags.writeable = True
        block.dt_vol_nd[...] = dt_vol_data
        block.dt_vol_nd.flags.writeable = False
        store_cell = _buffers.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    return _build


@pytest.mark.parametrize("sf_irs", [0.0, 0.5])
def test_scree_step_runs_a_block_at_the_levels_it_divides_into(sf_irs):
    """Asked for 3 levels, a block of 12 x 16 x 16 cells, which divide into
    2, steps exactly as if asked for 2, and not as if asked for 1."""
    build = _synthetic_grid((13, 17, 17), seed=11)

    def step(n_levels):
        grid = build()
        conf = _conf(fac_mgrid=0.2, n_levels=n_levels, sf_resid=sf_irs)
        ember.solver._scree_step(grid, conf, i_step=0)
        return grid[0].conserved_nd.copy()

    np.testing.assert_array_equal(step(3), step(2))
    assert not np.array_equal(step(2), step(1))


def test_scree_step_runs_a_block_that_divides_into_none_plain():
    """Odd cell counts divide into no levels: the step is the plain one."""
    build = _synthetic_grid((10, 10, 10), seed=12)

    def step(fac_mgrid, n_levels):
        grid = build()
        conf = _conf(fac_mgrid=fac_mgrid, n_levels=n_levels)
        ember.solver._scree_step(grid, conf, i_step=0)
        return grid[0].conserved_nd.copy()

    np.testing.assert_array_equal(step(0.2, 2), step(0.0, 0))


def test_rk_stage_runs_a_block_at_the_levels_it_divides_into():
    """The RK stage takes the same per-block depth as scree."""
    build = _synthetic_grid((13, 17, 17), seed=13)

    def stage(n_levels):
        grid = build()
        grid[0].store[...] = grid[0].conserved_nd
        conf = _conf(n_stage=2, fac_mgrid=0.2, n_levels=n_levels)
        ember.solver._advance_rk_stage_mg(grid, conf, i_stage=0, i_step=0)
        return grid[0].conserved_nd.copy()

    np.testing.assert_array_equal(stage(3), stage(2))
    assert not np.array_equal(stage(2), stage(1))


@pytest.fixture(scope="module")
def duct_grid_builder():
    """Factory for a small single-block duct with inlet/outlet patches."""

    def _build():
        shape = (17, 17, 17)  # 16 cells, divisible by 2**2
        L = 0.05
        fluid = ember.fluid.PerfectFluid(
            cp=1005.0, gamma=1.4, mu=1.0e-3, Pr=0.72, T_dtm=400.0
        )
        # A whole blade passage, so the characteristic inlet and outlet attach.
        Nb = 157
        pitch = 2.0 * np.pi / Nb
        xrt = util.linmesh3([0.0, L], [1.0, 1.0 + L], [0.0, pitch], shape)

        block = ember.block.Block(shape=shape)
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])
        block.set_Nb(Nb)
        block.set_fluid(fluid)

        rho_o, e_o = fluid.set_P_T(1.0e5, 300.0)
        ho = fluid.get_h(rho_o, e_o)
        so = fluid.get_s(rho_o, e_o)
        a_o = fluid.get_a(rho_o, e_o)
        Ma = 0.3
        ember.set_iterative.set_ho_s_Ma_Alpha_Beta(block, ho, so, Ma, 0.0, 0.0)

        # Perturb Vx with a streamwise ramp so the march has a real transient
        # to relax, rather than starting at (near) its own steady state.
        Vx = np.asarray(block.Vx)
        ramp = np.linspace(0.95, 1.05, shape[0], dtype=Vx.dtype)
        block.set_Vx(Vx * ramp[:, None, None])

        block.patches.extend(
            [ember.patch.InletPatch(i=0), ember.patch.OutletPatch(i=-1)]
        )

        Po_in = block.Po[0].mean()
        To_in = block.To[0].mean()
        Alpha_in = block.Alpha[0].mean()
        P_out = block.P[-1].mean()
        T_out = block.T[-1].mean()

        grid = ember.grid.Grid([block])
        grid.set_L_ref(L)
        inlet = grid.patches.inlet[0]
        inlet.set_Po_To(Po_in, To_in)
        inlet.set_Alpha(Alpha_in)
        inlet.set_Beta(0.0)
        grid.patches.outlet[0].set_P(P_out)
        grid.set_fluid(
            fluid.change_datum(P_out, T_out).change_ref(
                rho_o, Ma * a_o, block.Rgas.mean()
            )
        )
        grid.calculate_wdist()
        return grid

    return _build


def test_adaptive_smoothing_marches_without_diverging(duct_grid_builder):
    """The ``adaptive_smoothing`` flag survives a real march end to end.

    Exercises the wiring the unit tests cannot: the sensor reads P_nd/T_nd
    recomputed from the freshly stepped state, and sf2n/dx are carved from the
    shared scratch arena alongside every other phase of the step. A stale
    cache, an undersized arena or an overlapping carve would show up here as a
    divergence or a non-finite state rather than a wrong number.
    """
    common = {
        "n_step": 50,
        "n_step_log": 10,
        "n_step_avg": 1,
        "cfl": 0.17,
        "n_stage": 0,
        "inviscid": True,
        "n_levels": 0,
        "fac_mgrid": 0.0,
    }

    grid_const = duct_grid_builder()
    hist_const = ember.solver.Solver(adaptive_smoothing=False, **common).run(grid_const)

    grid_adapt = duct_grid_builder()
    hist_adapt = ember.solver.Solver(adaptive_smoothing=True, **common).run(grid_adapt)

    assert not hist_const.diverged
    assert not hist_adapt.diverged, "adaptive smoothing diverged where constant did not"

    for block in grid_adapt:
        assert np.all(np.isfinite(block.conserved_nd)), "non-finite state after march"

    # The sensor fires somewhere in a duct with a developing solution, so the
    # two marches must not land on the same state -- otherwise the flag is
    # silently inert.
    assert not np.allclose(
        grid_const[0].conserved_nd, grid_adapt[0].conserved_nd, atol=1e-8
    ), "adaptive_smoothing had no effect on the march"


def test_scree_mg_converges_faster_than_plain_scree(duct_grid_builder):
    """A small synthetic duct converges further with multigrid than without."""
    n_step = 100
    common = {
        "n_step": n_step,
        "n_step_log": 10,
        "n_step_avg": 1,
        # cfl in true-Courant units after the max-of-directional-radii timestep
        # normalisation (~0.17 here reproduces the physical step the old
        # sum-normalised cfl=0.4 gave, comfortably below the ~0.577 scree limit).
        "cfl": 0.17,
        "n_stage": 0,
        "inviscid": True,
    }

    grid_plain = duct_grid_builder()
    hist_plain = ember.solver.Solver(n_levels=0, fac_mgrid=0.0, **common).run(
        grid_plain
    )

    grid_mg = duct_grid_builder()
    hist_mg = ember.solver.Solver(n_levels=2, fac_mgrid=0.2, **common).run(grid_mg)

    assert not hist_plain.diverged
    assert not hist_mg.diverged

    # The fixed-CFL march oscillates step to step (visible in both traces), so
    # compare the mean over the logged history rather than a single endpoint
    # -- a single-point comparison is noise-dominated and can land on either
    # side depending on exactly where the oscillation is sampled.
    n_plain = hist_plain.i_log + 1
    n_mg = hist_mg.i_log + 1
    resid_plain = np.abs(
        np.asarray(hist_plain.residual, dtype=float)[:n_plain, 4]
    ).mean()
    resid_mg = np.abs(np.asarray(hist_mg.residual, dtype=float)[:n_mg, 4]).mean()
    assert resid_mg < resid_plain


def test_run_returns_trimmed_history_on_divergence(duct_grid_builder):
    """A blown-up march hands back only the rows it logged, all of them finite."""
    grid = duct_grid_builder()

    # Reversed flow is expected once the march blows up, so give the outlet a
    # backflow state; without it the patch raises before check_nan can fire.
    block = grid[0]
    fluid = block.fluid
    rho_o, e_o = fluid.set_P_T(1.0e5, 300.0)
    outlet = grid.patches.outlet[0]
    outlet.set_backflow_ho_s(fluid.get_h(rho_o, e_o), fluid.get_s(rho_o, e_o))
    outlet.set_backflow_Vt(0.0)

    n_step, n_step_log = 20, 2
    n_alloc = -(-n_step // n_step_log)  # what from_grid would have allocated
    conf = ember.solver.Solver(
        n_step=n_step,
        n_step_log=n_step_log,
        n_step_avg=1,
        cfl=50.0,  # far past the stability limit, so this must blow up
        n_stage=0,
        n_levels=2,
        fac_mgrid=0.4,
        lag_mgrid=0.0,  # with it the march blows up without the warning below
        sf_resid=0.0,
        inviscid=False,
    )

    # A field on its way to NaN drives temperature negative, so the entropy
    # log() legitimately goes invalid before check_nan trips. The boundary mean
    # state goes supersonic on the way too, which the characteristic conditions
    # warn about and march on through. Both are expected of a run that is
    # blowing up, and the suite turns warnings into errors, so scope them to
    # the march itself.
    with (
        np.errstate(invalid="ignore", divide="ignore", over="ignore"),
        pytest.warns(UnsupportedMeanStateWarning),
    ):
        hist = conf.run(grid)

    assert hist.diverged
    assert hist.shape[0] < n_alloc  # the unwritten tail is gone
    assert hist.i_log + 1 == hist.shape[0]  # and i_log still agrees with it

    # Nothing for a caller to mask: every row that survived holds real data.
    for name in ("i_step", "err_mdot", "zeta"):
        assert np.isfinite(np.asarray(getattr(hist, name), dtype=float)).all(), name
    assert np.isfinite(np.asarray(hist.residual, dtype=float)).all()


if __name__ == "__main__":
    pytest.main([__file__])
