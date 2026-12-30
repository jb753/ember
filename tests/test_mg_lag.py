"""Tests for the lagged total-change multigrid correction, Solver.lag_mgrid.

The smoothing filter acts outside the residual, so at a converged state the
residual balances it instead of vanishing, and plain block-sum multigrid keeps
pushing. The correction replaces the level-1 sums ``s`` of the fine quantity by
``s + L``, ``L`` following ``A - s_prev`` with a relaxation factor, ``A`` the
previous step's realised change less its coarse part, converted back to residual
units (mg_lag.f90), so that the coarse correction vanishes at a converged state.

Test cases:
- test_default, test_out_of_range_raises: the setting
- test_capture_matches_numpy, test_add_coarse_matches_numpy: the two kernels
- test_capture_returns_a_uniform_increment_exactly: a fine increment of
  uniform q converts back to q on any dt field, the property that keeps the
  clustered wall stable
- test_save_only_does_not_change_the_march, test_equal_terms_cancel: the
  engine's use_rd = 1 and 2
- test_relaxation_matches_its_recursion: L over several steps, against numpy
- test_first_step_runs_multigrid_free: the first step only records, with no
  coarse correction, scree and RK
- test_each_march_starts_afresh: nothing in the persistent stores reaches the
  next march, scree and RK
- test_lag_holds_a_converged_state: from a state converged without multigrid,
  multigrid with the lag ends where multigrid off does, scree and RK; without
  it, it drifts
"""

import logging

import ember.fortran
import numpy as np
import pytest

import ember._multigrid
import ember.grid
import ember.solver
from ember import _buffers
from ember.cases import build_duct_grid, er_for_duct_yplus

NP = 5


def _F(x):
    return np.asfortranarray(np.asarray(x, dtype=np.float32))


def _node_weights(shape):
    w = [np.full(n, 0.5) for n in shape]
    for a in w:
        a[0] = a[-1] = 1.0
    return w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]


def _corners():
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                yield di, dj, dk


def _c2n(x, shape):
    """cell_to_node: the partition-of-unity scatter, float64."""
    ni, nj, nk = shape
    out = np.zeros((ni, nj, nk) + x.shape[3:])
    for di, dj, dk in _corners():
        out[di : ni - 1 + di, dj : nj - 1 + dj, dk : nk - 1 + dk] += x
    w = _node_weights(shape)
    return out * w.reshape(w.shape + (1,) * (x.ndim - 3))


def _n2c_M(y):
    """The scatter's transpose, normalised per cell to reproduce constants."""
    ni, nj, nk = y.shape[:3]
    w = _node_weights((ni, nj, nk))
    yw = y * w.reshape(w.shape + (1,) * (y.ndim - 3))
    out = np.zeros((ni - 1, nj - 1, nk - 1) + y.shape[3:])
    norm = np.zeros((ni - 1, nj - 1, nk - 1))
    for di, dj, dk in _corners():
        out += yw[di : ni - 1 + di, dj : nj - 1 + dj, dk : nk - 1 + dk]
        norm += w[di : ni - 1 + di, dj : nj - 1 + dj, dk : nk - 1 + dk]
    return out / norm.reshape(norm.shape + (1,) * (y.ndim - 3))


def _cube_sum(x, b=2):
    ci, cj, ck = (n // b for n in x.shape[:3])
    y = x[: ci * b, : cj * b, : ck * b].reshape((ci, b, cj, b, ck, b) + x.shape[3:])
    return y.sum(axis=(1, 3, 5))


def _inject(x, b=2):
    for ax in range(3):
        x = np.repeat(x, b, axis=ax)
    return x


def _node_dt(dt):
    """P(dt): each node's mean over the cells round it."""
    shape = tuple(n + 1 for n in dt.shape)
    count = _c2n(np.ones(dt.shape), shape)
    return _c2n(dt, shape) / count


def _capture_ref(cons, w, dt, cfl):
    e = cons.astype(np.float64) - w
    return _cube_sum(_n2c_M(e / (cfl * _node_dt(dt)[..., None])))


def _random_block(seed, shape=(13, 9, 17)):
    rng = np.random.default_rng(seed)
    ni, nj, nk = shape
    cons = _F(rng.standard_normal((ni, nj, nk, NP)))
    w = _F(rng.standard_normal((ni, nj, nk, NP)))
    dt = _F(0.5 + rng.random((ni - 1, nj - 1, nk - 1)))
    return rng, cons, w, dt


def test_default():
    assert ember.solver.Solver(n_step=1).lag_mgrid == 0.5


@pytest.mark.parametrize("factor", [-0.1, 1.1])
def test_out_of_range_raises(factor):
    with pytest.raises(ValueError, match="lag_mgrid"):
        ember.solver.Solver(n_step=1, lag_mgrid=factor)


def test_capture_matches_numpy():
    _, cons, w, dt = _random_block(1)
    w0 = w.copy(order="F")
    ni, nj, nk = cons.shape[:3]
    rde = _F(np.zeros(((ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2, NP)))
    ember.fortran.mg_lag_capture(
        cons=cons,
        w=w,
        dt_vol=dt,
        cfl=0.7,
        rde=rde,
        gn=_F(np.zeros((ni, nj, nk))),
    )
    ref = _capture_ref(cons, w0, dt, 0.7)
    np.testing.assert_allclose(rde, ref, rtol=1e-5, atol=1e-5 * np.abs(ref).max())
    # The second pass rolls W to the current state, bitwise
    assert np.array_equal(w, cons)


def test_add_coarse_matches_numpy():
    rng, _, w, _ = _random_block(2)
    ni, nj, nk = w.shape[:3]
    c1 = _F(rng.standard_normal(((ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2, NP)))
    ref = w.astype(np.float64) + _c2n(_inject(c1.astype(np.float64)), (ni, nj, nk))
    ember.fortran.mg_lag_add_coarse(w=w, c1=c1)
    np.testing.assert_allclose(w, ref, rtol=1e-6, atol=1e-6)


def test_capture_returns_a_uniform_increment_exactly():
    """W + P(cfl dt q) for q uniform per variable converts back to 8 q per cube.

    dt varies by an order of magnitude from cell to cell here, as it does
    across a clustered wall. Dividing by each cell's own dt instead of each
    node's would not reproduce q, and that mismatch is what grew at the duct's
    walls.
    """
    rng, _, w, _ = _random_block(3)
    ni, nj, nk = w.shape[:3]
    dt = _F(10.0 ** rng.uniform(-1.0, 0.0, (ni - 1, nj - 1, nk - 1)))
    q = np.array([1.0, -2.0, 0.5, 3.0, -0.25])
    cfl = 0.8
    inc = _c2n(cfl * dt.astype(np.float64)[..., None] * q, (ni, nj, nk))
    cons = _F(w + inc)
    rde = _F(np.zeros(((ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2, NP)))
    ember.fortran.mg_lag_capture(
        cons=cons,
        w=w,
        dt_vol=dt,
        cfl=cfl,
        rde=rde,
        gn=_F(np.zeros((ni, nj, nk))),
    )
    np.testing.assert_allclose(rde, np.broadcast_to(8.0 * q, rde.shape), rtol=2e-4)


def _scree_call(inp, use_rd, rde, qs1, n_levels=2, rf_lag=1.0):
    """One scree_mg_noirs call on copies of the inputs."""
    residual, store, dt, vol, cons = (inp[k] for k in ("r", "h", "dt", "vol", "u"))
    ni, nj, nk = cons.shape[:3]
    nc1 = ((ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2)
    n_corr, n_tri = ember._multigrid.coarse_scratch_sizes(ni, nj, nk, n_levels)
    cons = cons.copy(order="F")
    store = store.copy(order="F")

    def Z(*shape):
        return _F(np.zeros(shape))

    ember.fortran.scree_mg_noirs(
        cons=cons,
        residual=residual,
        store=store,
        dt_vol=dt,
        vol=vol,
        cfl=0.5,
        fmgrid=0.3,
        expon_mgrid=2.0,
        sf_irs=0.0,
        n_levels=n_levels,
        rbuf=Z(ni - 1, nj - 1, NP + 1, 2),
        tpool=_buffers.omp_pool((ni - 1) * (nj - 1) * (NP + 1) * 2),
        dtblk=Z(*nc1),
        rawbuf=Z(*nc1, NP),
        sdt=Z(*nc1),
        sv=Z(*nc1),
        corr_all=Z(n_corr),
        triw=Z(n_tri),
        rfac=Z(NP),
        dampin=0.0,
        rde=rde,
        qs1=qs1,
        use_rd=use_rd,
        rf_lag=rf_lag,
    )
    return cons, store


def _scree_inputs(seed=4, shape=(17, 9, 13)):
    rng = np.random.default_rng(seed)
    ni, nj, nk = shape
    cell = (ni - 1, nj - 1, nk - 1)
    return {
        "r": _F(rng.standard_normal(cell + (NP,))),
        "h": _F(rng.standard_normal(cell + (NP,))),
        "dt": _F(0.5 + rng.random(cell)),
        "vol": _F(0.5 + rng.random(cell)),
        "u": _F(rng.standard_normal(shape + (NP,))),
    }


def _nc1(inp):
    ni, nj, nk = inp["u"].shape[:3]
    return ((ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2, NP)


def test_save_only_does_not_change_the_march():
    """use_rd = 1 records minus the level-1 sums of q = 2 r - h, and only that."""
    inp = _scree_inputs()
    off = _scree_call(inp, 0, _F(np.zeros(_nc1(inp))), _F(np.zeros(_nc1(inp))))
    qs1 = _F(np.zeros(_nc1(inp)))
    on = _scree_call(inp, 1, _F(np.zeros(_nc1(inp))), qs1)
    assert np.array_equal(off[0], on[0])
    assert np.array_equal(off[1], on[1])
    q = 2.0 * inp["r"].astype(np.float64) - inp["h"]
    np.testing.assert_allclose(qs1, -_cube_sum(q), rtol=1e-5, atol=1e-5)


def test_equal_terms_cancel():
    """Unrelaxed, use_rd = 2 with A equal to the saved sums marches as use_rd = 0.

    s + A - s_prev is s when A = s_prev, to rounding; and the saved sums, held
    negated, are rolled to this call's s.
    """
    inp = _scree_inputs(5)
    rng = np.random.default_rng(6)
    off = _scree_call(inp, 0, _F(np.zeros(_nc1(inp))), _F(np.zeros(_nc1(inp))))
    a = _F(rng.standard_normal(_nc1(inp)))
    qs1 = -a
    on = _scree_call(inp, 2, a, qs1)
    np.testing.assert_allclose(on[0], off[0], rtol=1e-5, atol=1e-5)
    q = 2.0 * inp["r"].astype(np.float64) - inp["h"]
    np.testing.assert_allclose(qs1, -_cube_sum(q), rtol=1e-5, atol=1e-5)
    # And a different A does change the march
    on2 = _scree_call(inp, 2, _F(a + 1.0), -a)
    assert not np.allclose(on2[0], off[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rf", [1.0, 0.5, 0.2])
def test_relaxation_matches_its_recursion(rf):
    """Several calls restrict s + L, L = rf (A - s_prev) + (1 - rf) L_prev.

    From L = -s after the first, recording, call. The engine folds L and s_prev
    into one array, so this checks that against holding them apart: adding L to
    the plain sums through A, unrelaxed and with no history, marches the same.
    """
    inps = [_scree_inputs(seed) for seed in (7, 8, 9, 10)]
    zero = _F(np.zeros(_nc1(inps[0])))
    rng = np.random.default_rng(11)

    def sums(inp):
        return _cube_sum(2.0 * inp["r"].astype(np.float64) - inp["h"])

    qs1 = zero.copy(order="F")
    _scree_call(inps[0], 1, zero, qs1, rf_lag=rf)
    s_prev = sums(inps[0])
    L = -s_prev
    for inp in inps[1:]:
        a = _F(rng.standard_normal(_nc1(inp)))
        on = _scree_call(inp, 2, a, qs1, rf_lag=rf)
        L = rf * (a - s_prev) + (1.0 - rf) * L
        ref = _scree_call(inp, 2, _F(L), zero.copy(order="F"))
        np.testing.assert_allclose(on[0], ref[0], rtol=1e-5, atol=2e-5)
        s_prev = sums(inp)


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
