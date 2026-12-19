"""Tests for the multigrid pressure sensor, Solver.sensor_mgrid.

The sensor weights each cube's coarse correction by w = s0/(s0 + s), s the
JST pressure sensor's largest value over the cube's nodes. These tests pin the
setting, the kernel against numpy, and the plumbing; the OH compressor runs
in docs/dev/mg_oh_compressor.md cover the effect on a real case.

Test cases:
- test_default_off: the threshold defaults to 0, off
- test_rejects_bad_values: a negative threshold, the scree integrator
- test_weight_matches_numpy: the kernel's cube maxima, weights and count
  below 0.5 against a numpy evaluation on a marched block
- test_unit_weights_match_off: a threshold so high that every weight is
  exactly 1 marches bitwise as the sensor off does
- test_weights_cut_the_march_back: a threshold inside the sensor's range
  gives weights in [0, 1], some below 0.5, and a different, finite march
- test_refresh_cadence: the weights are refreshed on steps 0, every,
  2*every, ...
"""

import numpy as np
import pytest

import ember.fortran
import ember.solver
from ember.cases import build_duct_grid


def _conf(**kwargs):
    settings = dict(
        n_step=8,
        n_step_log=8,
        cfl=1.0,
        n_stage=4,
        n_levels=2,
        fac_mgrid=0.2,
        sf_resid=1.0,
        inviscid=True,
    )
    settings.update(kwargs)
    return ember.solver.Solver(**settings)


def _march(**kwargs):
    grid = build_duct_grid(30_000, nj=33, nk=29)
    hist = _conf(**kwargs).run(grid)
    assert not hist.diverged
    return grid


def test_default_off():
    assert _conf().sensor_mgrid == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(sensor_mgrid=-1e-3),
        dict(sensor_mgrid=1e-3, n_stage=0),
    ],
)
def test_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        _conf(**kwargs)


def _node_sensor(P):
    """JST sensor per node, largest over the index directions, 0 at faces."""
    P = P.astype(np.float64)
    s = np.zeros_like(P)
    for ax in range(3):
        n = P.shape[ax]
        c = [slice(None)] * 3
        m = [slice(None)] * 3
        p = [slice(None)] * 3
        c[ax], m[ax], p[ax] = slice(1, n - 1), slice(0, n - 2), slice(2, n)
        c, m, p = tuple(c), tuple(m), tuple(p)
        num = np.abs(P[p] - 2 * P[c] + P[m])
        den = P[p] + 2 * P[c] + P[m]
        s[c] = np.maximum(s[c], num / den)
    return s


def test_weight_matches_numpy():
    grid = _march()
    block = grid[0]
    b = 4
    s0 = 1e-4
    nc = [(n - 1) // 2 for n in block.shape]
    nb = [(n - 1) // b for n in block.shape]
    w1 = np.full(nc, -1.0, dtype=np.float32, order="F")
    cube = np.zeros(nb, dtype=np.float32, order="F")
    nlow = ember.fortran.mg_sensor_weight(p=block.P_nd, w1=w1, cube=cube, s0=s0, b=b)

    s = _node_sensor(np.asarray(block.P_nd))
    ref = np.zeros(nb)
    for ib in range(nb[0]):
        for jb in range(nb[1]):
            for kb in range(nb[2]):
                ref[ib, jb, kb] = s[
                    ib * b : (ib + 1) * b + 1,
                    jb * b : (jb + 1) * b + 1,
                    kb * b : (kb + 1) * b + 1,
                ].max()
    # The second difference of a float32 pressure cancels to about 1e-3 of P,
    # so the kernel agrees with float64 to about 1e-4 relative
    np.testing.assert_allclose(cube, ref, rtol=2e-4)

    w_ref = s0 / (s0 + ref)
    h = b // 2
    w_cells = np.repeat(np.repeat(np.repeat(w_ref, h, 0), h, 1), h, 2)
    n = w_cells.shape
    np.testing.assert_allclose(w1[: n[0], : n[1], : n[2]], w_cells, rtol=2e-4)
    # Level-1 cells outside every whole cube are left as they were
    assert np.all(w1[n[0] :] == -1.0)
    assert np.all(w1[:, n[1] :] == -1.0)
    assert np.all(w1[:, :, n[2] :] == -1.0)
    assert nlow == b**3 * np.count_nonzero(w_ref < 0.5)
    assert nlow > 0


def test_unit_weights_match_off():
    off = _march()
    on = _march(sensor_mgrid=1e30)
    assert np.all(on[0]._mg_w1 == 1.0)
    for b_off, b_on in zip(off, on):
        assert np.array_equal(b_off.conserved_nd, b_on.conserved_nd)


def test_weights_cut_the_march_back():
    off = _march()
    on = _march(sensor_mgrid=1e-4)
    w = np.concatenate([b._mg_w1.ravel() for b in on])
    assert w.min() >= 0.0 and w.max() <= 1.0
    assert np.any(w < 0.5)
    for b in on:
        assert np.all(np.isfinite(b.conserved_nd))
    assert not all(
        np.array_equal(a.conserved_nd, b.conserved_nd) for a, b in zip(off, on)
    )


def test_refresh_cadence(monkeypatch):
    steps = []
    orig = ember.solver._mg_sensor_update
    orig_step = ember.solver._rk_step

    def step_spy(grid, conf, i_step=0):
        steps.append(i_step)
        return orig_step(grid, conf, i_step)

    def update_spy(grid, conf):
        refreshed.append(steps[-1])
        return orig(grid, conf)

    refreshed = []
    monkeypatch.setattr(ember.solver, "_rk_step", step_spy)
    monkeypatch.setattr(ember.solver, "_mg_sensor_update", update_spy)
    monkeypatch.setattr(ember.solver, "_MG_SENSOR_EVERY", 3)
    _march(sensor_mgrid=1e-3)
    assert refreshed == [0, 3, 6]
