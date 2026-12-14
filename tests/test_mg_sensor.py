"""Tests for the multigrid pressure sensor, Solver.mg_sensor.

The sensor weights each cube's coarse correction by w = 1/(1 + (s/s0)**p).
These tests pin the settings and the plumbing rather than the arithmetic,
which the OH compressor runs in docs/dev/mg_oh_compressor.md cover.

Test cases:
- test_defaults: off, p 1, the block's own depth, no dilation, every 10 steps
- test_rejects_bad_values: negative threshold, the scree integrator, p <= 0,
  a refresh interval below 1, negative cube level or dilation
- test_unit_weights_match_off: a threshold so high that every weight is
  exactly 1 marches bitwise as the sensor off does
- test_weights_cut_the_march_back: a threshold inside the sensor's range
  gives weights in [0, 1], some below 0.5, and a different, finite march
- test_refresh_cadence: the weights are refreshed on steps 0, every,
  2*every, ...
"""

import numpy as np
import pytest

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


def test_defaults():
    conf = _conf()
    assert conf.mg_sensor == 0.0
    assert conf.mg_sensor_pow == 1.0
    assert conf.mg_sensor_cube == 0
    assert conf.mg_sensor_dilate == 0
    assert conf.mg_sensor_every == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(mg_sensor=-1e-3),
        dict(mg_sensor=1e-3, n_stage=0),
        dict(mg_sensor=1e-3, mg_sensor_pow=0.0),
        dict(mg_sensor=1e-3, mg_sensor_every=0),
        dict(mg_sensor=1e-3, mg_sensor_cube=-1),
        dict(mg_sensor=1e-3, mg_sensor_dilate=-1),
    ],
)
def test_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        _conf(**kwargs)


def test_unit_weights_match_off():
    off = _march()
    on = _march(mg_sensor=1e30)
    assert np.all(on[0]._mg_w1 == 1.0)
    for b_off, b_on in zip(off, on):
        assert np.array_equal(b_off.conserved_nd, b_on.conserved_nd)


def test_weights_cut_the_march_back():
    off = _march()
    on = _march(mg_sensor=1e-4)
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
    orig_step = ember.solver.rk_step

    def step_spy(grid, conf, i_step=0):
        steps.append(i_step)
        return orig_step(grid, conf, i_step)

    def update_spy(grid, conf):
        refreshed.append(steps[-1])
        return orig(grid, conf)

    refreshed = []
    monkeypatch.setattr(ember.solver, "rk_step", step_spy)
    monkeypatch.setattr(ember.solver, "_mg_sensor_update", update_spy)
    _march(mg_sensor=1e-3, mg_sensor_every=3)
    assert refreshed == [0, 3, 6]
