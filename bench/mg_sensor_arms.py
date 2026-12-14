"""Price the sensor-weighted multigrid against the plain multigrid RK stage.

One arm per process (`--arm`), timed on a duct block at the OH compressor's
settings (3 levels, coarse IRS, fac_mgrid 0.2, expon 2, dampin 25 shared):

  off   rk_mg_irs with the sensor off (use_w1 = 0)
  sens  rk_mg_irs with the weight per level-1 cell (use_w1 = 1)
  upd   mg_sensor_weight, the per-cell sensor pass
  upd1  mg_sensor_weight1, the per-cube pass into the level-1 weight, which
        the solver runs every 10th step

Prints one JSON line: arm, ncell, threads, per-call seconds (min, median).
The weights are a real sensor field from a swirled duct with s0 set so about
a third of the cells are cut back, as on the compressor.
"""

import argparse
import json
import time

import numpy as np

import ember.fortran
import ember.solver
from ember import util

from residual_arms import build_case, swirl
from rk_arms import seed_stage

N_LEVELS = 3
ALPHA = 1.0
CFL = 4.0
FAC_MGRID = 0.2
EXPON_MGRID = 2.0
SF_IRS = 1.0
DAMPIN = 25.0


def setup(ncell):
    grid, b = build_case(ncell)
    swirl(b)
    grid.update_residual()
    seed_stage(b)
    ni, nj, nk = b.shape
    rbuf, *mg_bufs = util.carve_view(
        b.scratch,
        (ni - 1, nj - 1, 6, 2),
        *ember.solver.mg_coarse_shapes(ni, nj, nk, N_LEVELS),
    )
    kw = dict(
        cons=b.conserved_nd,
        snapshot=b.store,
        residual=b.residual_nd,
        dt_vol=b.dt_vol_nd,
        vol=b.vol_nd,
        alpha=ALPHA,
        cfl=CFL,
        fmgrid=FAC_MGRID,
        expon_mgrid=EXPON_MGRID,
        sf_irs=SF_IRS,
        n_levels=N_LEVELS,
        rbuf=rbuf,
        rfac=b.damp_rfac,
        dampin=DAMPIN,
        damp_shared=1,
        **dict(zip(ember.solver.MG_COARSE_NAMES, mg_bufs)),
        tpool=util.omp_pool((ni - 1) * (nj - 1) * 12),
    )
    w = np.ones(b.shape_cell, dtype=np.float32, order="F")
    # s0 at the 65th percentile of the cube sensor, so about a third of the
    # cells get a weight below 0.5
    ember.fortran.mg_sensor_weight(p=b.P_nd, w=w, s0=1.0, b=2**N_LEVELS, ndil=0, pw=1.0)
    s = 1.0 / w - 1.0  # w = 1/(1 + s) at s0 = 1, p = 1
    s0 = float(np.quantile(s, 0.65))
    ember.fortran.mg_sensor_weight(p=b.P_nd, w=w, s0=s0, b=2**N_LEVELS, ndil=0, pw=1.0)
    qbuf = np.zeros(tuple(b.shape_cell) + (5,), dtype=np.float32, order="F")
    return grid, b, kw, w, qbuf, s0


def arms(b, kw, w, qbuf, s0):
    ni, nj, nk = b.shape
    w1 = np.asfortranarray(w[::2, ::2, ::2])
    bb = 2**N_LEVELS
    cube = np.zeros([(n - 1) // bb for n in b.shape], dtype=np.float32, order="F")

    def off():
        ember.fortran.rk_mg_irs(qc=b.residual_nd, w1=kw["dtblk"], use_w1=0, **kw)

    def sens():
        ember.fortran.rk_mg_irs(qc=b.residual_nd, w1=w1, use_w1=1, **kw)

    def upd():
        ember.fortran.mg_sensor_weight(
            p=b.P_nd, w=w, s0=s0, b=bb, ndil=0, pw=1.0
        )

    def upd1():
        ember.fortran.mg_sensor_weight1(
            p=b.P_nd, w1=w1, cube=cube, s0=s0, b=bb, ndil=0, pw=1.0
        )

    return dict(off=off, sens=sens, upd=upd, upd1=upd1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncell", type=int, default=1_000_000)
    ap.add_argument("--arm", default="off")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    grid, b, kw, w, qbuf, s0 = setup(args.ncell)
    fn = arms(b, kw, w, qbuf, s0)[args.arm]
    for _ in range(3):
        fn()
        b.conserved_nd[...] = b.store
    t = []
    for _ in range(args.reps):
        b.conserved_nd[...] = b.store
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    t = np.array(t)
    print(
        json.dumps(
            dict(
                arm=args.arm,
                label=args.label,
                ncell=int(np.prod(b.shape_cell)),
                frac_low=float(np.mean(w < 0.5)),
                min=float(t.min()),
                median=float(np.median(t)),
            )
        )
    )


if __name__ == "__main__":
    main()
