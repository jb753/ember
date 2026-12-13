"""Arm definitions for the RK stage advance, `advance_rk_stage_mg`'s kernels.

WHY THIS EXISTS. A whole-step line profile of the default configuration
(1M-cell duct, n_stage=4, cfl=2, n_levels=3, sf_resid=1.0) puts
`advance_rk_stage_mg` at 21% of a serial step and 22.5% of an 8-rank
socket-contended one -- the LARGEST single phase under contention, ahead of
`set_residual`. It had never been in this harness: every tracked result in
bench/results/ is a residual, IRS or viscous number. This module is its
counterpart of `residual_arms.py`/`irs_arms.py`, so
`bench_prod_baseline.py --kernel rk` can time it under the protocol the
README mandates.

The arms are CONFIGURATIONS of production, not competing implementations of
one thing, and they are here to attribute the phase's cost rather than to
race:

  rk       rk_mg_irs    -- production as the solver defaults run it:
                          n_levels=3 coarse levels, coarse-IRS on
  rknoirs  rk_mg_noirs  -- the same stage with the coarse residual left
                          unsmoothed, which is what sf_resid=0 dispatches.
                          The difference prices the coarse smoother.
  rkplain  rk_plain     -- fine RK term and scatter only, the n_levels=0
                          fast path. The difference from `rknoirs` prices
                          the whole restrict/prolong machinery.

The scree counterparts (`scree`, `screenoirs`, `screeplain`) price the same
three configurations for the Denton scheme, and the phase arms time the
pieces the wrappers compose: `formq` (scree_form_q), `roll` (scree_roll),
`collapse` (mg_collapse_levels), `scatter` (mg_fine_scatter, the fused fine
term + injected correction + cell->node scatter) and `c2n`
(cell_to_node_generic, rk_plain's scatter). mg_restrict_levels has no arm:
f2py routes its `smoother` callback through Python, so it cannot be handed
the Fortran smoother. Price it by difference, rknoirs - scatter - collapse.

They compute different things, so there is no cross-arm value gate; the gate
that matters for the instrument is IDEMPOTENCE. Each kernel reads the frozen
step-top snapshot and writes `cons`, so rep n of a timed loop must produce
exactly what rep 1 did -- otherwise the reps are not measuring one operation.
`check_correctness` asserts that bitwise, per arm, and also that no arm
leaves subnormals behind in `cons` (they are slow on this hardware and would
bias every later rep).
"""

import argparse

import numpy as np

import ember.fortran
import ember.grid  # noqa: F401  (build_case returned a live grid)
import ember.solver
from ember import util

from residual_arms import build_case, swirl  # noqa: F401  (re-export)

RK_ARMS = (
    "rk",
    "rknoirs",
    "rkplain",
    "scree",
    "screenoirs",
    "screeplain",
    "formq",
    "roll",
    "collapse",
    "scatter",
    "c2n",
)

ENTRY = {
    "rk": "rk_mg_irs",
    "rknoirs": "rk_mg_noirs",
    "rkplain": "rk_plain",
    "scree": "scree_mg_irs",
    "screenoirs": "scree_mg_noirs",
    "screeplain": "scree_plain",
    "formq": "scree_form_q",
    "roll": "scree_roll",
    "collapse": "mg_collapse_levels",
    "scatter": "mg_fine_scatter",
    "c2n": "cell_to_node_generic",
}

# Arms that are not idempotent by construction, but whose reps are still
# timing-equivalent: the scree arms scatter onto cons in place (scree's
# frozen-in-place base), so cons drifts by one increment per rep; collapse
# sums the levels in place, so corr_all grows linearly. Neither changes the
# work done, and check_correctness still asserts finite and subnormal-free.
DRIFTING = ("scree", "screenoirs", "screeplain", "collapse")

# The solver defaults these arms are measured at (ember.solver.Solver), so the
# timing describes the configuration a real run marches in rather than one
# invented here. cfl matches the whole-step profile that motivated the module.
ALPHA = 1.0  # final RK stage: alpha = 1/(n_stage - k) with k = n_stage-1
CFL = 2.0
N_LEVELS = 3
FAC_MGRID = 0.2
EXPON_MGRID = 1.414
SF_IRS = 1.0
DAMPIN = 0.0


def seed_stage(b):
    """Populate what a stage reads: the snapshot, the residual and dt_vol.

    `build_case` already leaves dt_vol and (via update_sources) the fields the
    residual is built from; this evaluates the residual itself and freezes the
    step-top snapshot exactly as `rk_step` does before its first stage.

    The scree arms also need the Denton history (the previous residual).
    Seeding it EQUAL to the residual makes the history a fixed point:
    form_q gives q = 2r - r = r in place and the roll writes r back, so every
    rep of the scree and form_q arms does the same arithmetic on the same
    values. It is a separate array, not b.store, which is the RK snapshot.
    """
    b.store[...] = b.conserved_nd
    b.bench_hist = np.array(b.residual_nd, order="F", copy=True)
    return b


def build_kwargs(b):
    """Production's carve, taken from `advance_rk_stage_mg` itself.

    The multigrid scratch and the increment buffer are live at the same time,
    so they come from ONE carve -- see `ember.solver.mg_coarse_shapes`.
    """
    ni, nj, nk = b.shape
    rbuf, *mg_bufs = util.carve_view(
        b.scratch,
        (ni - 1, nj - 1, 6, 2),
        *ember.solver.mg_coarse_shapes(ni, nj, nk, N_LEVELS),
    )
    mg_scratch = dict(zip(ember.solver.MG_COARSE_NAMES, mg_bufs))
    common = dict(
        cons=b.conserved_nd,
        snapshot=b.store,
        residual=b.residual_nd,
        dt_vol=b.dt_vol_nd,
        alpha=ALPHA,
        cfl=CFL,
        rfac=b.damp_rfac,
        dampin=DAMPIN,
        damp_shared=0,
    )
    mg = dict(
        common,
        vol=b.vol_nd,
        fmgrid=FAC_MGRID,
        expon_mgrid=EXPON_MGRID,
        n_levels=N_LEVELS,
        rbuf=rbuf,
        **mg_scratch,
        tpool=util.omp_pool((ni - 1) * (nj - 1) * 12),
    )
    scree_mg = dict(mg, sf_irs=SF_IRS, store=b.bench_hist)
    for key in ("snapshot", "alpha"):
        scree_mg.pop(key)
    scree_plain = dict(common, store=b.bench_hist, **_plain_scratch(b))
    for key in ("snapshot", "alpha"):
        scree_plain.pop(key)
    private = dict(
        rk=dict(mg, sf_irs=SF_IRS, qc=b.residual_nd, wmg=b.dt_vol_nd, use_wmg=0),
        # rk_mg_noirs still takes sf_irs in its signature (it passes the
        # no-op smoother to the shared engine), so the argument is present
        # and inert rather than absent.
        rknoirs=dict(mg, sf_irs=SF_IRS, qc=b.residual_nd, wmg=b.dt_vol_nd, use_wmg=0),
        # The plain path takes a full-volume increment instead of the rolling
        # pair, and none of the coarse scratch.
        rkplain=dict(common, **_plain_scratch(b)),
        scree=scree_mg,
        screenoirs=dict(scree_mg),
        screeplain=scree_plain,
        formq=dict(store=b.bench_hist, residual=b.residual_nd),
        roll=dict(residual=b.residual_nd, store=b.bench_hist),
        collapse=dict(
            corr_all=mg["corr_all"], n_levels=N_LEVELS, ni=ni, nj=nj, nk=nk, np=5
        ),
        scatter=dict(
            src=_level1_corr(b, mg),
            base=b.store,
            cons=b.conserved_nd,
            scale=ALPHA * CFL,
            dt_vol=b.dt_vol_nd,
            q=b.residual_nd,
            hist=b.residual_nd,
            denton=0,
            rbuf=mg["rbuf"],
            rfac=b.damp_rfac,
            dampin=DAMPIN,
            damp_shared=0,
            tpool=mg["tpool"],
        ),
        # rk_plain's scatter alone: the full-volume increment it reads is the
        # residual here (the values do not change the work).
        c2n=dict(xc=b.residual_nd, xn_in=b.store, xn_out=b.conserved_nd),
    )
    return private


def _level1_corr(b, mg):
    """The finest coarse level's slot of corr_all, as the wrappers pass it.

    Seeded with a real collapsed correction (one untimed rk_mg_irs call), so
    the scatter arm adds a realistic increment.
    """
    ni, nj, nk = b.shape
    nc = ((ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2, 5)
    corr = mg["corr_all"]
    n = int(np.prod(nc))
    return corr[corr.size - n :].reshape(nc, order="F")


def _plain_scratch(b):
    """The plain path's increment volume and row, from one carve."""
    ni, nj, nk = b.shape
    tmp, drow = util.carve_view(b.scratch, (ni - 1, nj - 1, nk - 1, 5), (ni - 1,))
    return dict(tmp=tmp, drow=drow)


def callers_rk(b, active_arms=RK_ARMS):
    """One zero-argument callable per active arm, each writing into `cons`."""
    private = build_kwargs(b)
    # Seed corr_all with a real collapsed correction for the scatter arm, and
    # put cons back afterwards.
    ember.fortran.rk_mg_irs(**private["rk"])
    b.conserved_nd[...] = b.store
    out = {}
    for name in active_arms:
        fn = getattr(ember.fortran, ENTRY[name], None)
        if fn is None:
            continue
        out[name] = lambda fn=fn, kw=private[name]: fn(**kw)
    return out


def check_correctness(b, active_arms=RK_ARMS):
    """Gate the instrument: every arm must be idempotent and subnormal-free.

    Returns one entry per arm. `bitwise` False means repeated reps are timing
    different states and every number from this kernel is suspect, except
    for the DRIFTING arms, whose drift is by construction and timing-neutral.
    """
    results = {}
    for name, fn in callers_rk(b, active_arms).items():
        out = _written(b, name)
        fn()
        first = np.array(out, copy=True)
        fn()
        again = np.array(out, copy=True)
        tiny = np.abs(first[first != 0])
        results[name] = dict(
            bitwise=bool(np.array_equal(first, again)),
            drifting=name in DRIFTING,
            finite=bool(np.all(np.isfinite(again))),
            n_subnormal=int(np.count_nonzero(tiny < np.finfo(np.float32).tiny)),
        )
        b.conserved_nd[...] = b.store
        b.bench_hist[...] = b.residual_nd
    return results


def _written(b, name):
    """The array an arm writes, to check its reps against each other."""
    if name == "collapse":
        return build_kwargs(b)["rk"]["corr_all"]
    if name in ("formq", "roll"):
        return b.bench_hist
    return b.conserved_nd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncell", type=int, default=1_000_000)
    args = ap.parse_args()

    grid, b = build_case(args.ncell)
    swirl(b)
    grid.update_residual()
    seed_stage(b)
    arms = [a for a in RK_ARMS if getattr(ember.fortran, ENTRY[a], None)]
    print(f"grid {b.shape[0]} x {b.shape[1]} x {b.shape[2]}  ncell={args.ncell}")
    print(f"arms in this build: {arms}")
    print("\ninstrument gate (idempotence over a repeated call):")
    for name, r in check_correctness(b, arms).items():
        print(
            f"  {name:11s} idempotent={r['bitwise']}  drifting={r['drifting']}  "
            f"finite={r['finite']}  "
            f"subnormals={r['n_subnormal']}"
        )


if __name__ == "__main__":
    main()
