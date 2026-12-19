#!/usr/bin/env -S uv run
"""Phase 0 probe for lagged dissipation in the multigrid restriction.

Takes a field at (or near) the fixed point of the multigrid-OFF RK march, runs
one step of that march by hand, and measures what Denton's block-sum coarse
correction WOULD push at that fixed point:

* ``R``: the residual the restriction sums now;
* ``R + M d / (cfl dt)``: the planned lagged form, ``d`` the realised
  non-march change of the step (smoothing filter plus every boundary and
  interface application) and ``M`` the normalised transpose of the
  cell-to-node scatter;
* ``R + x / (cfl dt)``: the same with ``x`` a least-squares cell field with
  ``P x = d`` (conjugate gradients on ``P^T P``), which is exact at a fixed
  point up to odd-even modes.

Each is turned into the collapsed coarse correction the RK kernels would inject
(stage coefficient 1) and compared with the fine increment ``cfl dt R``. At a
true fixed point the correct answer is zero; whatever the current form gives
is the persistent push the plan is meant to remove.

Analysis is float64 numpy; only the march itself runs through ember.

Examples
--------
Small duct, converged here first (quick look)::

    uv run tools/mg_lag_probe.py --ncell 30000 --nj 33 --nk 29 --n-converge 4000

A converged field written by ``tools/run_duct_mg.py --write-emb``::

    uv run tools/mg_lag_probe.py --emb duct_L0.emb --n-converge 0
"""

import argparse
import logging

import numpy as np

import ember.fortran
import ember.solver
from ember import _buffers
from ember.cases import build_duct_grid, er_for_duct_yplus
from ember.grid import Grid

logging.disable(logging.CRITICAL)


# ---------------------------------------------------------------------------
# Cell/node transfers, float64, on a single block
# ---------------------------------------------------------------------------


def node_weights(shape):
    """Scatter weight of each node: 1 over the number of cells sharing it."""
    w = [np.full(n, 0.5) for n in shape]
    for a in w:
        a[0] = a[-1] = 1.0
    return w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]


def _corners(n):
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                yield di, dj, dk


def c2n(x, shape):
    """P: cell -> node, partition of unity (as ember.fortran.cell_to_node)."""
    ni, nj, nk = shape
    out = np.zeros((ni, nj, nk) + x.shape[3:])
    for di, dj, dk in _corners(2):
        out[di : ni - 1 + di, dj : nj - 1 + dj, dk : nk - 1 + dk] += x
    w = node_weights(shape)
    return out * w.reshape(w.shape + (1,) * (x.ndim - 3))


def n2c_T(y):
    """P^T: node -> cell, each cell summing w_n y_n over its eight nodes."""
    ni, nj, nk = y.shape[:3]
    w = node_weights((ni, nj, nk))
    yw = y * w.reshape(w.shape + (1,) * (y.ndim - 3))
    out = np.zeros((ni - 1, nj - 1, nk - 1) + y.shape[3:])
    for di, dj, dk in _corners(2):
        out += yw[di : ni - 1 + di, dj : nj - 1 + dj, dk : nk - 1 + dk]
    return out


def n2c_M(y):
    """M: P^T normalised per cell, so that M P reproduces constants."""
    ni, nj, nk = y.shape[:3]
    norm = n2c_T(np.ones((ni, nj, nk)))
    return n2c_T(y) / norm.reshape(norm.shape + (1,) * (y.ndim - 3))


def lsq_cells(d, shape, n_iter):
    """x minimising |P x - d|, by CG on the normal equations, from x = 0."""
    b = n2c_T(d)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = np.sum(r * r, axis=(0, 1, 2))
    for _ in range(n_iter):
        Ap = n2c_T(c2n(p, shape))
        alpha = rr / np.maximum(np.sum(p * Ap, axis=(0, 1, 2)), 1e-300)
        x += alpha * p
        r -= alpha * Ap
        rr_new = np.sum(r * r, axis=(0, 1, 2))
        p = r + (rr_new / np.maximum(rr, 1e-300)) * p
        rr = rr_new
    return x


def cube_sum(x, b):
    """Sum a cell field over b**3 cubes (cell counts divisible by b)."""
    ci, cj, ck = (n // b for n in x.shape[:3])
    y = x[: ci * b, : cj * b, : ck * b]
    y = y.reshape((ci, b, cj, b, ck, b) + x.shape[3:])
    return y.sum(axis=(1, 3, 5))


def inject(x, b):
    """Every cell of a cube takes the cube's value."""
    for ax in range(3):
        x = np.repeat(x, b, axis=ax)
    return x


def coarse_correction(q, vol, dt, cfl, fmgrid, expon, n_levels):
    """Collapsed block-sum correction at stage coefficient 1 (cell-shaped).

    As mg_restrict_levels + mg_collapse_levels: level l sums q over its cubes,
    scales by cfl*fmgrid/b**2*expon**-(l-1) and the volume-weighted harmonic
    mean dt of the cube, and is injected back to every fine cell.
    """
    out = np.zeros_like(q)
    for lvl in range(1, n_levels + 1):
        b = 2**lvl
        dtb = cube_sum(vol, b) / cube_sum(vol / dt, b)
        coef = cfl * fmgrid / b**2 * expon ** (-(lvl - 1))
        c = coef * dtb[..., None] * cube_sum(q, b)
        sl = tuple(slice(0, n * b) for n in c.shape[:3])
        out[sl] += inject(c, b)
    return out


# ---------------------------------------------------------------------------
# One multigrid-off RK step by hand, with the snapshots the analysis needs
# ---------------------------------------------------------------------------


def _copy(grid, attr):
    return [np.array(getattr(b, attr), dtype=np.float64) for b in grid]


def step_top(grid, conf, i_step):
    """_run's work for one step up to the march, as ember.solver._run does it."""
    grid.update_cached_conserved()
    grid.update_bconds(cfl=conf.cfl)
    grid.apply_bconds()
    grid.update_sources(conf.inviscid, conf.wall_law)
    if i_step % conf.n_step_dt == 0:
        grid.update_timestep(
            rf=0.2,
            fac_visc=conf.fac_visc,
            add_sources=True,
            gain_filt=conf.gain_filt,
            cfl=conf.cfl,
            delta_filt=conf.delta_filt,
        )
    else:
        grid.add_polar_source()
    grid.update_residual(sf=conf.sf_resid)


def step_by_hand(grid, conf, i_step):
    """One multigrid-off RK step; returns the states the probe needs."""
    snap = {}
    step_top(grid, conf, i_step)
    snap["U0"] = _copy(grid, "conserved_nd")
    for block in grid:
        _buffers.par_copy(block.store, block.conserved_nd)
    for i_stage in range(conf.n_stage):
        alpha = 1.0 / (conf.n_stage - i_stage)
        last = i_stage == conf.n_stage - 1
        snap.setdefault("q", []).append(_copy(grid, "residual_nd"))
        if last:
            snap["q_last"] = snap["q"][-1]
            snap["dt_last"] = _copy(grid, "dt_vol_nd")
        ember.solver._advance_rk_stage_mg(
            grid,
            alpha,
            conf.cfl,
            0.0,
            0,
            sf_irs=conf.sf_resid,
            dampin=conf.dampin,
            damp_shared=conf.damp_shared,
        )
        if last:
            snap["Upost"] = _copy(grid, "conserved_nd")
        grid.update_cached_conserved()
        grid.apply_bconds()
        if not last:
            grid.update_residual(sf=conf.sf_resid)
    snap["Ubc"] = _copy(grid, "conserved_nd")
    grid.smooth(
        conf.sf4 * conf.cfl,
        conf.sf2 * conf.cfl,
        adaptive=conf.adaptive_smoothing,
        sf2_T=None if conf.sf2_T is None else conf.sf2_T * conf.cfl,
        sf2_max=conf.sf2_max,
    )
    snap["Usm"] = _copy(grid, "conserved_nd")
    # The next step's top: bconds and the residual the multigrid would restrict
    step_top(grid, conf, i_step + 1)
    snap["U1"] = _copy(grid, "conserved_nd")
    snap["R1"] = _copy(grid, "residual_nd")
    snap["dt1"] = _copy(grid, "dt_vol_nd")
    snap["vol"] = _copy(grid, "vol_nd")
    return snap


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

VARS = ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")


def _rms(x, mask=None):
    if mask is not None:
        x = x[mask]
    return np.sqrt(np.mean(x * x, axis=tuple(range(x.ndim - 1))))


def face_mask(shape, width=1):
    """Cells within `width` cells of any face of the block."""
    m = np.zeros(shape, dtype=bool)
    for ax in range(3):
        sl = [slice(None)] * 3
        sl[ax] = slice(0, width)
        m[tuple(sl)] = True
        sl[ax] = slice(shape[ax] - width, shape[ax])
        m[tuple(sl)] = True
    return m


def report(grid, conf, snap, levels, fmgrid, expon, n_cg):
    cfl = conf.cfl
    print(f"\ncfl={cfl}  fac_mgrid={fmgrid}  expon_mgrid={expon}")
    for ib, block in enumerate(grid):
        shape = block.shape
        U0, Upost, Ubc, Usm, U1 = (
            snap[k][ib] for k in ("U0", "Upost", "Ubc", "Usm", "U1")
        )
        R1, dt1, vol = snap["R1"][ib], snap["dt1"][ib], snap["vol"][ib]
        q_last, dt_last = snap["q_last"][ib], snap["dt_last"][ib]

        fine = cfl * dt1[..., None] * R1
        d = U1 - Upost
        d_parts = {
            "bconds after stage": Ubc - Upost,
            "smooth": Usm - Ubc,
            "bconds at next top": U1 - Usm,
        }
        total = U1 - U0
        march = Upost - U0

        print(f"\nblock {ib} {block.label!r} {shape}")
        print("  rms over nodes, per conserved variable:")
        print("    " + " ".join(f"{v:>10s}" for v in VARS) + "   (what)")
        rows = [
            ("march increment", march),
            ("non-march change d", d),
            *d_parts.items(),
            ("total step change", total),
        ]
        for name, x in rows:
            print("    " + " ".join(f"{v:10.3e}" for v in _rms(x)) + f"   {name}")
        # Fixed-point check: the march's own nodal identity, P(cfl dt q) = march
        pq = c2n(cfl * dt_last[..., None] * q_last, shape)
        rel = _rms(pq - march) / np.maximum(_rms(march), 1e-300)
        print(
            "  scatter identity |P(cfl dt q) - march| / |march| (limiter, "
            "frozen P): " + " ".join(f"{v:.1e}" for v in rel)
        )
        ratio = _rms(total) / np.maximum(_rms(march), 1e-300)
        print(
            "  |total| / |march| (0 at a fixed point): "
            + " ".join(f"{v:.2e}" for v in ratio)
        )

        n_lmax = block.n_levels_max
        rd_M = n2c_M(d) / (cfl * dt1[..., None])
        variants = [("R (current)", R1), ("R + M d", R1 + rd_M)]
        for n_it in n_cg:
            x = lsq_cells(d, shape, n_it)
            variants.append((f"R + x_lsq[{n_it}]", R1 + x / (cfl * dt1[..., None])))

        fm = face_mask(R1.shape[:3])
        fine_rms = _rms(fine)
        fine_rms_in = _rms(fine, ~fm)
        fine_rms_face = _rms(fine, fm)
        for L in levels:
            if L > n_lmax:
                print(f"  n_levels={L}: block allows only {n_lmax}, skipped")
                continue
            print(
                f"  n_levels={L}: coarse correction / fine increment, "
                "rms (all | interior | face cells), max|c|/max|fine|"
            )
            for name, q in variants:
                c = coarse_correction(q, vol, dt1, cfl, fmgrid, expon, L)
                r_all = _rms(c) / fine_rms
                r_in = _rms(c, ~fm) / fine_rms_in
                r_face = _rms(c, fm) / fine_rms_face
                r_max = np.abs(c).max(axis=(0, 1, 2)) / np.abs(fine).max(
                    axis=(0, 1, 2)
                )
                print(f"    {name:18s}")
                for lab, r in (
                    ("all", r_all),
                    ("interior", r_in),
                    ("face", r_face),
                    ("max", r_max),
                ):
                    print(
                        f"      {lab:9s}" + " ".join(f"{v:10.3e}" for v in r)
                    )


def report_stages(grid, conf, snap, levels, fmgrid, expon, n_cg):
    """Leftover coarse push in each RK stage at the fixed point.

    Stage k restricts the residual of the stage-(k-1) state. With one lagged
    term frozen through the step, only the final stage's input is consistent
    with d (the step's non-march change balances the FINAL stage increment).
    """
    cfl = conf.cfl
    print("\nper-stage leftover, coarse correction rms / fine increment rms")
    for ib, block in enumerate(grid):
        shape = block.shape
        d = snap["U1"][ib] - snap["Upost"][ib]
        dt, vol = snap["dt_last"][ib], snap["vol"][ib]
        fine = cfl * dt[..., None] * snap["q_last"][ib]
        rd = {"M d": n2c_M(d) / (cfl * dt[..., None])}
        for n_it in n_cg:
            rd[f"x_lsq[{n_it}]"] = lsq_cells(d, shape, n_it) / (cfl * dt[..., None])
        for L in levels:
            if L > block.n_levels_max:
                continue
            print(f"  block {ib}, n_levels={L}")
            for k in range(conf.n_stage):
                q = snap["q"][k][ib]
                rows = [("R (current)", q)] + [(f"R + {n}", q + r) for n, r in rd.items()]
                for name, qq in rows:
                    c = coarse_correction(qq, vol, dt, cfl, fmgrid, expon, L)
                    r = _rms(c) / _rms(fine)
                    print(
                        f"    stage {k + 1} {name:18s}"
                        + " ".join(f"{v:10.3e}" for v in r)
                    )


def check_transfer(shape):
    """The numpy P agrees with ember.fortran.cell_to_node."""
    rng = np.random.default_rng(0)
    xc = rng.standard_normal((shape[0] - 1, shape[1] - 1, shape[2] - 1, 2))
    xn = np.zeros(shape + (2,), dtype=np.float32, order="F")
    ember.fortran.cell_to_node(np.asfortranarray(xc, dtype=np.float32), xn)
    err = np.abs(c2n(xc, shape) - xn).max()
    assert err < 1e-5, err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emb", help="Start from this field instead of building a duct")
    p.add_argument("--ncell", type=int, default=30_000)
    p.add_argument("--nj", type=int, default=33)
    p.add_argument("--nk", type=int, default=29)
    p.add_argument("--yplus", type=float, default=30.0)
    p.add_argument("--n-converge", type=int, default=4000)
    p.add_argument("--cfl", type=float, default=4.0)
    p.add_argument("--sf-resid", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--fac-mgrid", type=float, default=0.4)
    p.add_argument("--expon-mgrid", type=float, default=2.0)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--n-cg", type=int, nargs="*", default=[20, 200])
    p.add_argument("--inviscid", action="store_true")
    p.add_argument("--save-emb", help="Write the converged field here")
    args = p.parse_args()

    if args.emb:
        grid = Grid.read_emb(args.emb)
    else:
        settings = dict(ncell=args.ncell, nj=args.nj, nk=args.nk)
        ER = er_for_duct_yplus(args.yplus, **settings)
        grid = build_duct_grid(cluster=True, ER=ER, **settings)
    check_transfer(grid[0].shape)

    conf = ember.solver.Solver(
        n_step=max(args.n_converge, 1),
        n_step_log=100,
        n_step_avg=1,
        cfl=args.cfl,
        n_stage=4,
        n_levels=0,
        fac_mgrid=0.0,
        sf_resid=args.sf_resid,
        inviscid=args.inviscid,
        rf_inlet=args.sigma,
        rf_outlet=args.sigma,
    )
    if args.n_converge > 0:
        hist = conf.run(grid)
        assert not hist.diverged
        res = hist.residual[:, 4]
        print(
            f"converged {args.n_converge} steps without multigrid: energy "
            f"residual {res.max():.3e} -> {res[-1]:.3e}"
        )
        if args.save_emb:
            grid.write_emb(args.save_emb, compress=True)
    else:
        # Patch relaxation factors normally pushed by Solver.run
        ember.solver._apply_bcond_relaxation(grid, conf)
        grid.update_timestep(rf=1.0, fac_visc=conf.fac_visc)

    snap = step_by_hand(grid, conf, conf.n_step)
    report(
        grid, conf, snap, args.levels, args.fac_mgrid, args.expon_mgrid, args.n_cg
    )
    report_stages(
        grid, conf, snap, args.levels, args.fac_mgrid, args.expon_mgrid, args.n_cg
    )


if __name__ == "__main__":
    main()
