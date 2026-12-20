"""Shared case-builder and arm definitions for the `set_residual` A/B study.

Three arms, all production `set_residual` (src/ember/_fortran/residual.f90),
called with different rolling-plane j-extents to price the `njp` pad rule:

  prod     production's own njp
  padnjp   the pad applied unconditionally
  alias4k  the 4K-aliasing j-extent the pad rule exists to avoid

The competing implementations this module once raced (staged, split,
multall, nodal, tbaos, prodsoa, rinv) no longer compiled against production
and were removed; bench/README.md keeps their results and git their code.

This module holds only what every driver needs to build a comparable case and
call each arm: the grid/state setup, the scratch-carving kwargs builder, the
correctness gate, and an LLC-flush helper. It is deliberately NOT a timing
driver -- see bench/README.md's "what's in this directory" for why the old
round-robin-in-one-process timing loop that used to live here was dropped
(it's the harness bug documented in the "Two independent faults" section:
sweeping the arm set moved a ranking by double digits). Use
bench_prod_baseline.py (one arm per process, barriered, launch-replicated)
for real timing.
"""

import numpy as np

import ember.fortran as F
from ember import _buffers
from ember.cases import build_duct_grid

ARMS = ("prod", "padnjp", "alias4k", "irs_split", "irs_fused")

# IRS coefficient for the two residual+IRS arms: the Solver default sf_resid.
SF_IRS = 1.0

# Arm name -> entry point in the .so. Not variant KERNELS: production's kernel,
# called with a different j-extent on its rolling k-face plane buffer. njp is a
# runtime argument, so all three are the same machine code and the comparison
# isolates the buffer's address layout from codegen entirely. See build_kwargs.
ENTRY = {name: "set_residual" for name in ARMS}

# The two residual+IRS arms time what Grid.update_residual(sf) does to one
# block: set_residual, then the smoother. irs_split smooths in a separate
# pass (smooth_residual_tri_tiled, as on a cusped block); irs_fused solves
# the i-lines inside set_residual's walk and runs only the j+k pass after.
# Same build, same machine code: only a runtime flag picks the path.


# This box: 20 MB L3 per socket. 48 MB is comfortably past it even when a
# rank has the socket to itself, and the buffer is per-process so contended
# runs evict for each other too -- which is what a real timestep does.
FLUSH_MB = 48
_FLUSH = None


def flush_llc():
    """Evict the LLC between timed calls, UNTIMED.

    Without this, an arm's time depends on which OTHER arms are in the
    round-robin: they run between its reps and evict its working set. That is
    not a detail -- sweeping the arm set moved one arm vs `prod` at 1M
    contended from -15.5% (four arms) to -2.1% (two arms), a 13-point swing
    with the binary, size and rank count all fixed. Streaming a buffer past
    the LLC before every call makes every arm start from the same cold state,
    so the measurement depends on the kernel and not on its neighbours.

    Cold start is also the honest condition for the sizes we care about: a
    1M-cell block streams ~152 MB through set_residual, and production calls
    it with a whole timestep (IRS, viscous, bconds) in between.
    """
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = np.ones(FLUSH_MB * 1024 * 1024 // 4, dtype=np.float32)
    _FLUSH += 1.0


def build_case(ncell, periodic_k=None):
    """Build the duct grid and drive it to the state set_residual consumes.

    ``periodic_k`` is passed straight to :func:`ember.cases.build_duct_grid`
    (None, "full" or "hmesh"). It must be set HERE rather than by appending
    patches to the returned block: update_sources below splats
    ``block.ijk_wall_visc``, which is a cached_object whose docstring forbids
    modifying patches after first access.
    """
    grid = build_duct_grid(ncell, periodic_k=periodic_k)
    grid.update_cached_conserved()
    grid.apply_bconds()
    grid.update_sources(False)  # seeds the viscous F_body and mu_turb
    grid.update_timestep(rf=1.0, add_sources=True)  # + the polar source
    return grid, grid[0]


def build_kwargs(b):
    """Common kwargs plus each arm's private scratch, all carved zero-copy.

    Every buffer for a given call comes from ONE carve_view call, which
    guarantees the spans are disjoint -- Block.scratch's docstring forbids
    aliasing two arrays into the same kernel call.
    """
    ni, nj, nk = b.shape
    i_cusp_start, i_cusp_end = b.i_cusp
    njp = nj + 1 if (ni * nj) % 1024 == 0 else nj

    # Production's 5-wide rolling buffers, carved as grid.py carves them.
    nirs = F.residual_irs_len(ni)
    planes5, rows5, irs = _buffers.carve_view(
        b.scratch, (ni, njp, 5, 2), (ni, 5, 3), (nirs,)
    )
    assert planes5.flags["F_CONTIGUOUS"] and not planes5.flags["OWNDATA"]

    common = dict(
        cons=b.conserved_nd,
        p=b.P_nd,
        p_offset=b.P_offset_nd,
        r=b.r_nd,
        omega=b.Omega_nd,
        dai=b.dAi_nd,
        daj=b.dAj_nd,
        dak=b.dAk_nd,
        f_body=b.F_body_nd,
        **b.ijk_wall_conv,
        i_cusp_start=i_cusp_start,
        i_cusp_end=i_cusp_end,
        j_cusp_start=b.j_cusp[0],
        j_cusp_end=b.j_cusp[1],
        njp=njp,
        ni=ni,
        nj=nj,
        nk=nk,
        sf_i=0.0,
        irs=irs,
        tpool=_buffers.omp_pool(ni * njp * 10 + ni * 15 + nirs),
    )
    # The two njp arms, which ask whether production's conditional pad rule
    # (grid.py: pad by one j-row iff ni*nj is a multiple of 1024, so the ten
    # component streams of the k-accumulate cannot 4K-alias into the same
    # cache sets) still earns its place. `padnjp` applies the pad
    # unconditionally; `alias4k` forces the pathology the rule exists to
    # avoid, by choosing the smallest j-extent at or above nj that makes the
    # component stride ni*njp an exact multiple of 1024 floats. Their buffers
    # are allocated standalone rather than carved from the arena because
    # alias4k's is far larger than the arena holds -- the extra extent is
    # stride, never touched: the kernel only ever writes rows 1..nj-1.
    njp_pad = nj + 1
    njp_alias = next(x for x in range(nj, nj + 1024 * 4) if (ni * x) % 1024 == 0)
    planes_pad = np.zeros((ni, njp_pad, 5, 2), dtype=np.float32, order="F")
    rows_pad = np.zeros((ni, 5, 3), dtype=np.float32, order="F")
    planes_alias = np.zeros((ni, njp_alias, 5, 2), dtype=np.float32, order="F")
    rows_alias = np.zeros((ni, 5, 3), dtype=np.float32, order="F")

    private = dict(
        # kb is inert for production (its slab loop is a pure re-nesting of
        # `do k = 1, nk-1`).
        prod=dict(planes=planes5, rows=rows5, kb=nk - 1),
        padnjp=dict(planes=planes_pad, rows=rows_pad, kb=nk - 1, njp=njp_pad),
        alias4k=dict(planes=planes_alias, rows=rows_alias, kb=nk - 1, njp=njp_alias),
        irs_split=dict(planes=planes5, rows=rows5, kb=nk - 1),
        irs_fused=dict(planes=planes5, rows=rows5, kb=nk - 1, sf_i=SF_IRS),
    )
    return common, private


def callers(b, du, active_arms=ARMS):
    """One zero-argument callable per active arm, writing into `du`."""
    common, private = build_kwargs(b)
    entry = {name: getattr(F, sym, None) for name, sym in ENTRY.items()}
    out = {}
    for name in active_arms:
        fn = entry[name]
        if fn is None:
            continue
        kw = dict(common, **private[name], du=du)
        if name in ("irs_split", "irs_fused"):
            # The smoother's coefficient vectors from a standalone buffer: the
            # head of the arena is where set_residual's planes live.
            ni, nj, nk = b.shape
            skw = dict(
                du=du,
                sf=SF_IRS,
                work=np.zeros(2 * (ni + nj + nk - 3), dtype=np.float32),
                ni=ni,
                nj=nj,
                nk=nk,
            )
            smooth = (
                F.smooth_residual_tri_jk
                if name == "irs_fused"
                else F.smooth_residual_tri_tiled
            )
            out[name] = lambda fn=fn, kw=kw, sm=smooth, skw=skw: (fn(**kw), sm(**skw))
        else:
            out[name] = lambda fn=fn, kw=kw: fn(**kw)
    return out


def swirl(b):
    """Give the duct cross-stream momentum, so j/k mass fluxes are non-zero.

    build_duct_grid is axially straight and perturbs Vx only, so dAj(1) and
    dAk(1) vanish and the j- and k-face mass fluxes are EXACTLY zero. Timing is
    unaffected (the work happens either way, there are no data-dependent
    branches), but a correctness gate on that state cannot see an error in
    mflux_jface_row / mflux_kface_plane at all -- zero times anything is zero.

    So the gate runs on a state with rho*Vr and rho*r*Vt seeded to ~5% of
    rho*Vx. It need not be a converged or even physical flow field; it only has
    to make every term in every helper non-degenerate. Returns the original
    conserved block so the caller can restore it before timing.
    """
    cons = b.conserved_nd
    cons.flags.writeable = True
    saved = np.array(cons, copy=True)
    rng = np.random.default_rng(0)
    scale = 0.05 * float(np.abs(cons[..., 1]).max())
    for m in (2, 3):
        cons[..., m] += scale * rng.standard_normal(cons.shape[:3]).astype(cons.dtype)
    # Rule 6: any arm reading the nodal primitives rather than re-deriving
    # them from cons would otherwise solve a different state.
    b.update_cached_conserved()
    return saved


def check_correctness(b, du, ref, active_arms=ARMS):
    """Compare each arm against its reference on identical input.

    The reference is production for the set_residual arms and irs_split for
    irs_fused. dU is intent(inout) but every element is assigned before it is
    read, so no input restore is needed between arms -- `ref` only exists to
    prove that.
    """
    results = {}
    fns = callers(b, du, active_arms)
    if "irs_fused" in fns:
        fns.setdefault("irs_split", callers(b, du, ("irs_split",))["irs_split"])
    bases = {}
    for refarm in ("prod", "irs_split"):
        if refarm in fns:
            du[...] = ref
            fns[refarm]()
            bases[refarm] = np.array(du, copy=True)
    for name, fn in fns.items():
        if name in ("prod", "irs_split"):
            continue
        base = bases["irs_split" if name == "irs_fused" else "prod"]
        scale = float(np.abs(base).max())
        du[...] = ref
        fn()
        got = np.array(du, copy=True)
        diff = float(np.abs(got - base).max())
        bitwise = bool(np.array_equal(got, base))
        results[name] = dict(
            bitwise=bitwise,
            max_abs_diff=diff,
            rel=diff / scale if scale else 0.0,
        )
        print(
            f"  {name:10s} max_abs_diff = {diff:.6e} "
            f"({diff / scale if scale else 0.0:.3e} of scale)  bitwise={bitwise}"
        )
    return results


if __name__ == "__main__":
    # Fast Gate-2 correctness pre-flight, standalone: build the swirled
    # state, run every arm this build exposes against production, print the
    # deviations. This is deliberately the ONLY thing this module runs
    # standalone -- for timing, use bench_prod_baseline.py.
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncell", type=int, default=300_000)
    args = ap.parse_args()

    active = [a for a in ARMS if a == "prod" or getattr(F, ENTRY[a], None)]
    grid, b = build_case(args.ncell)
    du = b.residual_nd
    du.flags.writeable = True
    ref = np.array(du, copy=True)

    print(f"grid {b.ni} x {b.nj} x {b.nk}  ncell={args.ncell}  cusp={b.i_cusp[0] > 0}")
    print(f"arms in this build: {active}")
    print("\ncorrectness gate (swirled state, so j/k mass fluxes are non-zero):")
    saved = swirl(b)
    try:
        check_correctness(b, du, ref, active)
    finally:
        b.conserved_nd[...] = saved
        b.update_cached_conserved()
