# Further speed-up ideas

Candidates left open by the OpenMP work on `omp-experiment` (PR #38), roughly
in order of expected payoff per unit effort. Each says what we know, what to
measure first, and how to tell if it worked. All timings below are serial,
one thread, gfortran 14 on the Haswell workstation, randomised layout (Rule
14), median of 10-12 launches; sizes below 250k cells are out of scope.

## 1. Measure threaded scaling at all

**Known.** Nothing above one thread has been timed. The kernels are bitwise
thread-invariant on x86 and `tests/test_omp_threads.py` proves the threaded
paths run, but there is no speed-up curve, no NUMA check and no comparison
with the existing MPI-style many-ranks regime.

**Measure.** Per kernel and whole step, 1/2/4/8/16 threads at 1M, 2M and 8M
cells, with `OMP_PROC_BIND=close OMP_PLACES=cores`, one socket then two.
Time the wheel's build configuration (the default `make compile`: OpenMP on,
`-march=haswell`), not a `-march=native` build. Then the hybrid question
production actually faces: on one socket, is
8 ranks x 1 thread, 4 x 2, 2 x 4 or 1 x 8 fastest per cell? This needs a
driver variant that sets `OMP_NUM_THREADS` per rank and pins each rank to a
contiguous core set.

**Watch for.** First-touch: `omp_pool` columns are first touched by their
own thread, but the block arrays are allocated and filled by numpy on the
main thread, so on two sockets every page of the state lives on socket 0.
If two-socket scaling stalls, a threaded first-touch fill at allocation
(`util.par_fill` on the arena) is the obvious fix.

## 2. Whole-step profile of the new build

**Known.** The last whole-step breakdown (bench/README.md, cross-cutting)
predates the fused viscous pair and the OpenMP changes. `update_residual`
was 49% of a step because it runs four times per RK step.

**Measure.** `kernprof` on a 1M duct, serial and contended, to re-rank the
phases. Everything below is prioritised on the old breakdown; re-rank after
this.

## 3. One parallel region per stage instead of one per kernel

**Known.** Each threaded kernel opens and closes its own region: a stage
forks and joins a dozen times, plus implicit barriers between worksharing
loops. At one thread this is free (it was never visible in perf). With
threads it costs a fork/join (~1-5 us each) plus load imbalance at every
barrier, which matters most on small blocks and coarse multigrid levels.

**Do (after 1 shows it matters).** Hoist the region to the RK-stage driver
and make the kernels orphaned worksharing loops (as `irs_jk_strips` already
is), or at least merge adjacent kernels that share a decomposition (the
rolling walks all split by k-chunk). Also try `nowait` where consecutive
loops touch disjoint data.

## 4. Small-grid cost of the per-plane helpers

**Known.** The multigrid helpers are called once per (component, plane). On
tiny coarse levels that is many calls on few cells: RK at 86k is +1.9-3.0%
against dev in both new builds, gone by 287k.

**Do.** Pass each helper a k range (one call per thread, as `tau_q_rows`
does) instead of one plane. Only worth it if small blocks matter in
production -- multi-block grids do have small blocks even when the total is
large, so check the block-size distribution of real cases first.

## 5. The remaining one-thread overlap tests

**Known.** The link-stage report still shows OpenMP-only runtime overlap
tests in streaming loops: `set_P_h_T_perfect`, `omp_fill`, `omp_copy`
(once per 4096-element block), `set_primitive_kinematic`,
`set_timestep_sources`, `set_polar_source` (once per row). Estimated well
under 1% each, never measured.

**Do.** Time them in the whole-step profile (2). If any shows, give it the
same noinline-helper shape; each is a few lines.

## 6. IRS in the serial-shaped build

**Known.** Moving the j/k strip body out of line made the OpenMP build fast
but the serial-flag build lost ground: -3.9% against dev at 1.9M before,
-2.0% after; +1.0% at 287k. The out-of-line strip no longer sees that `nw`
is at most `IRS_W` (32), so the line kernels lose the bound.

**Do.** In `irs_jk_strip`, branch once on `nw == IRS_W` and call the line
kernels with the literal `IRS_W` on that path, so the full-width strips get
a compile-time trip count. Worth up to ~2% of IRS; check the OpenMP build
picks it up too.

## 7. Thread invariance on arm64

**Known.** On macOS arm64 (Homebrew gcc 16) the threaded march differs from
serial at round-off (max abs 6e-6 after three steps). The test now accepts
float32 round-off off x86_64, but the cause is unknown: some kernel's chunk
boundary moves work between a vector body and its remainder under NEON's
4-wide vectors. The macOS arm64 wheel is a shipped production build, so its
users get results that depend on thread count.

**Do.** Bisect by kernel on an arm64 machine: run one stage, compare each
intermediate (`residual_nd`, smoothed dU, `F_body`, cons after each helper)
at 1 vs 2 threads. Likely fix: round chunk boundaries to a multiple of the
vector width times unroll on every target, not just the x86 one. Not a speed
item, but the same mechanism decides whether the Windows wheel (MinGW
gfortran 15.2, never checked for this) stays bitwise.

## 8. Code-layout sensitivity

**Known.** Whole-build code layout moves single kernels by ~2%: the viscous
pair at 975k is +2.3% in a build whose viscous code is unchanged from dev.
Environment padding (Rule 14) randomises data layout, not code layout, so
this bias is still in every cross-build A/B.

**Try.** `-falign-functions=64 -falign-loops=32` (or 64) to make hot loop
heads layout-independent, and measure whether the cross-build spread
shrinks. If it does, it is both a small speed-up and a better instrument.
Also consider randomising code layout per build in the harness (e.g. a
dummy padding function of random size linked first) to put a number on it.

## 9. Python-side overhead per call

**Known.** Each kernel call goes through an f2py wrapper that checks and
wraps every array argument; `set_visc_force` takes ~40 arguments. At 1M
cells this is noise, but per-block costs add up on many-block grids, and
`update_residual` runs four times per step.

**Measure.** Time an empty-work call (tiny block) per kernel to get the
fixed cost, times calls per step on a realistic multi-block grid. If it is
material, batch blocks per Fortran call or cache prepared argument tuples.

## Not worth retrying

- Vectorizing `accum_corners` under gfortran: it already is. The
  link-stage report (default wheel flags, gfortran 14, 2026-12-05) shows
  all seven face-flow row loops vectorized with 32-byte AVX2 vectors, no
  alias versioning, and no gather instructions anywhere in the residual
  code: the corner reads are unit-stride in i, so none are needed.
- Splitting the face-flow loops into three passes (mdot; rows 2-3; rows
  4-5) to relieve register pressure: +18.1% serial, +11.3% at 8 ranks, 1M
  cells, slower in every launch (2026-12-05). Stack references per 8 faces
  fell 54 -> 36, but instructions rose 217 -> 261 (corner reloads, 4
  reciprocals redone per pass), and it is not bitwise: `-Ofast` stops
  sharing `0.25*cons` between `mf` and `pm` once they are in separate loops.
- Non-temporal stores for `dU` in `residual_tile`'s accumulation loop
  (a C kernel with `_mm256_stream_ps`, since gfortran cannot emit them):
  +2.9% serial, +0.1% +/- 0.2% at 8 ranks (one full socket), 1M cells
  (2026-12-05). Saving the read-for-ownership on `dU` buys nothing: that
  loop is about a fifth of `set_residual`, the face-flow loops dominate, and
  the socket is not bandwidth-saturated at 8 ranks. Serially it loses to the
  per-row call into C and the scalar head and tail needed to align the
  streaming stores.
- PGO (`EMBER_PGO=use`): +169% on this code, see bench/README.md.
- Removing `-fno-split-loops`: costs nothing, and it is what keeps the x86
  results thread-invariant.
- Any kernel change judged on one launch or at 200-400k cells: the L2 hump
  still swings +-20% per launch even with randomised layout.
