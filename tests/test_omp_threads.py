"""The OpenMP build gives the serial result to round-off at any thread count.

Every threaded kernel is written so that splitting its work changes only the
order in which independent pieces are done -- tiles re-prime their rolling
planes, the limiter's per-plane sums are added in k order, fills split on
aligned blocks -- so a march must come out the same at one thread and at
several. The rest of the suite runs at one thread, so this is
where the threaded paths (pool columns, k-chunk tiling, uneven last chunks)
are exercised at all.

The thread count is set in-process (omp_pool.pool_set_nthreads), so this
needs no particular OMP_NUM_THREADS and no more cores than CI has: the
question is what is computed, not how fast. Odd counts give uneven splits.

The same to round-off, not bitwise: a chunk boundary can move work between a
vectorised loop's body and its remainder, which round differently under
-Ofast, depending on the compiler and CPU. gfortran 14 on a Haswell Xeon is
bitwise, gfortran 13 on the same machine is not, nor is macOS arm64. After
three steps the drift reaches 1e-3 of a component's scale (the body force; 3e-4
for the momenta, 4e-6 for density and energy).

The grid is sized to clear every kernel's serial threshold: the level-1
multigrid loops stay serial below 32768 coarse cells, i.e. 262144 fine ones,
so the duct has 80 x 64 x 56 = 286720 cells. In a serial build
(EMBER_OPENMP=0) every count runs the same serial code and the test passes
trivially.
"""

import numpy as np
import pytest

import ember.solver
from ember import _buffers, fortran
from ember.cases import build_duct_grid

NCELL = 270_000
N_STEP = 3
THREADS = (2, 3, 5)


def _nthreads():
    return int(fortran.omp_pool.pool_nthreads())


def _march(nt, n_stage):
    """March a fresh duct at nt threads and return its final state."""
    fortran.omp_pool.pool_set_nthreads(nt)
    grid = build_duct_grid(NCELL)
    hist = ember.solver.Solver(
        n_step=N_STEP,
        n_step_log=N_STEP,
        n_stage=n_stage,
        n_step_dt=1,
    ).run(grid)
    assert not hist.diverged
    block = grid[0]
    return {
        "cons": np.array(block.conserved_nd),
        "F_body": np.array(block.F_body_nd),
    }


def _assert_same(actual, expected, msg):
    """Equal to a tolerance scaled per component.

    The components differ by orders of magnitude and some cross zero, so the
    absolute floor is scaled to each component's own RMS rather than shared.
    """
    exp = expected.astype(np.float64)
    rms = np.sqrt(np.mean(exp**2, axis=(0, 1, 2)))
    err = np.abs(actual.astype(np.float64) - exp)
    # 1e-2 of the local scale: round-off drift reaches 1e-3 of it, while a real
    # split bug (a chunk that does not re-prime its rolling plane) is ~100x the
    # scale on most of the field.
    bad = err > 1e-2 * (rms + np.abs(exp))
    assert not bad.any(), f"{msg}: {bad.sum()} elements past tolerance"


@pytest.mark.parametrize("n_stage", [0, 4], ids=["scree", "rk"])
def test_march_matches_across_thread_counts(n_stage):
    nt0 = _nthreads()
    try:
        ref = _march(1, n_stage)
        for nt in THREADS:
            out = _march(nt, n_stage)
            for key, val in ref.items():
                _assert_same(out[key], val, f"{key} differs at {nt} threads")
    finally:
        fortran.omp_pool.pool_set_nthreads(nt0)


def test_wall_distance_is_the_same_at_any_thread_count():
    """Each node is measured on its own, so there is no rounding to differ."""
    grid = build_duct_grid(NCELL)
    nt0 = _nthreads()
    try:
        found = []
        for nt in (1, *THREADS):
            fortran.omp_pool.pool_set_nthreads(nt)
            grid.calculate_wdist()
            found.append(np.array(grid[0].wdist))
    finally:
        fortran.omp_pool.pool_set_nthreads(nt0)
    assert found[0].max() > 0.0
    for wdist in found[1:]:
        np.testing.assert_array_equal(wdist, found[0])


def test_set_nthreads_takes_effect():
    nt0 = _nthreads()
    try:
        fortran.omp_pool.pool_set_nthreads(3)
        # A serial build has no threads to set; it always reports one.
        assert _nthreads() in (1, 3)
    finally:
        fortran.omp_pool.pool_set_nthreads(nt0)


@pytest.mark.parametrize("nkc", [1, 7, 8, 40])
@pytest.mark.parametrize("njc", [1, 5, 56, 200])
@pytest.mark.parametrize("nt", [1, 2, 3, 8, 16])
def test_tiles_cover_the_block_and_feed_every_thread(njc, nkc, nt):
    """pool_tiles splits a walk without gaps, and does not starve threads.

    A block thin in k has too few planes for a chunk a thread, so it must be
    split over j instead.
    """
    cap, kmin = 48, 4
    width = np.array(cap, dtype=np.int32)  # narrowed in place
    npanel, nch = fortran.omp_pool.pool_tiles(njc, nkc, nt, kmin, 1, width)
    jbw = int(width)
    assert 1 <= jbw <= cap
    # The last panel ends the block, and is not empty
    assert (npanel - 1) * jbw < njc <= npanel * jbw
    assert nch == 1 or nkc // nch >= kmin
    if nt == 1:
        assert nch == 1
    # Rows enough for a panel of at least 4 a thread
    elif njc >= 8 * nt:
        assert npanel * nch >= nt


def _recombine(rng, axis):
    face, ref = (1, 40, 23), [1, 1, 1]
    ref[axis] = face[axis]
    out = [np.empty((*face, 5), "f4", order="F") for _ in range(2)]
    name = "nonreflecting_recombine_bcast_" + "ijk"[axis]
    shapes = ((*face, 5), face, face, (*face, 5), (*ref, 5), *((*ref, 5, 5),) * 2)
    getattr(fortran, name)(*map(rng, shapes), rng((*ref, 5)), *out)
    return out


def _advance(rng, inside, nh):
    ns, npitch = 23, 41
    n = ns * npitch
    out = np.empty((n, 5), "f4", order="F")
    scratch = [np.empty(s, "f4", order="F") for s in ((ns, 18), (ns, npitch, 2))]
    face = [rng((n, 5)), rng((n, 5)), *(rng((n,)) for _ in range(5))]
    enters = (rng((ns,)) > 1.0).astype("f4")
    line = [rng((ns, 5)), rng((ns, npitch)), rng((nh, npitch, npitch)), enters]
    line += [rng(s) for s in ((ns, 5, 5), (ns, 4, 4), (ns,), (ns, 10))]
    fortran.nonreflecting_advance(*face, *line, inside, 0, 0.1, 1, ns, *scratch, out)
    return [out]


def _accumulate(rng):
    out = rng((20, 19, 18, 5))
    fortran.accumulate_avg(rng(out.shape), out, 3)
    return [out]


def _mean_abs(rng):
    return [fortran.residual_mean_abs(rng((20, 19, 18, 5)))]


def _smooth_const(rng, nk):
    x = rng((20, 19, nk, 5))
    xs = np.empty((20, 19, min(6, nk)), "f4", order="F")
    tpool = _buffers.omp_pool(20 * 19 * nk)
    fortran.smooth3d_const(x=x, sf4=0.1, sf2=0.05, xs=xs, tpool=tpool)
    return [x]


@pytest.mark.parametrize(
    "kernel, args",
    [
        (_recombine, (1,)),
        (_recombine, (2,)),
        *((_advance, (inside, nh)) for inside in (1, -1) for nh in (1, 23)),
        (_accumulate, ()),
        (_mean_abs, ()),
        # Uneven chunks, and as thin as the stencils allow
        (_smooth_const, (23,)),
        (_smooth_const, (5,)),
    ],
    # Not by address, which differs between the processes that share the tests out
    ids=lambda arg: arg.__name__ if callable(arg) else str(arg),
)
def test_kernel_matches_across_thread_counts(kernel, args):
    """Those a march of the duct does not reach, on arrays that threads split."""

    def run(nt):
        fortran.omp_pool.pool_set_nthreads(nt)
        random = np.random.default_rng(0)
        # Away from zero, as some are divided by

        def rng(shape):
            return np.asfortranarray(random.uniform(0.5, 1.5, shape), "f4")

        return kernel(rng, *args)

    nt0 = _nthreads()
    try:
        ref = run(1)
        for nt in THREADS:
            for got, want in zip(run(nt), ref, strict=True):
                assert np.isfinite(want).all()
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    finally:
        fortran.omp_pool.pool_set_nthreads(nt0)
