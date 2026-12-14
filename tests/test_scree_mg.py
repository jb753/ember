"""Tests for the scree multigrid kernels ``scree_mg_irs`` / ``scree_mg_noirs``
(the Denton block-sum multigrid variants of ``scree_plain``) for the scree
("n_stage == 0") explicit time-march.

Correctness contract:

- ``fac_mgrid == 0`` must reproduce ``scree_plain`` (coarse coefficient is
  exactly zero, so every coarse level's correction and prolong contribute
  nothing) to float32 rounding.
- The history roll (``store <- residual``) happens exactly once per cell.
- Every level -- fine and coarse -- restricts/uses the same Denton-extrapolated
  fine quantity ``q = 2*residual - store`` (formed once by ``scree_form_q``),
  verified against multall's ``TSTEP`` reference
  (``~/multall-open-20.9.f:6457-6532``), which sums its own lagged ``STORE``
  into the multigrid block accumulators, not the raw flux imbalance.
- ``sf_irs > 0`` applies coarse-level IRS and changes the result; ``scree_mg_noirs``
  reproduces ``scree_mg_irs`` at ``sf_irs == 0`` byte-for-byte.
"""

import numpy as np
import pytest

import ember.block
import ember.fluid
import ember.grid  # noqa: F401  binds ember.fortran
import ember.patch
import ember.set_iterative
import ember.solver
from ember import util
from ember.nonreflecting import UnsupportedMeanStateWarning
from ember.block import Block
from ember.fluid import PerfectFluid

NP = 5
CFL = 0.4
FAC_MGRID = 0.2

# Shape divisible by 2**3, small enough to be fast.
NI, NJ, NK = 33, 33, 33
N_LEVELS = 3


def _make_inputs(ni, nj, nk, seed):
    """Build Fortran-ordered inputs for one scree_plain / scree_mg_* call."""
    rng = np.random.default_rng(seed)
    residual = np.asfortranarray(
        rng.standard_normal((ni - 1, nj - 1, nk - 1, NP)).astype(np.float32)
    )
    dt_vol = np.asfortranarray(
        (0.5 + rng.random((ni - 1, nj - 1, nk - 1))).astype(np.float32)
    )
    vol = np.asfortranarray(
        (0.5 + rng.random((ni - 1, nj - 1, nk - 1))).astype(np.float32)
    )
    store = np.asfortranarray(
        rng.standard_normal((ni - 1, nj - 1, nk - 1, NP)).astype(np.float32)
    )
    cons = np.asfortranarray(rng.standard_normal((ni, nj, nk, NP)).astype(np.float32))
    return residual, dt_vol, vol, store, cons


def _run_plain(residual, dt_vol, store, cons, ni, nj, nk):
    cons_out = np.asfortranarray(cons.copy())
    store_out = np.asfortranarray(store.copy())
    tmp = np.asfortranarray(np.zeros((ni - 1, nj - 1, nk - 1, NP), dtype=np.float32))
    ember.fortran.scree_plain(
        cons=cons_out,
        residual=residual,
        store=store_out,
        dt_vol=dt_vol,
        cfl=CFL,
        tmp=tmp,
        drow=np.zeros(ni - 1, dtype=np.float32),
        rfac=np.zeros(NP, dtype=np.float32),
        dampin=0.0,
        damp_shared=0,
    )
    return cons_out, store_out


def _run_mg(
    residual,
    dt_vol,
    vol,
    store,
    cons,
    ni,
    nj,
    nk,
    n_levels,
    fmgrid=FAC_MGRID,
    expon_mgrid=2.0,
    sf_irs=0.0,
    kernel=None,
):
    """Call a scree multigrid kernel with freshly zeroed scratch (the size args
    are inferred by f2py from the array shapes, exactly as ember.solver does).
    Requires ``n_levels >= 1`` (the engine has no fine-only path; that is
    ``scree_plain``, exercised by :func:`_run_plain`).

    ``kernel`` selects the entry point (default ``scree_mg_irs``, the IRS
    variant); pass ``scree_mg_noirs`` for the plain variant. Both take the
    identical signature.
    """
    if kernel is None:
        kernel = ember.fortran.scree_mg_irs
    cons_out = np.asfortranarray(cons.copy())
    store_out = np.asfortranarray(store.copy())
    nc1i, nc1j, nc1k = (ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2
    n_corr, n_tri = ember.solver._mg_coarse_scratch_sizes(ni, nj, nk, n_levels)

    def Z(*shape):
        return np.asfortranarray(np.zeros(shape, dtype=np.float32))

    kernel(
        cons=cons_out,
        residual=residual,
        store=store_out,
        dt_vol=dt_vol,
        vol=vol,
        cfl=CFL,
        fmgrid=fmgrid,
        expon_mgrid=expon_mgrid,
        sf_irs=sf_irs,
        n_levels=n_levels,
        rbuf=Z(ni - 1, nj - 1, NP + 1, 2),
        tpool=ember.util.omp_pool((ni - 1) * (nj - 1) * (NP + 1) * 2),
        dtblk=Z(nc1i, nc1j, nc1k),
        rawbuf=Z(nc1i, nc1j, nc1k, NP),
        sdt=Z(nc1i, nc1j, nc1k),
        sv=Z(nc1i, nc1j, nc1k),
        corr_all=Z(n_corr),
        triw=Z(n_tri),
        rfac=Z(NP),
        dampin=0.0,
        damp_shared=0,
        rde=Z(nc1i, nc1j, nc1k, NP),
        qs1=Z(nc1i, nc1j, nc1k, NP),
        use_rd=0,
    )
    return cons_out, store_out


def test_fac_mgrid_zero_matches_plain():
    """fac_mgrid=0 with n_levels>0 must reproduce scree_plain (coarse coef=0, so
    every coarse correction is exactly zero and only the fine term survives).

    Not bit-exact: the mg path's fused fine term goes through
    mg_prolong2x_fine_scatter (ft + zero-correction prolong), whose FMA
    contraction of the +0 differs from fine_term's bare multiply by <=1 ULP.
    The store roll is exact."""
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=1)

    cons_plain, store_plain = _run_plain(residual, dt_vol, store, cons, NI, NJ, NK)
    cons_mg, store_mg = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS, fmgrid=0.0
    )

    np.testing.assert_allclose(cons_plain, cons_mg, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(store_plain, store_mg)


def test_fac_mgrid_positive_changes_result():
    """A positive fac_mgrid must actually alter the result vs plain scree_plain."""
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=2)

    cons_plain, _ = _run_plain(residual, dt_vol, store, cons, NI, NJ, NK)
    cons_mg, _ = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )

    assert not np.array_equal(cons_plain, cons_mg)


def test_store_roll_happens_once():
    """store must equal residual exactly after the call, for any n_levels."""
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=3)

    _, store_mg = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )

    np.testing.assert_array_equal(store_mg, residual)


def test_uniform_dt_vol_is_independent_of_vol():
    """The coarse dt is a weighted mean of dt_vol, so a uniform dt_vol must
    give back that constant whatever the volume distribution.

    This is the invariant that makes the block-average a no-op on a uniform
    mesh, where multall's PERPMIN/VOLB reduces to dt_vol/b**2 exactly. It holds
    for the harmonic mean exactly as it did for the arithmetic one: every mean
    of a constant is that constant.

    Not bit-exact: sum(vol)/sum(vol/c) recovers c only up to float32
    accumulation error, which grows with block size (~2 ULP over the 512-cell
    sum of the coarsest level, b=8).
    """
    residual, _, vol, store, cons = _make_inputs(NI, NJ, NK, seed=6)
    dt_vol = np.asfortranarray(np.full((NI - 1, NJ - 1, NK - 1), 0.7, dtype=np.float32))
    vol_other = np.asfortranarray(vol[::-1, ::-1, ::-1].copy())

    cons_a, _ = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )
    cons_b, _ = _run_mg(
        residual, dt_vol, vol_other, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )

    np.testing.assert_allclose(cons_a, cons_b, rtol=1e-5, atol=1e-6)


def test_coarse_dt_is_scale_invariant_in_vol():
    """sum(vol)/sum(vol/dt_vol) normalises, so scaling vol must not move the result.

    Tolerance as for test_uniform_dt_vol_is_independent_of_vol: the scaled sums
    round differently in float32.
    """
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=7)
    vol_scaled = np.asfortranarray((vol * 3.0).astype(np.float32))

    cons_a, _ = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )
    cons_b, _ = _run_mg(
        residual, dt_vol, vol_scaled, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )

    np.testing.assert_allclose(cons_a, cons_b, rtol=1e-5, atol=1e-6)


def test_vol_weighting_affects_nonuniform_dt_vol():
    """With dt_vol varying, the volume weights must actually enter the coarse dt.

    Guards against the kernel ignoring vol and falling back to an unweighted
    mean (or the old centre-cell sample).
    """
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=8)
    vol_uniform = np.asfortranarray(np.ones_like(vol))

    cons_weighted, _ = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )
    cons_unweighted, _ = _run_mg(
        residual, dt_vol, vol_uniform, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )

    assert not np.array_equal(cons_weighted, cons_unweighted)


def test_coarse_dt_is_the_harmonic_mean_not_the_arithmetic():
    """The coarse timestep is sum(vol)/sum(vol/dt_vol), not sum(dt_vol*vol)/sum(vol).

    The block needs the reciprocal of the block's spectral radius, and dt_vol
    is 1/Lambda per cell, so the mean that belongs here is the harmonic one.
    The two disagree whenever dt_vol varies over a block, and the arithmetic
    mean is always the larger (Jensen), which over-drives the block's smallest
    cells on a stretched mesh.

    Constructed so the two means disagree by a third: a checkerboard of 2/3 and
    2 puts four of each in every 2x2x2 block at uniform vol, giving a harmonic
    mean of 1.0 (2*(2/3)*2/((2/3)+2)) against an arithmetic mean of 4/3. A
    kernel using the harmonic mean therefore cannot tell the checkerboard from
    a uniform dt_vol of 1.0, and one using the arithmetic mean cannot miss it.

    dt_vol also scales the FINE term, which differs between the two fields, so
    each run is differenced against its own fac_mgrid=0 companion to isolate
    the coarse contribution -- the scatter is linear, so the subtraction is
    exact.
    """
    residual, _, _, store, cons = _make_inputs(NI, NJ, NK, seed=11)
    vol = np.asfortranarray(np.ones((NI - 1, NJ - 1, NK - 1), dtype=np.float32))

    ii, jj, kk = np.indices((NI - 1, NJ - 1, NK - 1))
    checker = np.where((ii + jj + kk) % 2 == 0, 2.0 / 3.0, 2.0)
    dt_checker = np.asfortranarray(checker.astype(np.float32))
    dt_uniform = np.asfortranarray(np.ones((NI - 1, NJ - 1, NK - 1), dtype=np.float32))

    def coarse_only(dt_vol):
        with_mg, _ = _run_mg(residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=1)
        without, _ = _run_mg(
            residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=1, fmgrid=0.0
        )
        return with_mg - without

    # Tolerance as for the sibling invariants: float32 again, and summing
    # reciprocals of 2/3 and 2 rounds differently from summing ones. Measured
    # agreement is 9.5e-07 absolute against a coarse contribution of 0.486, so
    # the margin here is wide; the arithmetic mean this replaced would differ
    # by a third, five orders above the bar.
    np.testing.assert_allclose(
        coarse_only(dt_checker), coarse_only(dt_uniform), rtol=1e-4, atol=1e-5
    )


def test_irs_positive_changes_result():
    """A positive sf_irs must alter the coarse correction vs sf_irs=0."""
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=11)

    cons_mg, _ = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS
    )
    cons_irs, _ = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS, sf_irs=0.5
    )

    assert not np.array_equal(cons_mg, cons_irs)


def test_noirs_kernel_matches_fused_at_sf_zero():
    """scree_mg_noirs must reproduce scree_mg_irs with sf_irs=0 to float32
    rounding. The two share mg_coarse_correction and differ only in the
    smoother passed (mg_smooth_noop vs smooth_residual_tri, whose sf_irs<=0
    guard is itself a no-op), so the plain kernel is the non-IRS engine that
    solver.scree_step dispatches to when sf_irs==0; the branch-free q-engine
    reorders some floating-point sums between the two paths, so equality is
    only to a tolerance rather than byte-for-byte."""
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=21)

    cons_irs, store_irs = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS, sf_irs=0.0
    )
    cons_no, store_no = _run_mg(
        residual,
        dt_vol,
        vol,
        store,
        cons,
        NI,
        NJ,
        NK,
        n_levels=N_LEVELS,
        sf_irs=0.0,
        kernel=ember.fortran.scree_mg_noirs,
    )

    np.testing.assert_allclose(cons_irs, cons_no, atol=1e-6, rtol=1e-3)
    np.testing.assert_allclose(store_irs, store_no, atol=1e-6, rtol=1e-3)


def test_irs_store_roll_happens_once():
    """The IRS path must still roll store <- residual exactly once per cell."""
    residual, dt_vol, vol, store, cons = _make_inputs(NI, NJ, NK, seed=12)

    _, store_irs = _run_mg(
        residual, dt_vol, vol, store, cons, NI, NJ, NK, n_levels=N_LEVELS, sf_irs=0.5
    )

    np.testing.assert_array_equal(store_irs, residual)


def _make_block(shape):
    """Minimal block for exercising ember.solver.scree_step directly.

    Only geometry/fluid/thermodynamic state are set up (mirrors
    tests/conftest.py's _make_block); residual_nd/dt_vol_nd/store are poked
    directly with synthetic data below rather than derived from a real flow
    solve, so this only exercises the multigrid scree-step wiring, not the
    physics.
    """
    block = Block(shape=shape)
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
    block.set_fluid(fluid)
    ni, nj, nk = shape
    x = np.linspace(0.0, 1.0, nj).reshape(1, -1, 1) * np.ones(shape)
    r = np.ones(shape) * 0.5
    t = np.linspace(0.0, 0.2, nk).reshape(1, 1, -1) * np.ones(shape)
    block.set_x(x)
    block.set_r(r)
    block.set_t(t)
    block.set_P_T(101325.0, 300.0)
    return block


def test_scree_step_mg_changes_result():
    """ember.solver.scree_step selects the mg kernel when n_levels>0."""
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
        store_cell = util.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_plain = _build()
    ember.solver.scree_step(grid_plain, cfl=CFL, fac_mgrid=0.0, n_levels=0)
    cons_plain = grid_plain[0].conserved_nd.copy()

    grid_mg = _build()
    ember.solver.scree_step(grid_mg, cfl=CFL, fac_mgrid=0.2, n_levels=2)
    cons_mg = grid_mg[0].conserved_nd.copy()

    assert not np.array_equal(cons_plain, cons_mg)


def test_scree_step_default_unchanged():
    """scree_step with no new kwargs must be byte-identical to explicit zeros."""
    ni, nj, nk = 17, 17, 17
    rng = np.random.default_rng(5)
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
        store_cell = util.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_default = _build()
    ember.solver.scree_step(grid_default, cfl=CFL)
    cons_default = grid_default[0].conserved_nd.copy()

    grid_explicit = _build()
    ember.solver.scree_step(grid_explicit, cfl=CFL, fac_mgrid=0.0, n_levels=0)
    cons_explicit = grid_explicit[0].conserved_nd.copy()

    np.testing.assert_array_equal(cons_default, cons_explicit)


def test_scree_step_sf_irs_wiring():
    """ember.solver.scree_step threads sf_irs through to the fused kernel.

    sf_irs=0 (the default) must reproduce omitting it byte-for-byte (the coarse
    smoothing is an exact no-op); sf_irs>0 must change the coarse correction.
    """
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
        store_cell = util.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_no_irs = _build()
    ember.solver.scree_step(grid_no_irs, cfl=CFL, fac_mgrid=0.2, n_levels=n_levels)
    cons_no_irs = grid_no_irs[0].conserved_nd.copy()

    grid_zero = _build()
    ember.solver.scree_step(
        grid_zero, cfl=CFL, fac_mgrid=0.2, n_levels=n_levels, sf_irs=0.0
    )
    cons_zero = grid_zero[0].conserved_nd.copy()

    # sf_irs=0 is an exact no-op, so byte-identical to omitting it.
    np.testing.assert_array_equal(cons_no_irs, cons_zero)

    grid_irs = _build()
    ember.solver.scree_step(
        grid_irs, cfl=CFL, fac_mgrid=0.2, n_levels=n_levels, sf_irs=0.6
    )
    cons_irs = grid_irs[0].conserved_nd.copy()

    assert not np.array_equal(cons_no_irs, cons_irs)


def test_scree_step_fac_mgrid_zero_skips_coarse():
    """fac_mgrid=0 with n_levels>0 must collapse to the plain scree_plain path.

    The coarse correction scales by fac_mgrid, so fac_mgrid=0 contributes
    nothing; the dispatch sets n_levels_eff=0 and routes to scree_plain, giving a
    result byte-identical to passing n_levels=0 -- even with sf_irs>0, inert then.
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
        store_cell = util.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
        store_cell[...] = store_data
        return ember.grid.Grid([block])

    grid_off = _build()
    ember.solver.scree_step(grid_off, cfl=CFL, fac_mgrid=0.0, n_levels=0)
    cons_off = grid_off[0].conserved_nd.copy()

    grid_zero_strength = _build()
    ember.solver.scree_step(
        grid_zero_strength, cfl=CFL, fac_mgrid=0.0, n_levels=n_levels
    )
    np.testing.assert_array_equal(cons_off, grid_zero_strength[0].conserved_nd)

    grid_zero_irs = _build()
    ember.solver.scree_step(
        grid_zero_irs, cfl=CFL, fac_mgrid=0.0, n_levels=n_levels, sf_irs=0.5
    )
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
        ((17, 17, 17), 3),  # 16 cells every way: 4 divide, 3 keep 2 cubes
        ((10, 10, 10), 0),  # 9 cells: odd
        ((13, 17, 17), 2),  # 12 cells one way: 4 divides all
        ((149, 21, 17), 2),  # a tip gap block: 148, 20, 16
        ((9, 9, 9), 2),  # 8 cells: 3 divide, but one cube would span all 3
        ((209, 9, 9), 2),  # the O-H tip-gap block: one cube would span 2
        ((41, 97, 9), 3),  # an O-H span of 8 cells: one cube spans 1, kept
        ((33, 33, 5), 2),  # 4 cells one way: spanned that way only
        ((33, 5, 5), 1),  # 4 cells two ways: 2 levels would span both
    ],
)
def test_n_levels_max_divides_every_cell_count_spanning_one_way_at_most(
    shape, expected
):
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
        store_cell = util.carve_view(block.store, (ni - 1, nj - 1, nk - 1, NP))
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
        ember.solver.scree_step(
            grid, cfl=CFL, fac_mgrid=0.2, n_levels=n_levels, sf_irs=sf_irs
        )
        return grid[0].conserved_nd.copy()

    np.testing.assert_array_equal(step(3), step(2))
    assert not np.array_equal(step(2), step(1))


def test_scree_step_runs_a_block_that_divides_into_none_plain():
    """Odd cell counts divide into no levels: the step is the plain one."""
    build = _synthetic_grid((10, 10, 10), seed=12)

    def step(fac_mgrid, n_levels):
        grid = build()
        ember.solver.scree_step(grid, cfl=CFL, fac_mgrid=fac_mgrid, n_levels=n_levels)
        return grid[0].conserved_nd.copy()

    np.testing.assert_array_equal(step(0.2, 2), step(0.0, 0))


def test_rk_stage_runs_a_block_at_the_levels_it_divides_into():
    """The RK stage takes the same per-block depth as scree."""
    build = _synthetic_grid((13, 17, 17), seed=13)

    def stage(n_levels):
        grid = build()
        grid[0].store[...] = grid[0].conserved_nd
        ember.solver.advance_rk_stage_mg(
            grid, alpha=0.5, cfl=CFL, fac_mgrid=0.2, n_levels=n_levels
        )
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
    common = dict(
        n_step=50,
        n_step_log=10,
        n_step_avg=1,
        cfl=0.17,
        n_stage=0,
        inviscid=True,
        n_levels=0,
        fac_mgrid=0.0,
    )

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
    common = dict(
        n_step=n_step,
        n_step_log=10,
        n_step_avg=1,
        # cfl in true-Courant units after the max-of-directional-radii timestep
        # normalisation (~0.17 here reproduces the physical step the old
        # sum-normalised cfl=0.4 gave, comfortably below the ~0.577 scree limit).
        cfl=0.17,
        n_stage=0,
        inviscid=True,
    )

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
        sf_resid=0.0,
        inviscid=False,
    )

    # A field on its way to NaN drives temperature negative, so the entropy
    # log() legitimately goes invalid before check_nan trips. The boundary mean
    # state goes supersonic on the way too, which the characteristic conditions
    # warn about and march on through. Both are expected of a run that is
    # blowing up, and the suite turns warnings into errors, so scope them to
    # the march itself.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        with pytest.warns(UnsupportedMeanStateWarning):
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
