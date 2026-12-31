"""Tests for the multigrid prolongation, which is plain INJECTION.

Every fine cell under a coarse block takes that block's correction unaltered,
and the correction -- a cell quantity like the fine term -- rides the same
scatter to the nodes. This replaced a cascaded trilinear prolongation whose
final hop targeted the fine nodes through geometry-derived weights.

What these pin:

1. the state increment from the correction is block-uniform before the scatter,
   and after it is that block value on the nodes interior to a block and the
   mean of two blocks on the faces between them;
2. the DC gain is ``fac_mgrid * sum_l b_l * expon_mgrid**-(l-1)`` fine terms,
   in closed form.

A third property -- the correction vanishes with the residual, so the steady
state is unchanged -- is structural: ``corr_all`` is linear in ``q`` and every
test here differences against a ``fac_mgrid = 0`` run that relies on it.
"""

from pathlib import Path

import numpy as np
import pytest

import ember.block
import ember.grid
import ember.solver
from ember import util
from ember.block import Block
from ember.fluid import PerfectFluid

NP = 5
CFL = 0.4
ALPHA = 0.5  # of the first of two stages
FAC_MGRID = 0.3
EXPON_MGRID = 2.0
N_LEVELS = 3

# 16 cells a side: a multiple of 2**N_LEVELS, as ember.solver._validate_mg
# requires and as the injection index (i+1)/2 depends on (there is no bracket
# and no clamp to fall back on).
SHAPE = (17, 17, 17)

GOLDEN_FILE = Path(__file__).parent / "data" / "mg_inject_golden.npz"


# ---------------------------------------------------------------------------
# Fixtures and reference implementations
# ---------------------------------------------------------------------------


def _make_block(shape, cluster=False):
    """A block with real geometry, so ``vol_nd`` is nonzero and non-uniform.

    ``cluster`` bunches the j nodes towards j=0, which is what makes ``dtblk``
    differ block to block and so is what lets a test tell injection from
    interpolation.
    """
    block = Block(shape=shape)
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72))
    _, nj, _ = shape
    xrt = util.linmesh3((0.0, 0.3), (0.5, 0.9), (0.0, 0.2), shape)
    if cluster:
        s = np.linspace(0.0, 1.0, nj) ** 2.5
        r = 0.5 + 0.4 * s
        xrt[..., 1] = r.reshape(1, -1, 1)
    block.set_x(np.ascontiguousarray(xrt[..., 0]))
    block.set_r(np.ascontiguousarray(xrt[..., 1]))
    block.set_t(np.ascontiguousarray(xrt[..., 2]))
    block.set_P_T(101325.0, 300.0)
    return block


def _seed(block, residual, dt_vol):
    """Poke a synthetic residual and timestep onto a block."""
    block.residual_nd.flags.writeable = True
    block.residual_nd[...] = residual
    block.residual_nd.flags.writeable = False
    block.dt_vol_nd.flags.writeable = True
    block.dt_vol_nd[...] = dt_vol
    block.dt_vol_nd.flags.writeable = False


def _conf(**kwargs):
    """Settings of one bare step: no multigrid, smoothing or limiter unless asked."""
    settings = {
        "n_step": 1,
        "cfl": CFL,
        "n_stage": 0,
        "n_levels": 0,
        "fac_mgrid": 0.0,
        "lag_mgrid": 0.0,
        "sf_resid": 0.0,
        "dampin": 0.0,
    }
    settings.update(kwargs)
    return ember.solver.Solver(**settings)


def _rk_increment(shape, residual, dt_vol, *, fac_mgrid, cluster=False):
    """One RK stage's node increment ``cons - snapshot``."""
    block = _make_block(shape, cluster=cluster)
    _seed(block, residual, dt_vol)
    grid = ember.grid.Grid([block])
    block.store[...] = block.conserved_nd
    snapshot = np.array(block.store, dtype=np.float64)
    conf = _conf(
        n_stage=2, fac_mgrid=fac_mgrid, n_levels=N_LEVELS, expon_mgrid=EXPON_MGRID
    )
    ember.solver._advance_rk_stage_mg(grid, conf, i_stage=0, i_step=0)
    return np.array(block.conserved_nd, dtype=np.float64) - snapshot, block


def _block_sums(field, b):
    """Sum ``field`` over every ``b**3`` block of cells, keeping the trailing axis."""
    ni, nj, nk = field.shape[:3]
    r = field.reshape(ni // b, b, nj // b, b, nk // b, b, -1)
    return r.sum(axis=(1, 3, 5))


def _reference_correction_cells(residual, dt_vol, vol, scale, fac_mgrid, n_levels):
    """The coarse correction as a CELL field, from (PC1), in float64.

    Independent of the kernel: hierarchical restriction written out as flat
    block sums, the volume-weighted harmonic mean for the coarse timestep, and
    the correction of level ``l`` broadcast unaltered over its ``b**3`` cells.
    """
    residual = np.asarray(residual, dtype=np.float64)
    dt_vol = np.asarray(dt_vol, dtype=np.float64)[..., None]
    vol = np.asarray(vol, dtype=np.float64)[..., None]
    out = np.zeros(residual.shape)
    for lvl in range(1, n_levels + 1):
        b = 2**lvl
        cres = _block_sums(residual, b)
        dtblk = _block_sums(vol, b) / _block_sums(vol / dt_vol, b)
        coef = scale * fac_mgrid / b**2 * EXPON_MGRID ** -(lvl - 1)
        corr = coef * dtblk * cres
        out += np.repeat(np.repeat(np.repeat(corr, b, 0), b, 1), b, 2)
    return out


def _scatter_to_nodes(cell):
    """Every node takes the mean of the cells it touches.

    A partition of unity everywhere -- 8 cells in the interior, 4 on a face, 2
    on an edge, 1 at a corner -- which is why a block-constant cell field comes
    through it unchanged inside a block.
    """
    ni, nj, nk = (n + 1 for n in cell.shape[:3])
    acc = np.zeros((ni, nj, nk, cell.shape[3]))
    cnt = np.zeros((ni, nj, nk, 1))
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                acc[di : di + ni - 1, dj : dj + nj - 1, dk : dk + nk - 1] += cell
                cnt[di : di + ni - 1, dj : dj + nj - 1, dk : dk + nk - 1] += 1.0
    return acc / cnt


@pytest.fixture
def synthetic():
    """A residual and timestep varying strongly between ADJACENT cells.

    A smooth ramp will not do: any prolongation reproduces a linear field, so a
    ramp cannot tell injection from interpolation. That mistake has been made
    once already in this subsystem.
    """
    ni, nj, nk = SHAPE
    rng = np.random.default_rng(20260830)
    residual = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol = 0.2 + 1.6 * rng.random((ni - 1, nj - 1, nk - 1))
    return residual, dt_vol


# ---------------------------------------------------------------------------
# 4.1  The increment is uniform over a coarse block
# ---------------------------------------------------------------------------


def test_the_increment_is_uniform_over_a_coarse_block(synthetic):
    """The property the whole scheme rests on, in its post-scatter form.

    The pre-scatter cell increment is never materialised -- the correction is
    fused into the rolling-plane scatter -- and the post-scatter increment is
    NOT block-constant, because block-face nodes are averaged. So the assertion
    is made against the reference cell field pushed through the same scatter,
    plus the direct statement at the nodes interior to a block.
    """
    residual, dt_vol = synthetic
    got, block = _rk_increment(
        SHAPE, residual, dt_vol, fac_mgrid=FAC_MGRID, cluster=True
    )
    off, _ = _rk_increment(SHAPE, residual, dt_vol, fac_mgrid=0.0, cluster=True)
    corr = got - off

    cells = _reference_correction_cells(
        residual, dt_vol, block.vol_nd, ALPHA * CFL, FAC_MGRID, N_LEVELS
    )
    want = _scatter_to_nodes(cells)
    scale = np.abs(want).max()
    assert scale > 0.0
    np.testing.assert_allclose(corr, want, rtol=2e-4, atol=1e-5 * scale)

    # The block-uniformity itself, stated directly. Cells 2a and 2a+1 form
    # level-1 block a, so node 2a+1 -- the only node fed by two cells of one
    # block in every direction -- carries that block's correction unaltered,
    # with nothing averaged into it.
    np.testing.assert_allclose(
        corr[1::2, 1::2, 1::2],
        cells[::2, ::2, ::2],
        rtol=2e-4,
        atol=1e-5 * scale,
    )
    # And the block faces are where the one-cell smoothing lives: node 2a is
    # fed by cells 2a-1 and 2a, which belong to blocks a-1 and a.
    np.testing.assert_allclose(
        corr[2:-2:2, 1::2, 1::2],
        0.5 * (cells[1:-2:2, ::2, ::2] + cells[2:-1:2, ::2, ::2]),
        rtol=2e-4,
        atol=1e-5 * scale,
    )


# ---------------------------------------------------------------------------
# 4.2  A constant residual gives the calibrated gain
# ---------------------------------------------------------------------------


def test_a_constant_residual_gives_the_calibrated_gain():
    """The DC gain, in closed form.

    ``dt_vol`` is held CONSTANT so the closed form is exact: the coarse
    timestep is the volume-weighted harmonic mean ``sum(vol)/sum(vol/dt_vol)``,
    which for constant ``dt_vol`` collapses to ``dt_vol`` on any mesh whatever
    the volumes are, leaving the level correction uniform.

    The closed form is ``fac_mgrid * sum_l b_l * expon_mgrid**-(l-1)`` fine
    terms, which at ``expon_mgrid=2, n_levels=3`` is ``2+2+2 = 6`` -- the three
    levels contribute equally.
    """
    ni, nj, nk = SHAPE
    r_const, dt_const = 0.75, 1.25
    residual = np.full((ni - 1, nj - 1, nk - 1, NP), r_const)
    dt_vol = np.full((ni - 1, nj - 1, nk - 1), dt_const)

    off, _ = _rk_increment(SHAPE, residual, dt_vol, fac_mgrid=0.0)
    on, _ = _rk_increment(SHAPE, residual, dt_vol, fac_mgrid=FAC_MGRID)

    levels = sum(2**lvl * EXPON_MGRID ** -(lvl - 1) for lvl in range(1, N_LEVELS + 1))
    assert levels == pytest.approx(6.0)
    want = ALPHA * CFL * FAC_MGRID * dt_const * r_const * levels

    np.testing.assert_allclose(on - off, want, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4.3  Off is off
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4.4  The correction reaches conserved, on both integrators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sf_irs", [0.0, 1.0])
def test_the_correction_reaches_conserved_rk(synthetic, sf_irs):
    residual, dt_vol = synthetic

    def run(fac_mgrid):
        block = _make_block(SHAPE)
        _seed(block, residual, dt_vol)
        grid = ember.grid.Grid([block])
        block.store[...] = block.conserved_nd
        conf = _conf(
            n_stage=2,
            fac_mgrid=fac_mgrid,
            n_levels=N_LEVELS,
            expon_mgrid=EXPON_MGRID,
            sf_resid=sf_irs,
        )
        ember.solver._advance_rk_stage_mg(grid, conf, i_stage=0, i_step=0)
        return np.array(block.conserved_nd, dtype=np.float64)

    off, on = run(0.0), run(FAC_MGRID)
    assert np.abs(on - off).max() > 1e-6 * np.abs(off).max()


@pytest.mark.parametrize("sf_irs", [0.0, 1.0])
def test_the_correction_reaches_conserved_scree(synthetic, sf_irs):
    residual, dt_vol = synthetic

    def run(fac_mgrid):
        block = _make_block(SHAPE)
        _seed(block, residual, dt_vol)
        grid = ember.grid.Grid([block])
        conf = _conf(
            fac_mgrid=fac_mgrid,
            n_levels=N_LEVELS,
            expon_mgrid=EXPON_MGRID,
            sf_resid=sf_irs,
        )
        ember.solver._scree_step(grid, conf, i_step=0)
        return np.array(block.conserved_nd, dtype=np.float64)

    off, on = run(0.0), run(FAC_MGRID)
    assert np.abs(on - off).max() > 1e-6 * np.abs(off).max()


def test_the_two_integrators_agree_on_the_correction(synthetic):
    """scree and RK build the same coarse push at ``alpha = 1``.

    scree takes one full-weight step, so ``coef_l`` is the RK formula at
    ``alpha = 1``; the fine terms differ (scree's is the Denton-lagged
    ``2*residual - store``) but the correction is built from the same ``q`` by
    the same call, so differencing each against its own ``fac_mgrid = 0`` run
    isolates two things that must match.
    """
    residual, dt_vol = synthetic

    def rk(fac_mgrid):
        block = _make_block(SHAPE)
        _seed(block, residual, dt_vol)
        grid = ember.grid.Grid([block])
        block.store[...] = block.conserved_nd
        conf = _conf(
            n_stage=1, fac_mgrid=fac_mgrid, n_levels=N_LEVELS, expon_mgrid=EXPON_MGRID
        )
        ember.solver._advance_rk_stage_mg(grid, conf, i_stage=0, i_step=0)
        return np.array(block.conserved_nd, dtype=np.float64)

    def scree(fac_mgrid):
        block = _make_block(SHAPE)
        _seed(block, residual, dt_vol)
        grid = ember.grid.Grid([block])
        # store (the Denton history) is zero, so q = 2*residual: halve the
        # residual and the two schemes see the same q.
        conf = _conf(fac_mgrid=fac_mgrid, n_levels=N_LEVELS, expon_mgrid=EXPON_MGRID)
        ember.solver._scree_step(grid, conf, i_step=0)
        return np.array(block.conserved_nd, dtype=np.float64)

    d_rk = rk(FAC_MGRID) - rk(0.0)
    d_scree = scree(FAC_MGRID) - scree(0.0)
    # scree's q is 2*residual where RK's is residual, so its push is doubled.
    # atol carries the float32 cancellation of differencing two O(1) states.
    np.testing.assert_allclose(
        d_scree, 2.0 * d_rk, rtol=1e-4, atol=1e-5 * np.abs(d_rk).max()
    )


# ---------------------------------------------------------------------------
# 4.5  Golden
# ---------------------------------------------------------------------------


def _golden_increment():
    """The assembled coarse increment the golden pins: fixed grid, fixed data."""
    ni, nj, nk = SHAPE
    rng = np.random.default_rng(11)
    residual = rng.standard_normal((ni - 1, nj - 1, nk - 1, NP))
    dt_vol = 0.2 + 1.6 * rng.random((ni - 1, nj - 1, nk - 1))
    on, _ = _rk_increment(SHAPE, residual, dt_vol, fac_mgrid=FAC_MGRID, cluster=True)
    off, _ = _rk_increment(SHAPE, residual, dt_vol, fac_mgrid=0.0, cluster=True)
    return (on - off).astype(np.float32)


@pytest.mark.skipif(not GOLDEN_FILE.exists(), reason="golden not generated")
def test_golden_coarse_increment():
    """Numbers, not properties: 4.1-4.3 pin the shape of the answer, this the answer.

    Regenerate after an intentional change:

        uv run python tests/test_mg_inject.py
    """
    want = np.load(GOLDEN_FILE)["increment"]
    # The increment is assembled in float32 inside scree, so cross-platform
    # gfortran operation-ordering moves the last ULP. rtol=1e-4/atol=1e-6 is
    # the float32-sane band (matching the d_scree vs 2*d_rk check above);
    # a tighter bound only pins one machine's rounding.
    np.testing.assert_allclose(_golden_increment(), want, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    GOLDEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN_FILE, increment=_golden_increment())
    print(f"wrote {GOLDEN_FILE}")
