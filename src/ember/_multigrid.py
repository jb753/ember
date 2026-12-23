"""Depth limit and scratch layout of the block-sum multigrid.

Kept apart from the solver, which marches with these, because a block sizes its
scratch arena from them.
"""

# The scratch arena is sized for at most this many multigrid levels. Solver
# configuration is validated against it (ember.solver._validate_mg), so a run
# cannot ask for a coarser hierarchy than the arena was built to hold.
MAX_LEVELS = 3


def coarse_scratch_sizes(ni, nj, nk, n_levels, np=5):
    """Element counts for the multigrid kernels' flat packed scratch.

    ``n_corr`` sizes ``corr_all``, which holds every coarse level's scaled
    correction back-to-back (coarsest level first, where the collapse starts) --
    the sum of per-level element counts. Each slot is compact and exactly the
    size the coarse-residual smoother wants, so the restriction gathers straight
    into it and scales it in place; there is no separate coarse-residual buffer.
    ``triw`` is reused per level rather than packed, so it only needs the
    largest (level-1) IRS Thomas-coefficient size. Both are carved once per call
    from ``block.scratch``, never reallocated -- see
    ``_advance_rk_stage_mg`` and ``_scree_step`` in :mod:`ember.solver`.
    """
    n_corr = 0
    for lvl in range(1, n_levels + 1):
        b = 2**lvl
        n_corr += ((ni - 1) // b) * ((nj - 1) // b) * ((nk - 1) // b) * np
    nc1i, nc1j, nc1k = (ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2
    n_tri = 2 * (nc1i + nc1j + nc1k) if n_levels > 0 else 0
    return n_corr, n_tri


# The multigrid kernels' scratch arguments, in the order coarse_shapes
# returns their shapes. Kept together so the two cannot drift apart.
COARSE_NAMES = ("dtblk", "rawbuf", "sdt", "sv", "corr_all", "triw")


def coarse_shapes(ni, nj, nk, n_levels):
    """Shapes of the multigrid kernels' six coarse scratch buffers, in COARSE_NAMES order.

    Separated from the carve so a CALLER can fold these into the single
    ``_buffers.carve_view`` that also carves its own buffers. That matters because
    the multigrid scratch and the caller's increment buffer are live at the same
    time and come from the same arena (``Block.scratch``): carving them together
    is what makes them provably disjoint rather than disjoint by convention. It
    is also what the arena sizing is computed from, so the sizing and the carve
    cannot disagree.
    """
    nc1i, nc1j, nc1k = (ni - 1) // 2, (nj - 1) // 2, (nk - 1) // 2
    n_corr, n_tri = coarse_scratch_sizes(ni, nj, nk, n_levels)
    return (
        (nc1i, nc1j, nc1k),
        (nc1i, nc1j, nc1k, 5),
        (nc1i, nc1j, nc1k),
        (nc1i, nc1j, nc1k),
        (n_corr,),
        (n_tri,),
    )
