"""Cusp boundary condition patch.

CuspPatch handles cusp boundaries across a modelled trailing edge.

See Also
--------
ember.patch.Patch : Base class for all patches
"""

import numpy as np

from ember.basepatch import Patch


class CuspPatch(Patch):
    """Cusp boundary at a modelled trailing edge.

    Marks the faces either side of a zero-thickness trailing edge where two
    block faces meet at a cusp. The two faces exchange flow as if they touched:
    each takes the mean mass flow of the two, carrying the mean velocity, angular
    momentum and stagnation enthalpy. The flow at the nodes is not averaged, so it
    may slip along the cusp.

    Must be on a constant-k face. The i and j extents are both arbitrary: a
    blade that does not run the full span leaves a hub or tip gap where there
    is no trailing edge to cut, and the k face there carries a different patch
    (a periodic seam, whose two sides are nodally coincident and so need no
    correction at all). Paired with the corresponding face on the other side of
    the trailing edge via :py:meth:`~ember.patch.Patch.check_match`, which must
    be the opposite k face of the same block: the kernels couple a block's own
    ``k=1`` and ``k=nk`` faces, so a cusp cannot join two blocks.

    Every CuspPatch on a block must cover the SAME i and j range; see
    :py:meth:`attach_to_block`.
    """

    def attach_to_block(self, block):
        """Attach to block and validate cusp patch constraints.

        Beyond the constant-k face requirement, every CuspPatch already on the
        block must cover the same i and j range as this one. The seam
        correction in the kernels pairs cell ``(i, j)`` on the ``k=1`` face
        with cell ``(i, j)`` on the ``k=nk`` face directly, with no transform,
        and reads the span from whichever patch
        :py:attr:`~ember.block.Block.i_cusp` and
        :py:attr:`~ember.block.Block.j_cusp` find first --- so two cusps
        disagreeing about their extent would silently correct the wrong cells.

        This also forbids a cusp interrupted mid-span: a second patch on the
        same k face would have to carry the same limits, which makes it overlap
        the first, and the collection rejects overlaps. Each cusp is therefore
        a single contiguous i,j interval and a block holds at most the
        ``k=1``/``k=nk`` pair.
        """
        super().attach_to_block(block)

        if self.const_dim != 2:
            raise ValueError(
                f"CuspPatch must be on a constant-k face, but const_dim={self.const_dim}."
            )

        lim = self.ijk_lim_abs
        for other in block.patches.cusp:
            if other is self:
                continue
            if other._block_ref is None:
                # A sibling that is not attached yet cannot be asked what it
                # spans: a limit of -1 is a block size away from a number.
                # Reading and writing a grid attach patches one at a time, so
                # an unattached sibling is routine here; skip rather than
                # raise, since whichever attaches second compares the pair.
                continue
            olim = other.ijk_lim_abs
            if not np.array_equal(lim[:2], olim[:2]):
                raise ValueError(
                    f"All CuspPatches on a block must cover the same i and j "
                    f"range, but this patch spans i {lim[0, 0]}:{lim[0, 1]}, "
                    f"j {lim[1, 0]}:{lim[1, 1]} and an existing one spans "
                    f"i {olim[0, 0]}:{olim[0, 1]}, j {olim[1, 0]}:{olim[1, 1]}."
                )

    def check_match(self, other, rtol=1e-6):
        """Check if this CuspPatch matches another for pairing purposes.

        CuspPatch matching requires the other patch to be on the same block,
        and x and r coordinates to match within tolerance, but allows theta to
        differ. A cusp on another block never matches, however its coordinates
        agree: the kernels could not couple the two, and since theta is ignored
        the faces of a passage split pitchwise would otherwise all coincide.

        Parameters
        ----------
        other : Patch
            The other patch to compare with
        rtol : float, optional
            Relative tolerance for matching

        Returns
        -------
        Optional[Tuple[tuple, tuple]]
            (perm, flip) if patches match, None otherwise
        """
        if not isinstance(other, CuspPatch) or other.block is not self.block:
            return None
        return self._check_match_nodes(other, rtol, xr_only=True)
