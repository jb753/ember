"""Non-matching interface patch.

NonMatchPatch connects two block faces that occupy the same physical space
but have different nodal distributions, using parametric interpolation.

See Also
--------
ember.patch.Patch : Base class for all patches
ember.patch.PeriodicPatch : Matching periodic boundaries
"""

from ember.basepatch import Patch


class NonMatchPatch(Patch):
    """Non-matching interface between block faces with different node counts.

    Connects two block faces that occupy the same physical space but have
    different nodal distributions. Conserved variables are transferred via
    bilinear parametric interpolation by
    :class:`~ember.nonmatch_communicator.NonMatchCommunicator`, which
    precomputes parametric coordinates at initialisation and interpolates
    each step.

    Unlike :class:`~ember.patch.PeriodicPatch`, which requires identical
    node distributions, and :class:`~ember.patch.MixingPatch`, which
    exchanges only the pitch average, ``NonMatchPatch`` transfers the full
    pointwise solution across the interface.

    Corner x-r coordinates must match between paired faces. Pitchwise and
    spanwise node counts may differ freely.
    """

    def check_match(self, other, rtol=1e-6):
        """Check if this NonMatchPatch matches another for pairing purposes.

        NonMatchPatch matching requires only x,r coordinates to match at corners,
        allowing for different nodal distributions in the varying dimensions.
        Theta coordinates are ignored to allow for circumferential mismatch.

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
        if not isinstance(other, NonMatchPatch):
            return None

        for transform in self._viable_transforms(other.shape, same_size=False):
            if self._compare_coords(
                other, transform, corners_only=True, xr_only=True, rtol=rtol
            ):
                return transform

        return None
