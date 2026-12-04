"""Periodic boundary condition patch.

PeriodicPatch connects coincident or circumferentially periodic block faces.
Connectivity is detected automatically and conserved variables are averaged
at each time step to enforce periodicity.

See Also
--------
ember.patch.Patch : Base class for all patches
"""

from ember.basepatch import Patch


class PeriodicPatch(Patch):
    """Connected boundary to another block.

    This applies to patches which are exactly coincident, and patches which are periodic in the circumferential direction of an annular domain.
    The patches should come in pairs, and connectivity between the two patches is detected automatically. The conserved variables on the two patches are averaged at each time step to enforce periodicity.

    """

    def check_match(self, other, rtol=1e-6):
        """Check if this PeriodicPatch matches another for pairing purposes.

        PeriodicPatch matching requires all x, r, t coordinates to match
        within tolerance, accounting for periodicity in theta and allowing
        for permutations and flips.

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
        if not isinstance(other, PeriodicPatch):
            return None
        return self._check_match_nodes(other, rtol)
