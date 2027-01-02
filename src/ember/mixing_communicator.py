r"""Mixing plane boundary condition communication.

:class:`MixingCommunicator` pairs the two sides of the mixing plane of
:class:`~ember.mixing.MixingPatch`, holds the relaxation factor and the per-pair diagnostics,
and carries out the exchange itself: it takes the cross-plane *flux* mismatch,
splits it by direction of propagation after :cite:t:`Saxer1993`, and writes the
result in the mix variables :math:`[h_0, s, V_r, V_\theta, p]` its patches
take their pitchwise-mean residuals against.
"""

import numpy as np

from ember import perturbation, util
from ember.util import profile


class MixingCommunicator:
    r"""Cross-plane exchange for the mixing plane.

    Follows :cite:t:`Saxer1993` (his Section 5.5): it flux-averages each side,
    takes the jump in that state across the plane, converts the jump to
    characteristic variables and splits it by direction of propagation -- the
    side the mean flow reaches first at each span station owning the
    upstream-running pressure characteristic and the other the remaining four
    (:cite:t:`Holmes2008` Eq. 10-11, per station rather than fixed by
    geometry) -- and integrates the result onto the target itself,

    .. math::

        \mathrm{target}_n = \mathrm{target}_{n-1}
            + \mathrm{rf\_exchange}\,\varepsilon_n,

    following Holmes' Eq. 15 rather than re-anchoring to the live interface
    state every step: the fixed point of the integrating form is exact flux
    balance, where the proportional form leaves a standing offset the size of
    the residual mismatch. A non-physical-state guard is the anti-windup this
    needs in return.

    That target and the patch's own approach to it are two relaxations in series,
    which ring if their factors are near each other. :meth:`exchange_step` has one: it
    gives each side the whole change that would balance the fluxes, to make from its
    own mean, and keeps nothing between steps but the matrices. It has the same fixed
    point. The implicit solver uses it, and the explicit one :meth:`exchange`.

    The relaxation factor is read from the patches at every exchange, so it is
    per plane rather than per grid, and a solver run can retune it on a
    communicator that already exists. Both sides of a plane must agree on it.
    It is the same on every multigrid level.

    The target is written in the mix variables :math:`[h_0, s, V_r, V_\theta,
    p]`, which are exactly the quantities the two patches take their
    pitchwise-mean residuals against; they drive only the mean mode of each
    side's boundary condition and leave the harmonics to the non-reflecting
    relations of the patches themselves.

    See Also
    --------
    ember.mixing : The patch class this pairs
    """

    # Jacobian mapping characteristic variables to the space the exchanged
    # target is written in. Its last row must be the static pressure and its
    # first four the quantities an inflow prescribes, because _write_targets
    # expresses Saxer's split of the interface jump by direction of propagation
    # as a pair of row masks on the target vector.
    _chic_to_target = staticmethod(perturbation.chic_to_mix)

    Ma_clip = 0.05
    r"""Floor on :math:`\lvert \mathit{Ma}_x \rvert` of the symmetrised mean
    state the Jacobians are evaluated on.

    :cite:t:`Holmes2008` Eq. 16: as the mean normal velocity tends to zero the
    eigenvalues of the transformation matrices grow, so the interface
    over-controls to make up for the slow advection the small velocity implies.
    Bounding the magnitude -- not the direction, which a reversed station keeps
    -- is his remedy and this is ember's form of it. It also keeps
    :func:`~ember.perturbation.flux_to_primitive`, which divides by the axial
    velocity, away from zero.

    See :attr:`Ma_clip_max` for the other end of the same band.
    """

    Ma_clip_max = 0.9
    r"""Ceiling on :math:`\lvert \mathit{Ma}_x \rvert` of that same state, the
    other end of :attr:`Ma_clip`'s band.

    Holmes bounds the normal velocity only from below, because that is where his
    eigenvalues blow up. The upper end matters here for a different reason: the
    plane's whole characteristic treatment is derived for a mean state subsonic
    normal to it (see :class:`~ember.mixing.MixingPatch`), and a station that
    briefly runs past sonic during a transient would otherwise be linearised
    with the wrong number of incoming characteristics rather than merely
    inaccurately. Clipping keeps such a station inside the theory until the flow
    brings it back.
    """

    def __init__(self, grid, mixing_pairs):
        """Initialize with grid and mixing patch pairs.

        Parameters
        ----------
        grid : Grid
            The grid instance.
        mixing_pairs : dict
            Mapping of mixing patch pair information.

        Raises
        ------
        ValueError
            If the two sides of a plane disagree on ``rf_exchange``.
        """
        self._grid = grid
        # The grid reports each pair from both sides; exchange each once, from
        # the side with the lower (bid, pid)
        self.pairs = {
            key: value for key, value in mixing_pairs.items() if key < value[0]
        }
        self._check_rf_exchange()

        # Scratch buffers, lazily allocated on first exchange
        self._vec1 = None
        self._vec2 = None
        self._jac_buf = None
        # The live symmetrised interface state in target space, measured by
        # each _share_average for the exchange that follows it
        self._baseline = None

        # Previous entering flag per (bid, pid, side), the hysteresis state for
        # _calc_shared_entering. Keyed per side because the two patches of a
        # pair have opposite _sign_interior and so, in general, opposite flags.
        self._entering_state = {}

        # Per pair, what exchange_step holds between the steps that are to be fresh
        self._linear = {}

    def _check_rf_exchange(self):
        """Raise if either side of a plane would relax the exchange differently.

        The exchange writes one shared target, so a pair holds one relaxation
        factor; the exchange reads it from the first side. Checked once here
        rather than per exchange, so a value changed on one side alone
        afterwards -- which the solver's push cannot do, since it writes the
        same value to every patch -- goes unnoticed.
        """
        for bid, pid in self.pairs:
            patch1, patch2 = self._get_pair(bid, pid)
            if patch1.rf_exchange != patch2.rf_exchange:
                raise ValueError(
                    f"Mixing plane sides disagree on rf_exchange: "
                    f"{patch1.label!r} has {patch1.rf_exchange}, "
                    f"{patch2.label!r} has {patch2.rf_exchange}"
                )

    def _get_pair(self, bid, pid):
        """Return the two patch objects either side of one mixing plane."""
        patch1 = self._grid[bid].patches[pid]
        (nxbid, nxpid), _ = self.pairs[(bid, pid)]
        patch2 = self._grid[nxbid].patches[nxpid]
        return patch1, patch2

    def _ensure_buffers(self, nspan):
        """Allocate or resize scratch buffers for the given spanwise size."""
        if self._vec1 is None or self._vec1.shape[0] < nspan:
            self._vec1 = util.empty((nspan, 5))
            self._vec2 = util.empty((nspan, 5))
            self._jac_buf = util.empty((nspan, 5, 5))

    @staticmethod
    def _symmetrise(side1, side2, flip, out):
        """Write the mean of the two sides' span profiles into ``out``.

        ``side2`` is taken in ``side1``'s span order, reversed first if the
        pair is flipped. Both are ``(nspan, ...)`` arrays.
        """
        out[:] = side1
        out += side2[::-1] if flip else side2
        out *= 0.5

    @profile
    def _exchange_pair(self, bid, pid, flip):
        """Compute cross-plane targets and write absolute values into each patch.

        Performs inter-patch communication only; does not apply the targets to
        block_view.conserved.  Call the patches' apply() on each side afterwards.
        """
        patch1, patch2 = self._get_pair(bid, pid)

        b_avg, nspan = self._share_average(patch1, patch2, flip)
        self._calc_mismatch(patch1, patch2, flip, b_avg, nspan)
        self._write_targets(patch1, patch2, flip, b_avg, nspan)

    def _exchange_pair_step(self, bid, pid, flip, fresh):
        """Give each side of a pair the change that would balance the fluxes."""
        patch1, patch2 = self._get_pair(bid, pid)
        # The frame may turn when it settles, and the matrices are in it
        settled = patch1._sign_settled and patch2._sign_settled
        if fresh or not settled or (bid, pid) not in self._linear:
            self._linear[bid, pid] = self._linearise_pair(patch1, patch2, flip)
        flux_to_step, baseline, gap, step = self._linear[bid, pid]

        self._calc_gap(patch1, patch2, flip, gap)
        util.matvec(flux_to_step, gap, out=step)

        # No step where it would lead either side to a state that is not physical
        ends = np.stack((baseline + step, baseline - step))
        step[self._find_unphysical(ends, patch1).any(axis=0)] = 0.0
        # As _write_targets at the walls
        step[0], step[-1] = step[1], step[-2]

        # Each towards the other, whichever of them the flow enters. One target for
        # both has the signs of a flow that runs forward, and drives them apart where
        # it is reversed.
        patch1.set_step(step)
        patch2.set_step(-(step[::-1] if flip else step))

    def _linearise_pair(self, patch1, patch2, flip):
        """What takes a flux mismatch to a step at each span station, with room for both.

        One matrix for the products in :meth:`_calc_mismatch` and
        :meth:`_write_targets`, and the state that it is about. The step is that of the
        first side, and the second's is the opposite.
        """
        b_avg, nspan = self._share_average(patch1, patch2, flip)
        flux_to_chic = np.matmul(
            perturbation.primitive_to_chic(b_avg).reshape(nspan, 5, 5),
            perturbation.flux_to_primitive(b_avg).reshape(nspan, 5, 5),
        )
        to_target = self._chic_to_target(b_avg).reshape(nspan, 5, 5)

        # Pressure answers the acoustic that runs upstream, and the rest the others
        idx, p_row = np.arange(nspan), self._get_pressure_row(patch1, nspan)
        pressure = to_target[idx, -1, p_row, None] * flux_to_chic[idx, p_row]
        flux_to_chic[idx, p_row] = 0.0
        flux_to_step = util.empty((nspan, 5, 5))
        flux_to_step[...] = np.matmul(to_target, flux_to_chic)
        flux_to_step[:, -1] = pressure
        room = (util.empty((nspan, 5)) for _ in range(2))
        return flux_to_step, self._baseline, *room

    @staticmethod
    def _calc_gap(patch1, patch2, flip, out):
        """Write the flux of the second side less that of the first into ``out``."""
        patch1.set_flux_avg()
        patch2.set_flux_avg()
        flux2 = patch2.flux_avg_nd
        out[:] = flux2[::-1] if flip else flux2
        out -= patch1.flux_avg_nd

    @staticmethod
    def _get_pressure_row(patch1, nspan):
        """Which acoustic sets the pressure at each span station.

        It is the one incoming to the pressure-reading side, and depends on the mean
        throughflow direction -- row 0 (Vx - a) forward, row 1 (Vx + a)
        reversed -- as each patch's own incoming-characteristic table does
        (see ember.nonreflecting). That direction comes from patch1's shared,
        hysteresis-damped entering flag, not the raw sign of the average, so
        exchange and boundary condition agree on which is incoming.
        """
        forward = (patch1._sign_interior > 0) == patch1._entering_shared
        return np.broadcast_to(np.where(forward, 0, 1), nspan)

    def _share_average(self, patch1, patch2, flip):
        """Give both sides the symmetrised cross-plane average, and one direction.

        Returns
        -------
        b_avg : Block
            The symmetrised pitch-averaged state both sides now share, with its
            axial Mach number clipped away from zero. Every Jacobian downstream
            is evaluated on it, so both sides see the same linearisation.
        nspan : int
            Number of span stations; the length the scratch buffers are sliced to.
        """
        # The patches have to agree on a common pitch-avg state
        # before exchanging, before resolving to interface coordinates

        # First area average the flow field into respective block_avg
        patch1.set_block_avg()
        patch2.set_block_avg()

        # Extract conserved variables
        cons1 = patch1.block_avg.conserved_nd
        cons2 = patch2.block_avg.conserved_nd

        # The scratch buffers are shared by every plane, which may differ in
        # span count, so are sliced to this one's
        nspan = cons1.shape[0]
        self._ensure_buffers(nspan)
        v2 = self._vec2[:nspan]

        self._symmetrise(cons1, cons2, flip, v2)  # v2 = cons_avg

        # Put back into block_avg for use in perturbation Jacobians
        patch1.block_avg.conserved_nd[...] = v2
        patch2.block_avg.conserved_nd[...] = v2[::-1] if flip else v2

        patch1.block_avg.update_cached_conserved()
        patch2.block_avg.update_cached_conserved()

        # The symmetrised interface state in target space, which _write_targets
        # relaxes the mismatch onto. Taken here because the clip below is about
        # to move the axial momentum, and a baseline is wanted for the state the
        # two sides actually share rather than for the one the Jacobians are
        # evaluated on.
        b_avg = patch1.block_avg
        self._baseline = np.stack(
            [b_avg.ho_nd, b_avg.s_nd, b_avg.Vr_nd, b_avg.Vt_nd, b_avg.P_nd], axis=-1
        ).reshape(nspan, 5)

        # Clip b_avg axial Mach into [Ma_clip, Ma_clip_max] before evaluating
        # Jacobians. np.sign is not usable for the direction: it returns 0 at
        # Max == 0, so a stalled station would be clipped to exactly zero axial
        # momentum -- the one value the clip exists to keep out of
        # flux_to_primitive, which divides by it two lines below. A station with
        # no direction of its own takes the downstream one.
        Max = b_avg.Max
        Max_abs = np.abs(Max)
        outside = (Max_abs < self.Ma_clip) | (Max_abs > self.Ma_clip_max)
        if outside.any():
            sign = np.where(Max >= 0.0, 1.0, -1.0)
            Ma_lim = np.clip(Max_abs, self.Ma_clip, self.Ma_clip_max)
            rhoVx_clip = sign * Ma_lim * b_avg.rho_nd * b_avg.a_nd
            b_avg.conserved_nd[..., 1] = np.where(
                outside, rhoVx_clip, b_avg.conserved_nd[..., 1]
            )
            b_avg.update_cached_conserved()

        # Stamp one shared entering direction per span station on both
        # patches, from the state they now both hold. Each patch's own
        # _calc_entering would otherwise read its own local interior, and a
        # mixed-sign station could then have the two sides disagree on which
        # characteristic split they are on -- the split _write_targets is
        # about to build assumes one direction shared by both.
        key = (patch1.label, patch2.label)
        patch1._entering_shared = self._calc_shared_entering(patch1, (*key, 1))
        patch2._entering_shared = self._calc_shared_entering(patch2, (*key, 2))

        return b_avg, nspan

    def _calc_mismatch(self, patch1, patch2, flip, b_avg, nspan):
        """Reduce the flux mismatch to characteristics.

        Leaves ``dchic`` in the shared scratch buffer ``self._vec1[:nspan]``, which
        :meth:`_write_targets` consumes.
        """
        v1 = self._vec1[:nspan]
        J = self._jac_buf[:nspan]
        self._calc_gap(patch1, patch2, flip, v1)

        # Convert flux difference to chic difference using sequential Jacobians
        perturbation.flux_to_primitive(b_avg, out=J)
        util.matvec(J, v1, out=v1)  # v1 = dprim
        perturbation.primitive_to_chic(b_avg, out=J)
        util.matvec(J, v1, out=v1)  # v1 = dchic

    def _calc_shared_entering(self, patch, state_key):
        """One patch's entering flag from the shared symmetrised interface state.

        Mirrors :meth:`~ember.patch.NonReflectingPatch._calc_entering`,
        but reads only the interface state both patches now hold in
        ``patch.block_avg`` (already in this patch's own span order), not the
        patch's own interior -- the interior can differ between the two sides
        of a mixed-sign station, which is exactly what a shared direction is
        for. Hysteresis of :attr:`~ember.patch.NonReflectingPatch._frac_rev_off`
        is kept between exchanges, keyed by ``state_key``, so a station
        hovering about zero still settles into one split instead of
        alternating.

        Parameters
        ----------
        patch : MixingPatch
            The side to compute the flag for, read for its own
            ``_sign_interior`` and its already-oriented ``block_avg``.
        state_key : tuple
            Key identifying this side's hysteresis state across exchanges.

        Returns
        -------
        array
            Boolean, shape ``(nspan,)``.
        """
        avg = patch.block_avg
        sign = patch._sign_interior
        u_face = (sign * avg.Vx_nd).reshape(-1)
        a_nd = avg.a_nd.reshape(-1)

        on = u_face >= 0.0
        off = u_face < -patch._frac_rev_off * a_nd
        prev = self._entering_state.get(state_key)
        if prev is None or prev.shape != on.shape:
            result = on
        else:
            result = np.where(prev, ~off, on)
        self._entering_state[state_key] = result
        return result

    def _write_targets(self, patch1, patch2, flip, b_avg, nspan):
        """Project the characteristic mismatch into target space and write both sides.

        Reads ``dchic`` from the scratch buffer :meth:`_calc_mismatch` left it
        in, splits it by direction of propagation -- the upstream-running
        pressure characteristic against the four downstream-running ones, which
        is :cite:t:`Saxer1993` Eq. 5.66 -- and relaxes the resulting mismatch
        onto the symmetrised baseline of the two sides' current targets.

        The split is expressed as a pair of row masks on the target vector, so
        :attr:`_chic_to_target` has to map characteristics into a space whose
        last row is the static pressure and whose first four rows are the
        quantities an inflow prescribes. Mix space satisfies that.
        """
        v1 = self._vec1[:nspan]
        v2 = self._vec2[:nspan]
        J = self._jac_buf[:nspan]

        # Split into upstream/downstream contributions in chic space. The
        # convective rows always feed the inflow quantities.
        idx, p_row = np.arange(nspan), self._get_pressure_row(patch1, nspan)
        v2[:] = v1  # copy dchic into v2
        acoustic = v2[idx, p_row].copy()  # the one acoustic bound for the P bucket
        v1[...] = 0.0
        v1[idx, p_row] = acoustic  # v1 = dchic_up (the pressure-side acoustic)
        v2[idx, p_row] = 0.0  # v2 = dchic_dn (other acoustic and convective)

        # Convert both to target space with the single fused Jacobian
        self._chic_to_target(b_avg, out=J)
        util.matvec(J, v1, out=v1)  # v1 = dtarget_up
        v1[..., :-1] = 0.0  # zero non-P contribution

        util.matvec(J, v2, out=v2)  # v2 = dtarget_dn
        v2[..., -1] = 0.0  # zero P contribution

        # Combine: v1 = dtarget = dtarget_up - dtarget_dn
        # Change to the first four rows comes from downstream chics
        # Change to P comes from upstream chics
        # For some reason need a -ve sign on dtarget_dn here!
        v1 -= v2

        # v1 holds the error e_n = dtarget. The increment is
        # du = rf_exchange * e_n, added onto the target below.
        v1 *= patch1.rf_exchange  # v1 = du

        # Integrate the target-space mismatch onto the previous target, not
        # the live interface baseline -- Holmes Eq. 15, applied to the
        # auxiliary cells. At the fixed point target_n = target_{n-1} forces
        # rf_exchange*e_n = 0, i.e. exact flux balance; re-anchoring to the
        # baseline every step instead leaves a standing offset of size e_n.
        # The previous target is symmetrised across the two sides, since
        # before the first exchange each side has only seeded itself from its
        # own interior.
        self._symmetrise(patch1.get_target(), patch2.get_target(), flip, v2)

        v2 += v1  # v2 = target_n, before the physical clamp

        self._clamp_physical(v2, patch1)

        # 0th-order extrapolation of targets at hub/casing walls
        v2[0] = v2[1]
        v2[-1] = v2[-2]

        # Assign targets back to patches with correct flip
        patch1.set_target(v2)
        patch2.set_target(v2[::-1] if flip else v2)

    _clamp_Ma_max_sq = 4.0
    r"""Square of the axial Mach number :meth:`_clamp_physical` rejects a
    target above.

    Not 1: the target is an aspiration the patches' own sigma-relaxed mean-mode
    solve chases gradually, not the physical face state itself (which the
    patch's own hard guard in :meth:`~ember.patch.NonReflectingPatch._calc_reference`
    already protects), so a target whose implied axial velocity briefly
    overshoots the subsonic boundary by a little is an ordinary transient of a
    converging integration, not a runaway. Rejecting it anyway -- tried at
    :math:`\mathit{Ma}\geq 1` during development -- snaps a recovering
    trajectory back to the baseline hard enough to leave it oscillating
    indefinitely instead of settling, which is worse than leaving it alone.
    Squared, and compared against the ratio of squares below, so no square root
    is needed at every exchange.
    """

    def _clamp_physical(self, target, patch):
        """Reject a station's updated target if it implies a non-physical state.

        The anti-windup safety net the integrating form of the relaxation
        needs: a target that has wound up past what the
        flow was ever in is not just wrong, it can be a state with no solution
        at all -- negative density, non-positive pressure, or an implied axial
        velocity so far past sonic that the mean-mode Newton solves of
        :class:`~ember.patch.NonReflectingPatch` were never going to
        recover it. Rejected stations fall back to :attr:`_baseline`, the live
        symmetrised interface state :meth:`_share_average` just measured --
        physical by construction, unlike the wound-up target that failed the
        check.

        ``target`` is modified in place. Uses ``patch``'s fluid model; both
        sides of a plane share one, so either patch does.
        """
        bad = self._find_unphysical(target, patch)
        if bad.any():
            target[bad] = self._baseline[bad]

    def _find_unphysical(self, target, patch):
        """Which stations of a target are of no state; see :meth:`_clamp_physical`."""
        fluid = patch.block_view.fluid
        ho, s, Vr, Vt, P = (target[..., i] for i in range(5))

        with np.errstate(invalid="ignore", divide="ignore"):
            rho, u = fluid.set_P_s(P, s)
            a = fluid.get_a(rho, u)
            h = fluid.get_h(rho, u)
            Vx_sq = 2.0 * (ho - h) - Vr**2 - Vt**2
            Max_sq = Vx_sq / a**2

        # A negative Vx_sq (no real axial velocity solves the energy balance)
        # is not rejected on its own: at a stalled or lightly reversed station
        # it is an ordinary excursion of a converging integration, the same
        # territory the patches' own Ma_clip rides through, and rejecting it
        # snaps a recovering trajectory back to the baseline hard enough to
        # leave it oscillating. Only the upper Mach bound, which a negative
        # Max_sq satisfies automatically, gates this check; a negative Vx_sq
        # large enough to matter fails the rho or P checks above first.
        return (
            ~np.isfinite(rho)
            | (rho <= 0.0)
            | ~np.isfinite(P)
            | (P <= 0.0)
            | ~(Max_sq < self._clamp_Ma_max_sq)
        )

    def exchange(self):
        """Compute and write targets for all pairs (no apply step)."""
        for (bid, pid), (_, flip) in self.pairs.items():
            self._exchange_pair(bid, pid, flip)

    def exchange_fields(self, names, weights):
        """What the flow carries into each side of every plane, of transported fields.

        A field only goes the way of the flow, so the side that the flow enters takes the mean
        from across the plane. The side that it leaves needs that mean only at nodes where some
        of it comes back. The direction at each span station is that of the last
        :meth:`exchange_step`, which has to come first.

        Parameters
        ----------
        names : sequence of str
        weights : dict
            As for :meth:`~ember.patch.MixingPatch.get_field_avg`.

        Returns
        -------
        dict
            From the block and patch indices of each side to whether the flow enters at each
            node, of shape ``(nspan, npitch)``, and the values that it has there, of shape
            ``(nspan, len(names))``.
        """
        out = {}
        for key, (key2, flip) in self.pairs.items():
            patch1, patch2 = self._get_pair(*key)
            # Each has a flag of its own, and near no flow at all both may be set
            enters = patch1._entering_shared
            turn = slice(None, None, -1 if flip else None)
            mean1, back1 = patch1.get_field_avg(names, weights)
            mean2, back2 = patch2.get_field_avg(names, weights)
            value = np.where(enters[:, None], mean2[turn], mean1)
            out[key] = enters[:, None] | back1, value
            out[key2] = ~enters[turn, None] | back2, value[turn]
        return out

    def exchange_step(self, fresh=True):
        """Give every side the change of its own mean that would balance the fluxes.

        Each side's next :meth:`~ember.patch.NonReflectingPatch.advance` makes
        :attr:`~ember.patch.NonReflectingPatch.sigma` of it, and ``rf_exchange`` is not
        used. With ``fresh`` false the matrices are those of an earlier call, but the
        fluxes are always those of now, so that alters the way to a balance and not the
        balance.
        """
        for (bid, pid), (_, flip) in self.pairs.items():
            self._exchange_pair_step(bid, pid, flip, fresh)
