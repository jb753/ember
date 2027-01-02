r"""Mixing plane joining bladerows with circumferentially averaged flow.

:class:`MixingPatch` is either side of a steady stator/rotor
interface after :cite:t:`Saxer1993` (his Section 5.5, Eqs. 5.60-5.66), which
lets the pitchwise mean cross the plane while absorbing the circumferential
harmonics that reach it from either row.

Saxer's interface is deliberately not a new boundary condition. He flux-averages
each side to its mixed-out state (his Eqs. 5.60-5.64), takes the jump in that
state across the plane (Eq. 5.65), converts the jump to a jump in characteristic
variables and splits it by direction of propagation (Eq. 5.66) -- the upstream
side owns the upstream-running pressure characteristic and the downstream side
the other four -- and then, in his words, "the remainder of the boundary
condition treatment is exactly the same as for a standard inflow and outflow
boundary".

So a mixing plane replaces only the **mean-mode target**. Everything else is
inherited from :class:`~ember.patch.NonReflectingPatch` untouched: the
pitchwise Hilbert transform, the frozen pitchwise-mean reference state, the
characteristic split, the under-relaxation
:attr:`~ember.patch.NonReflectingPatch.sigma`, and the non-reflecting
harmonic relations themselves. This class adds no numerics at all; it adds
pairing across the plane, flux averaging, and acceptance of the exchanged
target.

One class serves both sides. Which side a patch is on is the inward face
normal, which is not taken from the class -- both sides are this class -- but
settled by the patch itself, so there is nothing for the caller to get right. The upstream side then prescribes
static pressure and the downstream side the four inflow quantities -- not
because they are different classes, but because that is what their splits work
out to.

Settling it takes two stages, because the answer is not in the mesh. The
geometry gives a provisional side at attach time, which is all the pairing in
:meth:`MixingPatch.check_match` needs and is enough for an axial plane; then
the patch orients the interface frame along the mean
mass flux the first time there is one, and freezes it. Which way the frame
points is what decides whether the plane absorbs the harmonics reaching it or
zeroes them (see :class:`~ember.patch.NonReflectingPatch`), and on a
radial plane the geometry alone would point it upstream half the time -- a
centrifugal stage and a radial-inflow one have the same mesh and opposite
through-flow.

The exchange is carried out by
:class:`~ember.mixing_communicator.MixingCommunicator`, which
writes the target in the mix variables :math:`[h_0, s, V_s, V_\theta, p]` of
:func:`~ember.perturbation.chic_to_mix` -- exactly the space
:class:`~ember.patch.NonReflectingPatch` stores its prescribed target
in, so the exchange writes the patches' own target array and there is nothing to
translate. The implicit solver has the communicator write how far each side is to
go from its own mean instead, and then no target is kept: see
:meth:`MixingPatch.set_step`. Rows 0-3 are what a side the flow enters takes its pitchwise-mean
residuals against, row 4 what a side the flow leaves does, which is Saxer's
split by direction of propagation expressed in those variables.

That correspondence is exact only while each side's flow runs the way its
geometry expects. Where a span station has reversed, the side reads the other
rows of the same target -- so a reversed station on the upstream side is driven
toward the flow standing on the other side of the plane, which is where the flow
entering through it is in fact coming from -- but the *increment* the
communicator formed for those rows still came from the downstream-running part
of the interface jump. At such a station this is no longer Saxer's Eq. 5.66
direction split; it is a relaxation toward a matched state, which is enough.

One restriction, inherited from
:class:`~ember.patch.NonReflectingPatch`: the mean state must be subsonic both
normal to the plane and absolutely. The plane itself may be any surface of
revolution. Backflow is not a restriction either -- a reversed station is
carried by changing which side of the split it is on, and does not re-settle
the frame.

Both sides build their own Hilbert transform on their own pitch and no harmonic
crosses the plane, so the two sides may have different pitchwise node counts and
different blade counts. The spanwise node counts must match.

See Also
--------
ember.mixing_communicator.MixingCommunicator : The exchange
ember.patch.NonReflectingPatch : The condition itself
"""

from types import MappingProxyType

import numpy as np

import ember.fortran as ft
from ember import util
from ember.nonreflecting import NonReflectingPatch


class MixingPatch(NonReflectingPatch):
    r"""One side of a non-reflecting mixing plane.

    Takes its whole prescribed target from the cross-plane exchange, so it needs
    no setter, and seeds every row from its own pitchwise mean before the first
    exchange has happened. Which side of the plane it is on, and so which rows
    it actually imposes, is settled from the flow rather than declared; see the
    module docstring.

    A note on which average is which. The communicator evaluates its Jacobians
    on the *symmetrised cross-plane* average, so both sides linearise the
    interface jump about the same state; each patch's own frozen reference
    state stays its *local* pitchwise mean, because
    the reference-state calculation calls
    :meth:`~ember.patch.RevolutionPatch.set_block_avg` itself and so
    re-derives it after the exchange has overwritten
    :attr:`~ember.patch.RevolutionPatch.block_avg`. The split is deliberate
    and follows Saxer: the interface jump belongs to the interface, the boundary
    condition to the boundary.
    """

    _desc = "non-reflecting mixing plane"

    # Either side of the plane. The geometry gives a provisional answer at
    # attach time and the flow settles it on the first step; see
    # _enter_resolved.
    _sign_interior = None

    # A face whose mean normal Mach number is below this is treated as having
    # no direction to settle against, and the frame is left provisional for
    # another step. Measured against the speed of sound rather than against the
    # face's own flux, which is a scale that vanishes with the thing it is
    # scaling and leaves a grid at rest settling on round-off. Loose: the point
    # is only to reject a grid that is not yet moving, not to wait for a
    # converged flow.
    _Ma_settle = 1e-3

    # The exchange fills every row, so nothing is required of the user, and
    # every row is seeded from this side's own mean until it has run once.
    _target_setters = MappingProxyType({})

    _target_seeded = (0, 1, 2, 3, 4)

    def _setup(self):
        super()._setup()
        self._flux_avg = None
        # Relaxation of the cross-plane mismatch, read by the communicator at
        # every exchange. Held here rather than on the communicator so it
        # survives the pickle that drops the communicator, and so the two
        # planes of a multi-row grid can damp at different rates; both sides of
        # a plane must agree on it. Distinct from
        # :attr:`~ember.patch.NonReflectingPatch.sigma`, which relaxes this
        # side's own characteristic correction. Kept low: the exchange is stiff
        # feedback, and its integrating form has a tight stability limit.
        self.rf_exchange = 0.02
        # Per-station entering flag the communicator computed from the shared
        # symmetrised interface state, stamped here by
        # :class:`~ember.mixing_communicator.MixingCommunicator`
        # once per exchange; see :meth:`_calc_entering`. ``None`` until the
        # first exchange has run, so attach-time and pre-exchange solves fall
        # back to this patch's own local reading.
        self._entering_shared = None
        # Whether the frame axis has been settled against a flow; see
        # _enter_resolved. False means the provisional geometric frame the base
        # class built at attach is still in force.
        self._sign_settled = False

    def _calc_entering(self, avg):
        """Span stations the mean flow enters through, from the shared direction.

        Both sides of a mixed-sign station must agree on which characteristic
        split they are on -- the communicator's own split of the interface jump
        (see :meth:`~ember.mixing_communicator.MixingCommunicator._write_targets`)
        already assumes one shared direction, so if each side instead read its
        own local interior to decide entering/leaving, a station straddling the
        two could disagree with the split the exchange built for it. The
        communicator computes one direction from the symmetrised interface
        state and stamps it here every exchange; only before the first
        exchange, or on a patch the communicator has not touched (there is
        none such for this class, but a resized target falls back safely too),
        is the local computation of the base class used.
        """
        shared = self._entering_shared
        if shared is not None and shared.shape == avg.Vx_nd.reshape(-1).shape:
            return shared
        return super()._calc_entering(avg)

    def _copy(self, c):
        # NonReflectingPatch._copy is shared with the inlet and outlet, neither
        # of which has an exchange to relax, so extend it here rather than
        # there.
        super()._copy(c)
        c.rf_exchange = self.rf_exchange
        # _sign_settled is deliberately not carried: the copy re-settles
        # against its own block's flow, as _ref and the splits are rebuilt.

    def _enter_resolved(self):
        r"""Settle the frame axis against the flow, once, before the first rotation.

        A mixing plane is the one condition in the family that cannot know from
        its class which way its flow runs -- both sides are the same class, and
        which is upstream is a property of the machine, not of the mesh. So the
        provisional frame the base class took from the geometry is replaced
        here, the first time there is a flow to take it from, by the one whose
        axis runs along the mean mass flux through the face.

        That orientation is what keeps the plane non-reflecting. The Giles and
        Saxer harmonic relations are derived for mean flow along the frame axis
        and the condition zeroes the harmonics where the flow opposes it (see
        :class:`~ember.patch.NonReflectingPatch`), so an axis pointing
        the wrong way would leave a plane that still balances the mean but
        reflects every harmonic reaching it -- silently, and at every span
        station rather than only the reversed ones. On an axial machine the
        provisional frame is already right and this changes nothing; on a
        radial one it is what stops the plane being pointed upstream.

        Both sides of a plane see the same flow direction and start from
        antiparallel normals, so they settle to opposite signs, which is what
        :meth:`check_match` needs of them.

        Deferred rather than forced on the first call: a grid initialised at
        rest has no direction to offer, and freezing an arbitrary one would be
        worse than waiting a step for the march to develop one. A later
        *reversal* does not re-settle -- that is the per-station split's job,
        and re-settling would move the frame under a target already written in
        it.
        """
        if self._sign_settled or self._rot_to is None:
            return

        # Read in (x, r) coordinates: this runs before the rotation goes on.
        # Area- and pitch-weighted, so a face whose flux changes sign along the
        # span settles on the direction that carries the net flow.
        b = self.block_view
        cons = b.conserved_nd
        rot = self._rot_to
        rhoVn = rot[..., 0, 0] * cons[..., 1] + rot[..., 0, 1] * cons[..., 2]
        dA = self._dA_node
        mass = float(np.sum(self._pitch_mean(rhoVn).reshape(-1) * dA))
        rho = float(np.sum(self._pitch_mean(cons[..., 0]).reshape(-1) * dA))
        a_nd = float(np.sum(self._pitch_mean(b.a_nd).reshape(-1) * dA) / np.sum(dA))
        if rho <= 0.0 or abs(mass / rho) <= self._Ma_settle * a_nd:
            return

        self._sign_settled = True
        if mass > 0.0:
            # The provisional axis already runs with the flow.
            return

        # Turn the frame through pi to face the other way. The velocity in the
        # surface turns with it, so anything already written in the old frame
        # -- a target from an exchange that ran before the flow developed, a
        # face state this patch authored -- has to turn too.
        self._sign_interior = -self._sign_interior
        self._build_rot_matrices(inward=self._sign_interior > 0)
        self._split_entering = self._calc_split(True)
        self._split_leaving = self._calc_split(False)
        if self._target is not None:
            self._target[..., 2] = -self._target[..., 2]
        if self._prim_prev is not None:
            self._prim_prev[..., 1:3] = -self._prim_prev[..., 1:3]

    def set_block_avg(self):
        """Pitch-average the face, in interface coordinates.

        Overridden only to hold the rotation: the communicator calls this from
        outside any of the boundary condition's own entry points, and the
        cross-plane average it builds has to be in the same frame on both
        sides. See :meth:`set_flux_avg`.
        """
        with self._resolved():
            super().set_block_avg()

    def set_flux_avg(self):
        """Compute pitch-averaged node fluxes and store in :attr:`flux_avg_nd`.

        Called by
        :class:`~ember.mixing_communicator.MixingCommunicator`
        before reading :attr:`flux_avg_nd` to form the cross-plane flux
        difference of Saxer Eq. 5.65.

        Taken in interface coordinates, so what the kernels below compute as
        the ``x``-direction flux is the flux through the face whatever the
        face's orientation. The two sides of a plane share a meridional
        geometry and settle to opposite signs, so their frame axes coincide and
        the difference the communicator takes is between fluxes resolved the
        same way.
        """
        with self._resolved():
            b = self.block_view
            cons = b.conserved_nd
            w = self._weight_pitch_face
            P = b.P_nd
            # As ho_nd, for any fluid, but from what is here already
            ho = (cons[..., 4] + P) / cons[..., 0]
            ni, nj, nk = b.shape
            if self.pitch_dim == 0:
                dest = self._flux_avg.reshape(nj, nk, 5)
                ft.flux_avg_i(cons, P, ho, w, dest)
            elif self.pitch_dim == 1:
                dest = self._flux_avg.reshape(ni, nk, 5)
                ft.flux_avg_j(cons, P, ho, w, dest)
            else:
                dest = self._flux_avg.reshape(ni, nj, 5)
                ft.flux_avg_k(cons, P, ho, w, dest)

    def set_step(self, step):
        """Set how far this side's own mean is to go, in place of a target to go to.

        Called by :meth:`~ember.mixing_communicator.MixingCommunicator.exchange_step`.
        The next :meth:`advance` goes :attr:`sigma` of the way. The target is then out
        of date, so it is seeded again from the flow when next wanted.

        Parameters
        ----------
        step : array of shape ``(nspan, 5)``
            Nondimensional change of ``[ho, s, Vr, Vt, P]``.
        """
        self._check_attached()
        if self._step is None:
            self._step = util.zeros(step.shape)
        self._step[...] = step
        self._target_set[:] = False

    def set_target(self, target=None):
        """Set the exchanged target, from an explicit array or this side's own mean.

        Called by
        :class:`~ember.mixing_communicator.MixingCommunicator`
        after each exchange. Omitting ``target`` re-seeds from the pitchwise
        mean of the current face state instead, which is how a patch that has
        not yet been exchanged gets a consistent starting point.

        Parameters
        ----------
        target : array of shape ``(nspan, 5)``, optional
            Nondimensional ``[ho, s, Vr, Vt, P]`` target values.
        """
        self._check_attached()
        if target is None:
            self._target_set[:] = False
            self._seed_target()
        else:
            self._target[...] = target.reshape(self._target_shape())
            self._target_set[:] = True
        self._step = None

    def get_field_avg(self, names, weights):
        """Pitchwise means of transported fields, by the mass flow that leaves here.

        Nodes where the flow comes back have no part, so a mean is never beyond the values
        on the face. They are to have the mean themselves, as what comes back is mixed out. The
        net flux of a field is then that of the mean with the net mass flow, which is what
        goes on from the other side.

        Parameters
        ----------
        names : sequence of str
            Of :attr:`Block.fields <ember.block.Block.fields>`.
        weights : dict
            From a name to another field that its mean is weighted by as well.

        Returns
        -------
        mean : array
            Shape ``(nspan, len(names))``. Stations with nothing to weight by, such as those on a
            wall that the flow sticks to, have the plain mean over the pitch.
        back : array
            Whether the flow comes into the block at each node, of shape ``(nspan, npitch)``.
        """
        block, rot = self.block_view, self._rot_to
        cons = block.conserved_nd
        into = rot[..., 0, 0] * cons[..., 1] + rot[..., 0, 1] * cons[..., 2]
        by_pitch = self._weight_pitch_face
        into = self._sign_interior * into
        by_mass = by_pitch * np.maximum(-into, 0.0)
        out = util.empty((block.shape[self.span_dim], len(names)))
        for i, name in enumerate(names):
            field, tries = block.fields[name], [by_mass, by_pitch]
            if name in weights:
                by_both = by_mass * np.maximum(block.fields[weights[name]], 0.0)
                tries.insert(0, by_both)
            todo = np.ones(len(out), bool)
            for weight in tries:
                total = weight.sum(axis=self.pitch_dim).ravel()
                mean = (weight * field).sum(axis=self.pitch_dim).ravel()
                here = todo & (total > 0.0)
                out[here, i] = mean[here] / total[here]
                todo &= ~here
        dims = self.span_dim, self.pitch_dim
        return out, np.moveaxis(into > 0.0, dims, (0, 1))[..., 0]

    def get_target(self):
        """Return the exchanged target, a nondimensional ``(nspan, 5)`` array.

        Rows are ``[ho, s, Vr, Vt, P]``. Read by
        :class:`~ember.mixing_communicator.MixingCommunicator` to
        form the symmetrised baseline the cross-plane mismatch is relaxed onto,
        which is why a patch that has never been exchanged is seeded here rather
        than left at zero.
        """
        self._check_attached()
        self._seed_target()
        return self._target.squeeze()

    def attach_to_block(self, block):
        """Attach to a block, validate the plane, and allocate the flux average.

        Drops any settled frame: the base class has just rebuilt the
        provisional one from the new block's geometry, so a stale ``settled``
        flag would pin the patch to that provisional frame for the rest of the
        run and never let the flow correct it.
        """
        self._sign_settled = False
        self._step = None
        super().attach_to_block(block)

        nspan = self._block_view.shape[self.span_dim]
        self._flux_avg = util.zeros((nspan, 5))

    def check_match(self, other, rtol=1e-5):
        """Check whether this patch pairs with another across a mixing plane.

        Pairs only with the opposite side of a mixing plane, which the inward
        face normal identifies: the two sides of one plane face each other, so
        their interiors lie on opposite sides of it.
        Matching is then on meridional geometry alone, so the two sides may
        differ in pitchwise resolution and blade count but not in spanwise
        resolution.

        Parameters
        ----------
        other : Patch
            The other patch to compare with.
        rtol : float, optional
            Relative tolerance for matching.

        Returns
        -------
        bool or None
            None if the patches do not match. False if they match with no
            spanwise flip needed. True if they match but ``other``'s span must
            be reversed. Always test with ``is not None``; do not use as a bare
            truthiness check since False is a valid match result.
        """
        if not isinstance(other, MixingPatch):
            return None

        if other._sign_interior == self._sign_interior:
            return None

        if self.shape[self.span_dim] != other.shape[other.span_dim]:
            return None

        return self._check_match_xr(other, rtol)

    @property
    def flux_avg_nd(self):
        """Pitch-averaged flux array, shape ``(nspan, 5)``; populated by :meth:`set_flux_avg` and read by :class:`~ember.mixing_communicator.MixingCommunicator` to form the cross-plane flux difference."""
        self._check_attached()
        return self._flux_avg
