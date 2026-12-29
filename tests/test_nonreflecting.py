"""Tests for the machinery shared by both non-reflecting boundary conditions.

Module tested: ember.nonreflecting.NonReflectingPatch

Every test that exercises behaviour a subclass can influence -- the geometry
checks, the mean-state guards, the target bookkeeping, the relaxation -- is
parametrised over both the inflow and the outflow condition. The Hilbert
transform numerics are run once: the matrix is built from the block geometry
alone by base-class code that no subclass touches, and
:func:`test_attach_detects_axes` already covers both patches building it.

Test cases:
- Attachment: axis detection, constant-x plane, interior side, whole pitch
- Hilbert transform: annihilation of the mean, modal response, structural
  properties, agreement with an independent DFT, non-uniform pitch spacing,
  bounded norm, one matrix per span station when the pitchwise distribution
  changes along the span and one shared matrix when it does not
- Shared behaviour: characteristic round trip, relaxation linearity, copy
  semantics, unset targets, collection membership, class member order
- Cadence: the condition advances once a timestep and apply only imposes, so a
  cycle relaxes the same however many stages impose it, while the outgoing
  characteristics still refresh on every one of them
- Guards: backflow, normally supersonic, absolutely supersonic (both warned
  rather than raised, once per excursion, with the march carrying on so the
  solver reports the divergence), and a length scale set after attachment
  carrying through to the averaged block
"""

import importlib
import inspect
import warnings

import numpy as np
import pytest
from nonreflecting_util import (
    P_MEAN,
    PATCH_KINDS,
    PITCH,
    VT_MEAN,
    VX_MEAN,
    advanced_prim,
    attached,
    face_chic,
    face_prim,
    make_block,
    pitch_coords,
    reference_state,
    seed_chic,
    span_stretch,
)

import ember.grid
from ember import perturbation, util
from ember.nonreflecting import UnsupportedMeanStateWarning
from ember.patch import PERMEABLE_TYPES

# Target that mismatches the flow the block is built with, per kind, for the
# tests that need the patch to actually do something.
MISMATCH = {"inlet": {"Vt": VT_MEAN + 30.0}, "outlet": {"P": P_MEAN * 1.02}}


@pytest.fixture(params=list(PATCH_KINDS))
def kind(request):
    """The kind of non-reflecting boundary, "inlet" or "outlet"."""
    return request.param


def _bare(kind, **kwargs):
    """Block and an unattached patch of the given kind, for attachment tests."""
    patch_type, i_face = PATCH_KINDS[kind]
    return make_block(**kwargs), patch_type, i_face


# ---------------------------------------------------------------------------
# Attachment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("span_dim", [1, 2])
def test_attach_detects_axes(kind, span_dim):
    """Span and pitch axes are detected and the Hilbert matrix is square."""
    _, patch = attached(kind, span_dim=span_dim)
    assert patch.span_dim != patch.pitch_dim
    assert patch.const_dim == 0
    npitch = patch.shape[patch.pitch_dim]
    assert patch._hilbert.shape == (npitch, npitch)


def test_attach_accepts_a_canted_face(kind):
    """A face that is not constant-x attaches and carries a rotated frame."""
    block, patch_type, i_face = _bare(kind)
    # Skew the face in x so it is no longer a plane of constant x.
    x = block.x.copy()
    x[i_face] += 0.01 * np.linspace(0.0, 1.0, x.shape[1])[:, None]
    block.set_x(x)
    block.patches.append(patch_type(i=i_face))
    patch = block.patches[-1]
    assert not patch._rot_identity
    assert np.any(np.abs(patch.chi_node) > 0.0)


def test_attach_accepts_either_side_of_a_face(kind):
    """A patch declares what its face is; the geometry does not second-guess it.

    Both end faces of the same duct take either patch type. Which one the user
    put there is what says whether flow comes in or goes out, so the frame axis
    follows the class and not the mesh.
    """
    block, patch_type, i_face = _bare(kind)
    other = -1 if i_face == 0 else 0
    block.patches.append(patch_type(i=other))
    patch = block.patches[-1]
    assert patch._sign_interior == PATCH_KINDS[kind][0]._sign_interior
    # Interior on the other side, so the frame axis has turned to face it.
    assert np.allclose(np.abs(patch.chi_node), np.pi, atol=1e-6)


def test_attach_rejects_partial_pitch(kind):
    """A patch covering only part of the pitch cannot define the transform."""
    block, patch_type, i_face = _bare(kind, npitch=17)
    with pytest.raises(ValueError, match="whole pitch"):
        block.patches.append(patch_type(i=i_face, k=(0, 8)))


# ---------------------------------------------------------------------------
# Hilbert transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stretch", [0.0, 0.4])
def test_hilbert_annihilates_constant(stretch):
    """The transform kills the pitch mean, so it cannot corrupt the mean mode."""
    _, patch = attached(stretch=stretch)
    npitch = patch.shape[patch.pitch_dim]
    assert np.abs(patch._hilbert @ np.ones(npitch)).max() < 1e-5


def test_hilbert_modal_response():
    """H[cos] = +sin and H[sin] = -cos for every resolved mode.

    This pins the sign convention against Giles Eq. 5.16/5.19; with the sign
    reversed both boundary conditions would amplify rather than absorb, and no
    other test would catch it.
    """
    _, patch = attached(npitch=17)
    theta = pitch_coords(17, 0.0)
    m_max = (17 - 1 - 1) // 2
    for m in range(1, m_max + 1):
        phase = 2.0 * np.pi * m * theta / PITCH
        assert np.abs(patch._hilbert @ np.cos(phase) - np.sin(phase)).max() < 1e-5
        assert np.abs(patch._hilbert @ np.sin(phase) + np.cos(phase)).max() < 1e-5


def test_hilbert_structure():
    """Uniform spacing gives a real antisymmetric matrix with wrapped end rows."""
    _, patch = attached(npitch=17)
    hilbert = patch._hilbert
    assert hilbert.dtype == np.float32
    # Antisymmetric up to the node weights, which are uniform except for the
    # half weights on the repeated periodic node.
    interior = hilbert[1:-1, 1:-1]
    assert np.abs(interior + interior.T).max() < 1e-5
    # The repeated periodic node must transform identically at both ends.
    assert np.abs(hilbert[0] - hilbert[-1]).max() < 1e-5


def test_hilbert_matches_dft():
    """The matrix reproduces an independent DFT implementation of Giles Eq. 5.17.

    Two independent implementations of the same equation: the collapse to a
    Hilbert transform is only valid if it agrees with the transform pair
    written out directly.
    """
    _, patch = attached(npitch=17)
    npitch = 17
    n_dist = npitch - 1
    m_max = (n_dist - 1) // 2

    rng = np.random.default_rng(0)
    signal = rng.standard_normal(npitch)
    signal[-1] = signal[0]  # periodic node repeated, as on the patch
    distinct = signal[:-1]

    # Giles Eq. 5.16 and 5.19-5.20 with sign(m) weighting, written directly.
    # His analysis sum carries exp(+2i pi jk/N), which is numpy's ifft, not fft.
    coeff = np.fft.ifft(distinct)
    expect = np.zeros(n_dist)
    for m in range(1, m_max + 1):
        phase = np.exp(-2j * np.pi * m * np.arange(n_dist) / n_dist)
        expect += 2.0 * np.real(1j * coeff[m] * phase)

    got = (patch._hilbert @ signal)[:-1]
    assert np.abs(got - expect).max() < 1e-4 * np.abs(expect).max()


@pytest.mark.parametrize("stretch", [0.2, 0.4])
def test_hilbert_nonuniform_resolves_low_modes(stretch):
    """Stretched pitch spacing stays accurate for the resolved harmonics.

    "Resolved" means at least four nodes per wavelength at the *coarsest*
    local spacing; above that the non-uniform quadrature degrades, which is a
    documented limitation rather than a bug.
    """
    npitch = 33
    _, patch = attached(npitch=npitch, stretch=stretch)
    theta = pitch_coords(npitch, stretch)
    m_resolved = int(PITCH / (4.0 * np.diff(theta).max()))
    assert m_resolved >= 3, "test mesh is too coarse to be meaningful"
    for m in range(1, m_resolved + 1):
        phase = 2.0 * np.pi * m * theta / PITCH
        err = np.abs(patch._hilbert @ np.cos(phase) - np.sin(phase)).max()
        assert err < 0.05, f"mode {m} error {err}"


@pytest.mark.parametrize("stretch", [0.0, 0.4])
@pytest.mark.parametrize("npitch", [17, 33])
def test_hilbert_norm_is_bounded(stretch, npitch):
    """The transform cannot amplify, whatever the pitchwise spacing.

    The discrete Hilbert transform grows only logarithmically with the node
    count, so an unresolved harmonic can leave the boundary slightly
    reflecting but never unstable.
    """
    _, patch = attached(npitch=npitch, stretch=stretch)
    assert np.abs(patch._hilbert).sum(axis=1).max() < 4.0


@pytest.mark.parametrize("span_dim", [1, 2])
def test_span_varying_pitch_builds_one_matrix_per_station(kind, span_dim):
    """A distribution that changes along the span gets a matrix per station."""
    nspan, npitch = 7, 17
    _, patch = attached(
        kind, span_dim=span_dim, nspan=nspan, npitch=npitch, stretch=span_stretch(nspan)
    )
    assert not patch._same_pitch
    assert patch._hilbert.shape == (nspan, npitch, npitch)
    assert patch.weight_pitch.shape[patch.span_dim] == nspan


@pytest.mark.parametrize("span_dim", [1, 2])
def test_span_varying_hilbert_matches_each_station(span_dim):
    """Each station's matrix is the one a face with its distribution would share."""
    nspan, npitch = 5, 17
    stretch = span_stretch(nspan)
    _, patch = attached(span_dim=span_dim, nspan=nspan, npitch=npitch, stretch=stretch)
    for i_span, stretch_span in enumerate(stretch):
        _, ref = attached(
            span_dim=span_dim, nspan=nspan, npitch=npitch, stretch=stretch_span
        )
        assert ref._same_pitch
        assert np.abs(patch._hilbert[i_span] - ref._hilbert).max() < 1e-6


@pytest.mark.parametrize("span_dim", [1, 2])
@pytest.mark.parametrize("stretched", [False, True])
@pytest.mark.parametrize("flow", ["nominal", "reversed", "mixed"])
def test_advance_is_the_sum_of_its_relations(kind, span_dim, stretched, flow):
    """The fused kernel takes the step that the relations give one by one."""
    nspan, npitch = 6, 17
    _, patch = attached(
        kind,
        span_dim=span_dim,
        nspan=nspan,
        npitch=npitch,
        stretch=span_stretch(nspan) if stretched else 0.0,
        sigma=0.3,
        target={"P": 1.02 * P_MEAN},
    )
    assert patch._hilbert.ndim == (3 if stretched else 2)
    patch.update_soln()
    rng = np.random.default_rng(3)
    seed_chic(patch, 0.02 * rng.standard_normal((*patch.shape, 5)).astype("f4"))
    patch.update_soln()
    if flow == "reversed":
        patch._entering = ~patch._entering
    elif flow == "mixed":
        patch._entering = np.arange(nspan) % 3 == 0

    with patch._resolved():
        dchic, prim = (x.copy(order="F") for x in patch._recombine())
        expect = advanced_prim(patch, dchic, prim)
    patch.advance()
    step = np.abs(expect - prim).max(axis=(0, 1, 2))
    assert step[[0, 1, 4]].min() > 1e-4  # An acoustic wave alone has only these
    error = np.abs(patch._prim_prev - expect).max(axis=(0, 1, 2))
    assert (error <= 2e-3 * step + 1e-6).all()


def test_a_leaned_face_keeps_one_matrix(kind):
    """A uniform theta offset along the span is still the same distribution."""
    block, patch_type, i_face = _bare(kind, stretch=0.4)
    lean = 0.3 * PITCH * np.linspace(0.0, 1.0, block.shape[1])
    block.set_t(block.t + lean[None, :, None])
    block.patches.append(patch_type(i=i_face))
    patch = block.patches[-1]
    _, ref = attached(kind, stretch=0.4)
    assert patch._same_pitch
    assert patch._hilbert.shape == ref._hilbert.shape
    assert np.abs(patch._hilbert - ref._hilbert).max() < 1e-6


# ---------------------------------------------------------------------------
# Shared behaviour
# ---------------------------------------------------------------------------


def test_chic_round_trip(kind):
    """The frozen characteristic transform pair is an exact inverse."""
    _, patch = attached(kind)
    patch.update_soln()
    avg = patch.block_avg
    p2c = perturbation.primitive_to_chic(avg)
    c2p = perturbation.chic_to_primitive(avg)
    identity = util.matmat(c2p, p2c)
    expect = np.broadcast_to(np.eye(5, dtype=np.float32), identity.shape)
    assert np.abs(identity - expect).max() < 1e-5


def _reference_recombine(patch):
    """Independent numpy reimplementation of _recombine's pre-fusion formula.

    Deliberately does not call :meth:`NonReflectingPatch._recombine` (which
    now dispatches to the fused ``nonreflecting_recombine_bcast_*`` Fortran
    kernel) so the comparison in :func:`test_recombine_matches_reference_formula`
    is against an implementation independent of what it is checking.
    """
    b = patch.block_view
    ref = patch._ref
    prim_marched = np.stack((b.rho_nd, b.Vx_nd, b.Vr_nd, b.Vt_nd, b.P_nd), axis=-1)
    dchic_prev = util.matvec(ref["p2c"], patch._prim_prev - ref["prim"])
    dchic_marched = util.matvec(ref["p2c"], prim_marched - ref["prim"])
    dchic = np.where(patch._mask_out, dchic_marched, dchic_prev)
    prim = ref["prim"] + util.matvec(ref["c2p"], dchic)
    return dchic, prim


@pytest.mark.parametrize("span_dim", [1, 2])
def test_recombine_matches_reference_formula(kind, span_dim):
    """The fused Fortran kernel agrees with the pre-fusion einsum formula.

    Covers both broadcast axes span_dim can take (NonReflectingPatch is
    restricted to constant-x planes, so span_dim is never the i axis; see
    nonreflecting.f90's module comment) and both patch kinds.
    """
    _, patch = attached(kind, target=MISMATCH[kind], span_dim=span_dim)
    patch.update_soln()
    patch.advance()
    # Deposit a wave so the marched face and _prim_prev differ, exercising
    # the per-characteristic blend rather than just one branch of it.
    wave = np.zeros(patch.shape + (5,), dtype=np.float32)
    wave[..., 0] = 0.02 * np.cos(2.0 * np.pi * patch.block_view.t / PITCH)
    seed_chic(patch, wave)

    expect_dchic, expect_prim = _reference_recombine(patch)
    got_dchic, got_prim = patch._recombine()

    # float32 round-off, scaled to the field: the kernel forms the velocities
    # itself and vectorises the 5x5 transforms, so entries near zero differ
    # from the numpy reference by a few ulp of the field's larger terms.
    tol = {"rtol": 1e-5, "atol": 1e-5}
    np.testing.assert_allclose(
        got_dchic,
        expect_dchic,
        rtol=tol["rtol"],
        atol=tol["atol"] * np.abs(expect_dchic).max(),
    )
    np.testing.assert_allclose(
        got_prim,
        expect_prim,
        rtol=tol["rtol"],
        atol=tol["atol"] * np.abs(expect_prim).max(),
    )


def test_attached_patch_survives_write_emb(kind, tmp_path):
    """An attached patch round-trips through Grid.write_emb/read_emb.

    Regression test: attach_to_block used to cache the resolved
    nonreflecting_recombine_bcast_{j,k} Fortran function as an instance
    attribute. f2py-wrapped functions aren't picklable, and unlike
    _block_ref (a weakref, which write_emb explicitly clears before
    pickling and restores afterward via attach_to_block -- see
    Grid.write_emb), nothing clears a cached kernel reference, so it rode
    straight into the pickle stream. This broke turbine/setup.py in the
    sibling ember-paper repo the moment a non-reflecting patch was
    attached, before even running the solver.
    """
    block, _ = attached(kind, target=MISMATCH[kind])
    grid = ember.grid.Grid([block])

    emb_file = tmp_path / "test_nonreflecting_patch.emb"
    grid.write_emb(str(emb_file))  # must not raise

    reloaded = ember.grid.Grid.read_emb(str(emb_file))
    reloaded_patch = next(iter(getattr(reloaded[0].patches, kind)))
    reloaded_patch.apply()  # must not raise (e.g. a stale None kernel reference)
    assert np.isfinite(face_prim(reloaded_patch)).all()


def test_sigma_scales_the_correction_linearly(kind):
    """Halving sigma halves the applied change.

    Measured in primitives, which is where the relaxation is applied; the
    conserved variables are a nonlinear function of these so their change
    carries a second-order term.
    """
    changes = {}
    for sigma in (1.0, 0.5):
        _, patch = attached(kind, sigma=sigma, target=MISMATCH[kind])
        patch.update_soln()
        before = face_prim(patch)
        patch.advance()
        patch.apply()
        changes[sigma] = face_prim(patch) - before
    ratio = np.abs(changes[0.5]).max() / np.abs(changes[1.0]).max()
    assert ratio == pytest.approx(0.5, abs=1e-3)


def test_apply_alone_does_not_advance_the_condition(kind):
    """The condition steps once a timestep, however many stages impose it.

    Giles bounds that step per timestep -- his 1/N for N pitchwise nodes, a
    restriction on how fast the pitchwise-nonlocal harmonic relations may
    outrun an interior march that moves information one cell -- so taking it
    once per Runge-Kutta stage would scale the rate with the stage count and
    leave sigma dependent on the integrator.
    """
    _, patch = attached(kind, target=MISMATCH[kind])
    patch.update_soln()
    patch.advance()
    patch.apply()
    settled = face_prim(patch)

    for _ in range(4):
        patch.apply()

    np.testing.assert_allclose(face_prim(patch), settled, rtol=1e-6)


@pytest.mark.parametrize("n_stage", [2, 4])
def test_a_cycle_relaxes_the_same_however_many_stages_impose_it(kind, n_stage):
    """The same cycles relax the same, however many stages impose each one.

    Driven by hand rather than through the solver, so the interior march cannot
    mask the difference: the same cycles, differing only in how many times each
    imposes. sigma is a per-timestep quantity and this is what makes it one.

    Compared on _prim_prev, the characteristic state the condition owns.
    """

    def drive(stages):
        _, patch = attached(kind, sigma=0.2, target=MISMATCH[kind])
        for _ in range(5):
            patch.update_soln()
            patch.advance()
            for _ in range(stages):
                patch.apply()
        return patch._prim_prev

    many, one = drive(n_stage), drive(1)
    # Scaled to the state rather than element-wise: Vr is identically zero here,
    # and repeated imposition costs a few 1e-7 of float32 round-trip through the
    # equation of state. A stage-count dependence in the relaxation would be of
    # order sigma, four decades above this.
    np.testing.assert_allclose(many, one, rtol=0.0, atol=1e-5 * np.abs(one).max())


def test_outgoing_characteristics_still_refresh_every_stage(kind):
    """Imposing is per stage even though advancing is not.

    The two were split apart; if imposition had been frozen along with the
    condition's own step, a wave reaching the boundary mid-step would stop
    passing through and the boundary would turn reflective within the step.
    """
    # The acoustic split is fixed by the geometry, so one index is outgoing on
    # each kind whatever the flow does: c_up at an inlet, c_down at an outlet.
    outgoing = {"inlet": 0, "outlet": 1}[kind]

    eps = 2.0e-2
    _, patch = attached(kind, target=MISMATCH[kind])
    patch.update_soln()
    patch.advance()
    patch.apply()
    before = face_chic(patch)

    # Deposit an outgoing wave as a stage's march would, and impose with no
    # advance after it.
    wave = np.zeros(patch.shape + (5,), dtype=np.float32)
    wave[..., outgoing] = eps * np.cos(2.0 * np.pi * patch.block_view.t / PITCH)
    seed_chic(patch, wave)
    patch.apply()

    # The outgoing component came through; the incoming ones did not move,
    # because nothing advanced the condition.
    after = face_chic(patch)
    assert np.abs(after[..., outgoing] - before[..., outgoing]).max() > 1e-2 * eps
    incoming = [i for i in range(5) if i != outgoing]
    np.testing.assert_allclose(
        after[..., incoming], before[..., incoming], atol=1e-3 * eps
    )


def test_copy_preserves_targets_and_drops_caches(kind):
    """copy() carries the boundary condition but not geometry-derived caches."""
    _, patch = attached(kind, sigma=0.25)
    patch.update_soln()
    clone = patch.copy()
    np.testing.assert_array_equal(clone._target, patch._target)
    np.testing.assert_array_equal(clone._target_set, patch._target_set)
    assert clone._target is not patch._target
    assert clone.sigma == patch.sigma
    assert clone._hilbert is None
    assert clone._ref is None
    assert clone._prim_prev is None


def test_a_copy_carries_its_targets_onto_a_coarser_block(kind):
    """A configured patch follows its block through a change of resolution.

    This is what the multigrid hierarchy does: resample the grid, copy the
    patches onto the coarser blocks. The copied target has the fine block's
    span shape, so it is rebuilt at the coarse one -- every prescribed row by
    re-running the setter that filled it, which is the only thing that can
    restore a value the target array alone no longer holds correctly (the
    outflow's prescribed pressure level among them).
    """
    _, patch = attached(kind, nspan=13)
    clone = patch.copy()
    coarse = make_block(nspan=7)
    coarse.patches.append(clone)

    assert clone._target.shape == clone._target_shape()
    assert clone._target.shape != patch._target.shape

    # Prescribed rows come back at the coarse shape carrying what they were
    # given, matching a patch configured on the coarse block from the start.
    # Seeded rows are left for _seed_target to take from the coarse face.
    _, fresh = attached(kind, nspan=7)
    prescribed = list(clone._target_setters)
    assert clone._target_set[prescribed].all()
    np.testing.assert_allclose(
        clone._target[..., prescribed], fresh._target[..., prescribed], rtol=1e-6
    )
    clone.update_soln()
    clone.apply()
    assert np.isfinite(clone.block_view.P_nd).all()


def test_apply_without_targets_raises(kind):
    """Applying before the boundary state is set is an error, not a silent NaN."""
    block, patch_type, i_face = _bare(kind)
    patch = patch_type(i=i_face)
    block.patches.append(patch)
    # advance() stands aside with nothing prescribed, leaving apply() to report
    # it, so a patch missing a setter names the setter rather than failing in
    # the characteristic solve.
    patch.advance()
    with pytest.raises(ValueError, match="missing boundary condition values"):
        patch.apply()


def test_collection_and_permeable(kind):
    """The patch is discoverable and counts as a permeable, non-wall face."""
    block, patch = attached(kind)
    assert getattr(block.patches, kind) == [patch]
    # Not the mixing-plane collection: that shares the characteristic base
    # class but is driven by a cross-plane exchange instead.
    assert block.patches.mixing == []
    assert isinstance(patch, PERMEABLE_TYPES)


@pytest.mark.parametrize(
    "module_name, class_name",
    [
        ("ember.nonreflecting", "NonReflectingPatch"),
        ("ember.inlet", "InletPatch"),
        ("ember.outlet", "OutletPatch"),
        ("ember.mixing", "MixingPatch"),
    ],
)
def test_class_member_order(module_name, class_name):
    """Class members follow the repository ordering convention."""
    from conftest import assert_class_member_order

    module = importlib.import_module(module_name)
    assert_class_member_order(inspect.getsource(module), class_name)


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("Vx", [VX_MEAN, -10.0])
def test_split_follows_the_flow_direction(kind, Vx):
    """The four splits of the table in ember.nonreflecting, checked one by one.

    A characteristic is outgoing when its wave speed carries it out of the
    domain. So the acoustic split is fixed by the geometry -- c_up outgoing when
    the interior is on the +x side, c_down when it is on the -x side -- and the
    three convective characteristics follow the flow. This is the load-bearing
    test for the whole family: get a column wrong here and a boundary condition
    silently overwrites information the interior owns, or keeps stale
    information the interior should have replaced.
    """
    _, patch = attached(kind, Vx=Vx, target={})
    patch.update_soln()

    entering = Vx * patch._sign_interior > 0.0
    assert patch._entering.all() == entering
    acoustic_out = 0 if patch._sign_interior > 0 else 1
    expect = np.zeros(5, dtype=bool)
    expect[acoustic_out] = True
    if not entering:
        expect[2:] = True
    mask = np.broadcast_to(patch._mask_out, patch.shape + (5,))
    np.testing.assert_array_equal(mask[0, 0, 0], expect)


def test_reversed_mean_does_not_raise(kind):
    """Reversal is the other row of the table, not an error."""
    _, patch = attached(kind, Vx=-10.0, target={})
    patch.update_soln()
    patch.advance()
    patch.apply()
    assert np.isfinite(face_prim(patch)).all()


def test_normally_supersonic_warns(kind):
    """A mean state supersonic through the face is not implemented, and says so."""
    _, patch = attached(kind, Vx=500.0, Vt=0.0, target={})
    with pytest.warns(UnsupportedMeanStateWarning, match="normal"):
        patch.update_soln()


def test_absolutely_supersonic_warns(kind):
    """A supersonic but normally subsonic mean state is not implemented."""
    _, patch = attached(kind, Vx=100.0, Vt=400.0, target={})
    with pytest.warns(UnsupportedMeanStateWarning, match="supersonic mean state"):
        patch.update_soln()


def test_supersonic_warns_once_per_excursion(kind):
    """One warning per excursion, not one per timestep.

    A diverging march calls update_soln every step, and the point of warning
    rather than raising is to let it run on to the solver's own divergence
    check; a warning per step would bury that in noise.
    """
    block, patch = attached(kind, Vx=500.0, Vt=0.0, target={})
    with pytest.warns(UnsupportedMeanStateWarning):
        patch.update_soln()

    # Still supersonic, but already reported.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        patch.update_soln()

    # Back inside the envelope, then out again: news the second time.
    block.set_Vx(np.full(block.shape, VX_MEAN, dtype=np.float32))
    patch.update_soln()
    block.set_Vx(np.full(block.shape, 500.0, dtype=np.float32))
    with pytest.warns(UnsupportedMeanStateWarning):
        patch.update_soln()


def test_supersonic_marches_on_rather_than_stopping(kind):
    """After warning, the step is taken: divergence is the solver's to report."""
    _, patch = attached(kind, Vx=500.0, Vt=0.0, target={})
    with pytest.warns(UnsupportedMeanStateWarning):
        patch.update_soln()
    # No exception out of the condition itself, and no loose numpy warnings
    # from the invalid values it is now working on either: the patch owns that
    # noise once it has warned. Whatever it produces is Grid.check_nan's to
    # catch.
    patch.advance()
    patch.apply()


def test_setting_the_length_scale_after_attaching_rescales_the_averaged_block(kind):
    """block_avg follows the block it averages when the length scale moves.

    Angular momentum is the one conserved variable nondimensionalised with
    L_ref in it, so the pitch average has to decode it against a radius on the
    same scale. Left behind, block_avg reports a tangential velocity wrong by
    the ratio of the two scales, which inflates the kinetic energy, deflates
    the internal energy the speed of sound comes from, and takes an ordinary
    subsonic mean state through the supersonic guard.
    """
    block, patch = attached(kind)

    block.set_L_ref(0.04683 * block.L_ref)
    patch.set_block_avg()

    assert patch.block_avg.L_ref == pytest.approx(block.L_ref)
    np.testing.assert_allclose(patch.block_avg.Vt, VT_MEAN, rtol=1e-5)
    np.testing.assert_allclose(patch.block_avg.Vx, VX_MEAN, rtol=1e-5)
    # The state stays where it was, so the guard it would have tripped passes.
    patch.update_soln()


# ---------------------------------------------------------------------------
# Reference scales moving under a configured patch
# ---------------------------------------------------------------------------


def _rescaled(fluid):
    """The test fluid with both its datum and its reference scales moved."""
    fluid_new = fluid.change_datum(2.0e5, 400.0)
    return fluid_new.change_ref(rho_ref=0.7, V_ref=250.0, Rgas_ref=300.0)


def test_target_survives_a_fluid_set_after_it(kind):
    """A prescribed target means the same thing whenever the fluid is set.

    The failure this closes: the setters convert once, so a set_fluid landing
    afterwards used to leave the target frozen against the old reference scales
    and datum. Nothing raised -- the march simply carried the wrong inflow and
    diverged several steps later.

    Stated as the invariance it is: configuring the patch and then moving the
    scales must land in the same place as moving the scales and then
    configuring the patch, which is the order the rest of the codebase
    conventionally uses.
    """
    block, patch = attached(kind)
    fluid_new = _rescaled(block.fluid)

    reference, reference_patch = attached(kind)
    if kind == "inlet":
        # The stagnation state set_ho_s meant under the original fluid, which
        # is what a later change of fluid holds rather than the two numbers
        Po, To = float(reference_patch.Po.mean()), float(reference_patch.To.mean())
    reference.set_fluid(fluid_new)
    # Re-prescribing after the change is the order that always worked.
    state = reference_state()
    if kind == "inlet":
        reference_patch.set_Po_To(Po, To)
        reference_patch.set_Alpha(float(state.Alpha))
        reference_patch.set_Beta(float(state.Beta))
    else:
        reference_patch.set_P(float(state.P))

    block.set_fluid(fluid_new)

    # The stagnation state takes two float32 routes to the same place, through
    # the Po and To read back above and through those set_ho_s kept
    np.testing.assert_allclose(patch._target, reference_patch._target, rtol=1e-5)


def test_stagnation_target_reconverts_against_the_new_fluid():
    """set_Po_To keeps meaning the stagnation state it was given.

    The sharpest case, because the conversion is not a scaling: a change of
    datum shifts enthalpy and entropy affinely, so a target rescaled by the
    ratio of the reference scales would be wrong however carefully it was done.
    Only re-running the conversion recovers the prescribed state.
    """
    block, patch = attached("inlet")
    patch.set_Po_To(2.4e5, 460.0)

    fluid_new = _rescaled(block.fluid)
    block.set_fluid(fluid_new)

    rhoo_nd, uo_nd = fluid_new.set_P_T(2.4e5 / fluid_new.P_ref, 460.0 / fluid_new.T_ref)
    np.testing.assert_allclose(patch.ho_nd, fluid_new.get_h(rhoo_nd, uo_nd), rtol=1e-6)
    np.testing.assert_allclose(patch.s_nd, fluid_new.get_s(rhoo_nd, uo_nd), rtol=1e-6)


def test_a_seeded_row_is_taken_again_rather_than_reconverted(kind):
    """Rows nothing prescribed re-seed from the rescaled face.

    A seeded row is a frozen picture of the flow with no dimensional original
    to reconvert, so the honest response to a change of scales is to look
    again. The block has already rescaled its own field by then, so the row
    comes back at the same dimensional state it held before.
    """
    block, patch = attached(kind)
    patch.update_soln()
    seeded = patch._target_seeded
    before = patch.block.fluid, np.copy(patch._target)

    block.set_fluid(_rescaled(block.fluid))
    assert not patch._target_set[list(seeded)].any()

    patch.update_soln()
    assert patch._target_set[list(seeded)].all()

    # Row 4 is static pressure in both target spaces; compare it dimensionally.
    fluid_old, target_old = before
    if 4 in seeded:
        np.testing.assert_allclose(
            patch._target[..., 4] * patch.block.fluid.P_ref,
            target_old[..., 4] * fluid_old.P_ref,
            rtol=1e-4,
        )


def test_a_fluid_set_after_the_march_starts_restarts_the_condition(kind):
    """The characteristic state is dropped rather than carried across scales.

    _prim_prev and the reference state are nondimensional with no dimensional
    original, so a rescale cannot re-express them and they are rebuilt from the
    face instead. The condition keeps working; it just resumes from the marched
    state.
    """
    block, patch = attached(kind, target=MISMATCH[kind])
    patch.update_soln()
    patch.advance()
    assert patch._prim_prev is not None

    block.set_fluid(_rescaled(block.fluid))
    assert patch._prim_prev is None
    assert patch._ref is None

    patch.update_soln()
    patch.advance()
    patch.apply()
    assert np.isfinite(patch.block_view.P_nd).all()
