"""Patch matching transforms and index helpers, pinned against regression.

Module tested: ember.basepatch, ember.periodic, ember.cusp, ember.nonmatch

check_match returns the first (perm, flip) under which the other patch's
coordinates land on this one's, so both the set of transforms tried and their
order decide the answer. The expected values below were recorded from the
implementation before the transform generators were merged, so a change to
either shows up here.

Test cases:
- test_periodic_transforms: PeriodicPatch.check_match over every block
  rotation and in-face flip, both directions
- test_nonmatch_transforms: the same for NonMatchPatch, rotations other than
  the two 3-cycles
- test_nonmatch_rotated_faces_pair: NonMatchPatch pairs under every rotation,
  the 3-cycles included, with a transform that lines the corners up
- test_cusp_transforms: CuspPatch.check_match on a block with flipped axes
- test_get_ijk_node / test_get_ijk_face: index arrays on every face, permuted
  and flipped
- test_corners: corner extraction order and shapes
- test_cast_lim_names_the_axis: a bad limit is reported against its own axis
"""

import itertools

import numpy as np
import pytest

import ember.block
from ember import util
from ember.basepatch import _corners
from ember.patch import CuspPatch, NonMatchPatch, PeriodicPatch

ROTATIONS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
THREE_CYCLES = [(1, 2, 0), (2, 0, 1)]
FLIPS = [(), (0,), (1,), (0, 1)]


def _rot_id(rotation):
    return "".join("ijk"[a] for a in rotation)


def _make(xrt, Nb=20):
    block = ember.block.Block(shape=xrt.shape[:3])
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_Nb(Nb)
    return block


def _rotated_pair(cls, rotation, flip=(), shape_B=(5, 4, 3)):
    """Two blocks meeting at t = 0.1, the second with its axes rotated.

    Block A runs (x, r, t) along (i, j, k) and carries a ``cls`` patch on its
    k = -1 face. Block B fills t = 0.1..0.2 with its (x, r, t) axes first
    reversed along ``flip`` and then cycled by ``rotation``, the order of A's
    axes along B's, so the face it shares with A is a different index face of
    B and its in-face axes are A's in another order and direction.
    """
    A = _make(util.linmesh3([0.0, 1.0], [1.0, 2.0], [0.0, 0.1], (5, 4, 3)))
    A.patches.append(cls(k=-1))
    xrt = util.linmesh3([0.0, 1.0], [1.0, 2.0], [0.1, 0.2], shape_B)
    if flip:
        xrt = np.flip(xrt, axis=flip)
    B = _make(np.ascontiguousarray(xrt.transpose(*rotation, 3)))
    # The t = 0.1 face is first along B's t axis, or last if t were flipped
    B.patches.append(cls(**{"ijk"[rotation.index(2)]: -1 if 2 in flip else 0}))
    return A.patches[0], B.patches[0]


# (rotation, flip) -> (A.check_match(B), B.check_match(A)), as recorded
PERIODIC_EXPECTED = {
    ((0, 1, 2), ()): (((0, 1, 2), ()), ((0, 1, 2), ())),
    ((0, 1, 2), (0,)): (((0, 1, 2), (0,)), ((0, 1, 2), (0,))),
    ((0, 1, 2), (1,)): (((0, 1, 2), (1,)), ((0, 1, 2), (1,))),
    ((0, 1, 2), (0, 1)): (((0, 1, 2), (0, 1)), ((0, 1, 2), (0, 1))),
    ((0, 2, 1), ()): (((0, 2, 1), ()), ((0, 2, 1), ())),
    ((0, 2, 1), (0,)): (((0, 2, 1), (0,)), ((0, 2, 1), (0,))),
    ((0, 2, 1), (1,)): (((0, 2, 1), (1,)), ((0, 2, 1), (2,))),
    ((0, 2, 1), (0, 1)): (((0, 2, 1), (0, 1)), ((0, 2, 1), (0, 2))),
    ((1, 0, 2), ()): (((1, 0, 2), ()), ((1, 0, 2), ())),
    ((1, 0, 2), (0,)): (((1, 0, 2), (0,)), ((1, 0, 2), (1,))),
    ((1, 0, 2), (1,)): (((1, 0, 2), (1,)), ((1, 0, 2), (0,))),
    ((1, 0, 2), (0, 1)): (((1, 0, 2), (0, 1)), ((1, 0, 2), (0, 1))),
    ((2, 1, 0), ()): (((2, 1, 0), ()), ((2, 1, 0), ())),
    ((2, 1, 0), (0,)): (((2, 1, 0), (0,)), ((2, 1, 0), (2,))),
    ((2, 1, 0), (1,)): (((2, 1, 0), (1,)), ((2, 1, 0), (1,))),
    ((2, 1, 0), (0, 1)): (((2, 1, 0), (0, 1)), ((2, 1, 0), (1, 2))),
    ((1, 2, 0), ()): (((2, 0, 1), ()), ((1, 2, 0), ())),
    ((1, 2, 0), (0,)): (((2, 0, 1), (0,)), ((1, 2, 0), (2,))),
    ((1, 2, 0), (1,)): (((2, 0, 1), (1,)), ((1, 2, 0), (0,))),
    ((1, 2, 0), (0, 1)): (((2, 0, 1), (0, 1)), ((1, 2, 0), (0, 2))),
    ((2, 0, 1), ()): (((1, 2, 0), ()), ((2, 0, 1), ())),
    ((2, 0, 1), (0,)): (((1, 2, 0), (0,)), ((2, 0, 1), (1,))),
    ((2, 0, 1), (1,)): (((1, 2, 0), (1,)), ((2, 0, 1), (2,))),
    ((2, 0, 1), (0, 1)): (((1, 2, 0), (0, 1)), ((2, 0, 1), (1, 2))),
}

# The same for non-matching faces, which differ in node count. The two
# 3-cycles found no transform when this was recorded, so are left out here and
# covered by test_nonmatch_rotated_faces_pair instead.
NONMATCH_EXPECTED = {
    key: value for key, value in PERIODIC_EXPECTED.items() if key[0] not in THREE_CYCLES
}


@pytest.mark.parametrize(
    "rotation, flip",
    list(PERIODIC_EXPECTED),
    ids=[f"{_rot_id(r)}-flip{''.join(map(str, f))}" for r, f in PERIODIC_EXPECTED],
)
def test_periodic_transforms(rotation, flip):
    a, b = _rotated_pair(PeriodicPatch, rotation, flip)
    assert (a.check_match(b), b.check_match(a)) == PERIODIC_EXPECTED[rotation, flip]


@pytest.mark.parametrize(
    "rotation, flip",
    list(NONMATCH_EXPECTED),
    ids=[f"{_rot_id(r)}-flip{''.join(map(str, f))}" for r, f in NONMATCH_EXPECTED],
)
def test_nonmatch_transforms(rotation, flip):
    a, b = _rotated_pair(NonMatchPatch, rotation, flip, shape_B=(6, 7, 3))
    assert (a.check_match(b), b.check_match(a)) == NONMATCH_EXPECTED[rotation, flip]


@pytest.mark.parametrize("rotation", ROTATIONS, ids=_rot_id)
def test_nonmatch_rotated_faces_pair(rotation):
    """A non-matching interface pairs however the second block's axes run.

    The two 3-cycles are the rotations whose permutation differs from its own
    inverse, so they are the ones a transform filter written against the
    wrong convention would reject.
    """
    pa, pb = _rotated_pair(NonMatchPatch, rotation, shape_B=(6, 7, 3))
    for this, other in ((pa, pb), (pb, pa)):
        transform = this.check_match(other)
        assert transform is not None, f"{this} found no transform onto {other}"

        # The transform takes the other face's corners onto this one's
        perm, flip = transform
        xr_this = _corners(this.block_view.xrt, axis_exclude=-1)[..., :2]
        xr_other = _corners(
            util.apply_perm_flip(other.block_view.xrt, perm, flip), axis_exclude=-1
        )[..., :2]
        np.testing.assert_allclose(xr_other, xr_this, atol=1e-6)


@pytest.mark.parametrize("flip", FLIPS)
def test_cusp_transforms(flip):
    xrt = util.linmesh3([0.0, 0.1], [1.0, 1.1], [-0.05, 0.05], (5, 4, 5))
    if flip:
        xrt = np.ascontiguousarray(np.flip(xrt, axis=flip))
    block = _make(xrt, Nb=60)
    block.patches.extend([CuspPatch(k=0, i=(2, -1)), CuspPatch(k=-1, i=(2, -1))])
    p, q = block.patches
    assert p.check_match(q) == ((0, 1, 2), ())
    assert q.check_match(p) == ((0, 1, 2), ())


# Every face of a (4, 5, 6) block, whole and in part
PATCH_LIMITS = [
    {"i": 0},
    {"i": -1},
    {"j": 0},
    {"j": -1},
    {"k": 0},
    {"k": -1},
    {"k": -1, "i": (1, 2), "j": (2, 4)},
    {"i": 0, "j": (1, 3), "k": (0, 2)},
]
TRANSFORMS = [((0, 1, 2), ()), ((1, 0, 2), (0,)), ((2, 0, 1), (1, 2))]


def _attached(limits):
    block = ember.block.Block(shape=(4, 5, 6))
    patch = PeriodicPatch(**limits)
    patch.attach_to_block(block)
    return patch


def _expected_nodes(patch):
    """Node indices written out element by element, independently of numpy."""
    (i0, i1), (j0, j1), (k0, k1) = patch.ijk_lim_abs
    out = np.empty((i1 - i0 + 1, j1 - j0 + 1, k1 - k0 + 1, 3), dtype=int)
    for a, b, c in itertools.product(*(range(n) for n in out.shape[:3])):
        out[a, b, c] = (i0 + a, j0 + b, k0 + c)
    return out


@pytest.mark.parametrize("limits", PATCH_LIMITS, ids=str)
@pytest.mark.parametrize("perm, flip", TRANSFORMS, ids=str)
def test_get_ijk_node(limits, perm, flip):
    patch = _attached(limits)
    expected = util.apply_perm_flip(_expected_nodes(patch), perm, flip)
    np.testing.assert_array_equal(patch.get_ijk_node(perm, flip), expected)


@pytest.mark.parametrize("limits", PATCH_LIMITS, ids=str)
@pytest.mark.parametrize("perm, flip", TRANSFORMS, ids=str)
def test_get_ijk_face(limits, perm, flip):
    patch = _attached(limits)
    # Faces drop the last node along each direction the patch spans
    cut = tuple(
        slice(None) if d == patch.const_dim else slice(None, -1) for d in range(3)
    )
    expected = util.apply_perm_flip(_expected_nodes(patch)[cut], perm, flip)
    np.testing.assert_array_equal(patch.get_ijk_face(perm, flip), expected)


def test_corners():
    x = np.arange(2 * 3 * 4 * 3).reshape(2, 3, 4, 3)

    # All eight corners of the first three axes, last axis kept, in the order
    # of itertools.product over (first, last) per axis
    got = _corners(x, axis_exclude=-1)
    expected = np.stack(
        [x[i, j, k] for i, j, k in itertools.product((0, -1), repeat=3)]
    )
    np.testing.assert_array_equal(got, expected)

    # Every axis a corner axis
    y = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(_corners(y), [y[0, 0], y[0, -1], y[-1, 0], y[-1, -1]])

    # Excluding by a positive index or a tuple is the same thing
    np.testing.assert_array_equal(_corners(x, axis_exclude=3), got)
    np.testing.assert_array_equal(_corners(x, axis_exclude=(3,)), got)
    assert _corners(x, axis_exclude=(0, 3)).shape == (4, 2, 3)


@pytest.mark.parametrize("axis", ["i", "j", "k"])
def test_cast_lim_names_the_axis(axis):
    with pytest.raises(ValueError, match=f"^{axis} must be an int"):
        PeriodicPatch(**{axis: 1.5})
