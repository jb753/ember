"""Pickling patches with their blocks, and attaching them.

Module tested: ember.basepatch, ember.block, ember.grid

A patch reaches its block through a weak reference and caches two views of
it, none of which belongs in a pickle: the reference cannot be pickled, and a
pickled view is a copy of the face rather than a window onto the block. They
are dropped on the way out and rebuilt on the way in, so that pickling never
touches the live objects and anything unpickled comes back attached.

Test cases:
- test_write_emb_leaves_live_patches_alone: writing an EMB file does not
  re-attach, and so reset, the patches of the grid being written
- test_attached_block_round_trips: a block pickled on its own comes back with
  its patches attached to it, their views onto its own data
- test_attached_patch_pickles_unattached: a patch pickled on its own comes
  back detached, ready to attach
- test_read_emb_round_trips: a grid through an EMB file comes back attached
- test_failed_attach_leaves_patch_as_it_was: an attach that fails validation
  leaves the patch attached where it was
- test_a_pickled_collection_does_not_carry_its_block: the patches alone, which
  load back without a block
- test_a_view_pickled_with_its_parent_shares_its_patches: the parent claims
  the collection, whichever is unpickled first
- test_an_empty_block_has_its_own_patches: no live collection is shared with
  the block it was made from
"""

import pickle

import numpy as np
import pytest
from test_mixing import communicator, make_pair, relax

import ember.block
from ember import util
from ember.grid import Grid
from ember.patch import PeriodicPatch


def _block(shape=(5, 4, 6)):
    xrt = util.linmesh3([0.0, 1.0], [1.0, 2.0], [0.0, 0.1], shape)
    block = ember.block.Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_Nb(20)
    return block


def _assert_attached(block):
    """Every patch of ``block`` refers to it and views its own data."""
    for patch in block.patches:
        assert patch.block is block
        # Coordinates are derived on access, so the stored state is what shows
        # whether a view is a window onto the block or a copy of it
        for view in (patch.block_view, patch.block_view_offset_1):
            assert np.shares_memory(view.conserved_nd, block.conserved_nd)
        np.testing.assert_array_equal(patch.block_view.xrt, block.xrt[patch.slice])


def test_write_emb_leaves_live_patches_alone(tmp_path):
    grid, patch_up, patch_dn = make_pair(up={"Vx": 150.0}, dn={"Vx": 140.0, "T": 310.0})
    relax((patch_up, patch_dn), communicator(grid), 6)
    patches = (patch_up, patch_dn)
    assert all(p._sign_settled for p in patches)
    views = [p.block_view for p in patches]

    grid.write_emb(tmp_path / "grid.emb")

    # Not re-attached: a settled frame stays settled and the views are the
    # same objects as before
    assert all(p._sign_settled for p in patches)
    assert all(p.block_view is view for p, view in zip(patches, views))


def test_attached_block_round_trips():
    block = _block()
    block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])

    restored = pickle.loads(pickle.dumps(block))

    assert len(restored.patches) == 2
    _assert_attached(restored)
    # Nothing still points back at the original
    assert all(p.block is not block for p in restored.patches)


def test_attached_patch_pickles_unattached():
    block = _block()
    block.patches.append(PeriodicPatch(k=0))

    loose = pickle.loads(pickle.dumps(block.patches[0]))

    with pytest.raises(ValueError, match="not attached"):
        _ = loose.block
    with pytest.raises(ValueError, match="not attached"):
        _ = loose.block_view
    loose.attach_to_block(block)
    assert loose.block is block


def test_read_emb_round_trips(tmp_path):
    grid, _, _ = make_pair()
    grid.write_emb(tmp_path / "grid.emb")

    restored = Grid.read_emb(tmp_path / "grid.emb")

    for block in restored:
        _assert_attached(block)


def test_failed_attach_leaves_patch_as_it_was():
    block = _block()
    block.patches.append(PeriodicPatch(k=0, i=(0, 4)))
    patch = block.patches[0]
    view = patch.block_view

    # Too short in i for the patch's limits
    with pytest.raises(ValueError):
        patch.attach_to_block(_block(shape=(3, 4, 6)))

    assert patch.block is block
    assert patch.block_view is view


def test_a_pickled_collection_does_not_carry_its_block():
    block = _block(shape=(30, 30, 30))
    block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])

    data = pickle.dumps(block.patches)
    restored = pickle.loads(data)

    # Far smaller than the block's data, which a reference back would carry
    assert len(data) < block._data.nbytes / 10
    assert len(restored) == 2
    assert restored._block is None
    # And the live collection is still the block's
    assert block.patches._block is block


def test_a_view_pickled_with_its_parent_shares_its_patches():
    block = _block()
    block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])
    view = block[:, 0, :]

    for pair in ((block, view), (view, block)):
        restored = dict(zip(map(id, pair), pickle.loads(pickle.dumps(pair))))
        parent, child = restored[id(block)], restored[id(view)]
        assert child.patches is parent.patches
        assert parent.patches._block is parent
        _assert_attached(parent)


def test_an_empty_block_has_its_own_patches():
    block = _block()
    block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])

    out = block.empty((3, 4))

    assert out.patches is not block.patches
    assert len(out.patches) == 0
    assert out.patches._block is out
    out.patches.clear()
    assert len(block.patches) == 2
    # So a pickle of it is its own data and loads back
    restored = pickle.loads(pickle.dumps(out))
    assert len(pickle.dumps(out)) < block._data.nbytes
    assert restored.shape == (3, 4)
