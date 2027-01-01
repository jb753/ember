"""Tests for named fields, Block.set_field and Block.fields.

Modules tested: ember.block, ember._struct, and every operation that makes one block of
another: ember.block_util, ember.cut, ember.average, ember.unstructured, ember.grid

Fields linear in the coordinates, which each operation must carry as it does the coordinates
themselves: so what a field holds is checked against those of the result.
"""

import copy
import pathlib

import numpy as np
import pytest
from patch_configurations import configured, passage_block, patch_classes

import ember.average
import ember.cut
from ember.block import Block
from ember.block_util import concatenate, interp_from_arrays, repeat_pitchwise, resample
from ember.grid import Grid
from ember.patch import PeriodicPatch
from ember.unstructured import UnstructuredBlock


def value_c(b):
    return np.asarray(2.0 + 3.0 * b.x - b.r)


def value_d(b):
    return np.asarray(1e5 * b.r + 7e3 * b.x)


def with_fields(block=None, names="cd"):
    """A passage with two fields, added in the order of `names`."""
    block = passage_block() if block is None else block
    for name in names:
        block.set_field(name, {"c": value_c, "d": value_d}[name](block))
    return block


def assert_carried(block, names="cd", rtol=3e-6):
    assert list(block.fields) == list(names)
    assert block._data.shape[-1] == block.nvar == len(block._data_keys) + len(names)
    for name, value in (("c", value_c), ("d", value_d)):
        want = value(block)
        assert block.fields[name].shape == block.shape
        np.testing.assert_allclose(block.fields[name], want, rtol=rtol)


# ---- set and read


def test_set_and_read():
    block = passage_block()
    assert list(block.fields) == [] and len(block.fields) == 0 and not block.fields
    with_fields(block)
    assert_carried(block)
    assert "c" in block.fields and "rho" not in block.fields and "P" not in block.fields
    assert dict(block.fields).keys() == {"c", "d"}
    assert block.fields["c"].dtype == np.float32
    block.set_field("c", 4)
    assert (block.fields["c"] == 4.0).all() and list(block.fields) == ["c", "d"]
    assert "c, d" in repr(block.fields)


def test_what_was_set_before_is_kept():
    block, want = passage_block(), passage_block()
    conserved, P = block.conserved.copy(), block.P.copy()
    with_fields(block)
    np.testing.assert_array_equal(block.conserved, conserved)
    np.testing.assert_array_equal(block.P, P)
    np.testing.assert_array_equal(block.vol, want.vol)
    assert block._data.flags.f_contiguous
    with pytest.raises(ValueError, match="wdist has not been initialised"):
        _ = block.wdist


def test_scales_do_not_change_a_field():
    block = with_fields()
    c, d = block.fields["c"].copy(), block.fields["d"].copy()
    block.set_L_ref(0.3)
    block.set_fluid(block.fluid)
    np.testing.assert_array_equal(block.fields["c"], c)
    np.testing.assert_array_equal(block.fields["d"], d)


def test_a_field_may_have_the_name_of_a_property():
    block = passage_block()
    block.set_field("P", 3.0)
    np.testing.assert_allclose(block.P, 1e5, rtol=1e-5)
    assert (block.fields["P"] == 3.0).all()
    assert (block.cells.fields["P"] == 3.0).all()
    np.testing.assert_allclose(block.cells.P, 1e5, rtol=1e-5)


BAD_NAMES = ["", "two words", "1st", "_c", "rho", "x", "mu_turb", "fluid", "patches"]
BAD_NAMES += ["Omega", "L_ref", "Nb", "label", None, 3, ("c",)]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_refused_names(name):
    block = passage_block()
    with pytest.raises(ValueError, match="cannot be called"):
        block.set_field(name, 1.0)
    assert block.nvar == len(block._data_keys)


@pytest.mark.parametrize("value", [np.nan, np.inf, np.ones(4), np.ones((2, 5, 5, 5))])
def test_refused_values_change_nothing(value):
    block = passage_block()
    view = block[0]
    with pytest.raises(ValueError):
        block.set_field("c", value)
    assert not block.fields and view.P.shape == (5, 5)


def test_reading_errors_help():
    block = with_fields()
    with pytest.raises(KeyError, match="Those set are: c, d"):
        block.fields["e"]
    with pytest.raises(KeyError, match="use block.P"):
        block.fields["P"]
    with pytest.raises(KeyError, match="none"):
        passage_block().fields["c"]
    with pytest.raises(TypeError, match="set_field"):
        block.fields["c"] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        block.fields["c"][0] = 1.0


def test_frozen():
    block = with_fields().freeze()
    for name in "ce":
        with pytest.raises(ValueError, match="frozen"):
            block.set_field(name, 1.0)
    assert_carried(block)


def test_blocks_are_independent():
    one, two = passage_block(), passage_block()
    one.set_field("c", 1.0)
    assert not two.fields and not Block((3,)).fields
    other = one.copy()
    other.set_field("d", 2.0)
    other.set_field("c", 5.0)
    assert list(one.fields) == ["c"] and (one.fields["c"] == 1.0).all()


def test_point_block():
    block = Block()
    block.set_field("c", 2.0)
    assert block.fields["c"] == 2.0


# ---- views


VIEWS = {
    "slice": lambda b: b[1:3, :, 2],
    "flip": lambda b: b.flip(0),
    "transpose": lambda b: b.transpose((2, 0, 1)),
    "reshape": lambda b: b.reshape(b.shape),
    "squeeze": lambda b: b[:1].squeeze(),
    "view": lambda b: b.view(),
}


@pytest.mark.parametrize("name", VIEWS)
def test_views(name):
    block = with_fields()
    view = VIEWS[name](block)
    assert_carried(view)
    # Writing over an old name reaches the whole block, as with any other variable
    view.set_field("c", 9.0)
    assert (view.fields["c"] == 9.0).all() and (block.fields["c"] == 9.0).any()


@pytest.mark.parametrize("name", VIEWS)
def test_new_name_through_a_view_raises(name):
    block = with_fields()
    with pytest.raises(ValueError, match="through a view"):
        VIEWS[name](block).set_field("e", 1.0)
    assert_carried(block)


@pytest.mark.parametrize("name", VIEWS)
def test_stale_views_raise(name):
    block = passage_block()
    view = VIEWS[name](block)
    with_fields(block)
    uses = [
        lambda: view.P,
        lambda: view.x,
        lambda: view.fields["c"],
        lambda: view.set_Vx(1.0),
        lambda: view.set_Omega(1.0),
        lambda: view.set_field("c", 1.0),
        lambda: view[0],
        lambda: view.copy(),
        lambda: view.mean(),
        lambda: view.empty((2,)),
    ]
    for use in uses:
        with pytest.raises(ValueError, match="take the view again"):
            use()
    assert_carried(VIEWS[name](block))


def test_stale_views_raise_in_functions_of_data():
    block = passage_block()
    views = [block[:3], block[2:], block[2].transpose((1, 0))]
    with_fields(block)
    for use in (
        lambda: concatenate(*views[:2]),
        lambda: ember.cut.unstructured(views[0], [[0.2, 0.4], [0.2, 1.6]]),
        lambda: ember.cut.structured_traverse(views[0], [[0.2, 0.4], [0.2, 1.6]]),
        lambda: resample(views[0], 2.0),
        lambda: ember.average.streamtube(views[2], 0.1, 0.9),
    ):
        with pytest.raises(ValueError, match="take the view again"):
            use()


def test_copies_and_means_outlive_a_new_field():
    """They have data of their own, so a field added to the block is nothing to them."""
    block = with_fields(names="c")
    kept = [block.copy(), block.mean(axis=1), block.nanmean(axis=1)]
    block.set_field("d", 1.0)
    for b in kept:
        assert list(b.fields) == ["c"]
        np.testing.assert_allclose(b.fields["c"], value_c(b), rtol=1e-6)


def test_mask():
    block = with_fields()
    mask = np.asarray(block.x) > 0.6
    block.masked(mask).set_field("c", -1.0)
    np.testing.assert_array_equal(np.asarray(block.fields["c"]) == -1.0, mask)
    with pytest.raises(ValueError, match="through a mask"):
        block.masked(mask).set_field("e", 1.0)
    assert list(block.fields) == ["c", "d"]


# ---- what makes one block of another


def test_cells():
    block = passage_block()
    before = block.cells
    with_fields(block)
    with pytest.raises(ValueError, match="take the view again"):
        _ = before.P
    assert_carried(block.cells)
    assert_carried(block.cells[1:, 2])
    block.set_field("c", 8.0)
    assert (block.cells.fields["c"] == 8.0).all()
    np.testing.assert_allclose(block.grad(block.fields["d"])[..., 0], 7e3, rtol=1e-3)
    with pytest.raises((ValueError, AttributeError)):
        block.cells.set_field("e", 1.0)


def _part(x_lim):
    block = passage_block()
    block.set_x(np.linspace(*x_lim, 5)[:, None, None])
    return block


def test_makers_of_blocks():
    block = with_fields()
    assert_carried(block.copy())
    assert_carried(copy.deepcopy(block))
    assert_carried(block.mean(axis=2))
    assert_carried(block.nanmean(axis=2))
    assert_carried(resample(block, 2.0), rtol=1e-5)
    for passage in repeat_pitchwise(block, 3):
        assert_carried(passage)
    assert_carried(UnstructuredBlock.from_structured(block[2]).nodes)
    empty = block.empty((3, 2))
    assert empty.nvar == block.nvar and list(empty.fields) == ["c", "d"]
    assert np.isnan(empty.fields["c"]).all()
    assert_carried(ember.average.streamtube(block[2], 0.2, 0.7), rtol=1e-5)


def test_files(tmp_path):
    for compress in (False, True):
        file = tmp_path / f"{compress}.emb"
        Grid([with_fields()]).write_emb(file, compress=compress)
        (block,) = Grid.read_emb(file)
        assert_carried(block)
        block.set_field("e", 1.0)
        assert list(block.fields) == ["c", "d", "e"]


def test_file_from_before_there_were_fields():
    file = pathlib.Path(__file__).parent / "data" / "block_0_10_2.emb.gz"
    (block,) = Grid.read_emb(file)
    assert not block.fields and block.cells.shape == (2, 3, 4)
    np.testing.assert_allclose(block[0].P, 1e5, rtol=1e-5)
    with_fields(block)
    assert_carried(block)
    assert_carried(block.patches[0].block_view)


@pytest.mark.parametrize("order", ["cd", "dc"])
def test_concatenate(order):
    one, two = with_fields(_part((0.0, 1.0))), with_fields(_part((1.0, 2.0)), order)
    got = concatenate(one, two)
    assert got.shape == (10, 5, 5)
    assert_carried(got)
    assert_carried(two, order)
    got.set_field("e", 1.0)


XR_CUTS = {"plane": [[0.9, 0.4], [1.1, 1.6]], "span": [[-0.1, 0.9], [2.1, 1.1]]}


def _pair(order):
    blocks = [with_fields(_part((0.0, 1.0))), with_fields(_part((1.0, 2.0)), order)]
    for b, i in zip(blocks, (-1, 0)):
        b.patches.append(PeriodicPatch(i=i))
        b.patches.append(PeriodicPatch(k=0))
        b.patches.append(PeriodicPatch(k=-1))
    return blocks


@pytest.mark.parametrize("order", ["cd", "dc"])
@pytest.mark.parametrize("name", XR_CUTS)
def test_cuts(name, order):
    """The cut crosses both blocks, whose fields may be in different orders."""
    xr = XR_CUTS[name]
    blocks = _pair(order)
    (cut,) = ember.cut.unstructured(blocks, xr)
    assert np.ptp(cut.nodes.x) > 0.1
    assert_carried(cut.nodes, rtol=1e-5)
    for b in ember.cut.structured_multiblock(blocks, xr):
        assert_carried(b, rtol=1e-5)
    if name == "plane":
        for untwist in (0, 2):
            cut = ember.cut.structured_traverse(blocks, xr, untwist=untwist)
            assert_carried(cut, rtol=1e-5)
        assert ember.average.mix_out(cut).P > 0.0


def test_different_fields_do_not_join():
    one, two = with_fields(_part((0.0, 1.0))), with_fields(_part((1.0, 2.0)), "c")
    xr = XR_CUTS["plane"]
    for join in (
        lambda: concatenate(one, two),
        lambda: ember.cut.unstructured([one, two], xr),
        lambda: ember.cut.structured_traverse([one, two], xr),
        lambda: ember.cut.structured_multiblock([one, two], xr),
    ):
        with pytest.raises(ValueError, match="different fields.*'d'"):
            join()
    # What the cut does not reach does not matter
    (cut,) = ember.cut.unstructured([one, two], [[0.3, 0.4], [0.4, 1.6]])
    assert_carried(cut.nodes, rtol=1e-5)


@pytest.mark.parametrize("factor", [1.0, 0.5, 2.0])
def test_interpolation(factor):
    src = with_fields()
    src.set_mu_turb(0.0)
    tgt = resample(passage_block(), factor)
    tgt.set_field("d", 0.0)
    tgt.set_field("own", 3.0)
    Grid([tgt]).interp_from_grid(Grid([src]))
    assert list(tgt.fields) == ["d", "own", "c"]
    np.testing.assert_allclose(tgt.fields["c"], value_c(tgt), rtol=1e-5)
    np.testing.assert_allclose(tgt.fields["d"], value_d(tgt), rtol=1e-5)
    assert (tgt.fields["own"] == 3.0).all()

    bare = resample(passage_block(), factor)
    Grid([bare]).interp_from_grid(Grid([src]), fields=False)
    assert not bare.fields
    arrays = [getattr(src, k) for k in ember.block_util.STATE]
    interp_from_arrays(bare, arrays)
    assert not bare.fields


# ---- patches


@pytest.mark.parametrize("name", patch_classes())
def test_patch_views_are_taken_again(name):
    """And what a patch holds of a march is left as it was."""
    patch = configured(name)
    block = patch.block
    before = {
        k: v
        for k, v in vars(patch).items()
        if k not in ("_block_view", "_block_view_offset_1")
    }
    with_fields(block)
    assert patch.block is block
    assert_carried(patch.block_view)
    assert np.shares_memory(patch.block_view._data, block._data)
    assert np.shares_memory(patch._block_view_offset_1._data, block._data)
    after = vars(patch)
    assert all(after[k] is v for k, v in before.items())
