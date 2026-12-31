"""Tests for structured traverse cuts (ember.cut.structured_traverse).

Module tested: ember.cut, ember._traverse, and the kernels of
_fortran/traverse.f90

Test cases:
- test_crossing_counts_match_numpy: kernel counts of sign changes per line
  along each axis, and the positive nodes, agree with numpy
- test_crossing_patch_matches_numpy: kernel interpolation to the nth crossing
  along each axis agrees with a numpy walk
- test_axis_crossing_matches_numpy: kernel crossing counts along each axis,
  positive nodes, and the data at each line's first crossing agree with
  numpy
- test_kernels_agree_on_the_side_of_nodes_on_a_cut: blocks with many nodes
  on an inclined cut to within round-off; axis_crossing, surface_cut and
  marching_cubes put every node on the side crossing_counts wrote
- test_polyline_arc_matches_numpy: kernel arc lengths agree with a direct
  projection, beyond both ends included
- test_a_ring_comes_back_on_the_blocks_own_lines: one block a pitch wide,
  shape (nj, nk), each node interpolated along an i-edge
- test_linear_fields_are_exact: an inclined cut reproduces fields linear in
  x, r and theta
- test_two_blocks_across_an_interface_make_one_sheet: matches the same
  annulus meshed as one block
- test_theta_leaning_more_than_a_pitch: closes round one pitch, theta rising
  along every row
- test_a_blade_is_refused: a passage less than a pitch wide does not close
- test_a_cut_that_misses_is_refused: no block crossed
- test_union_labels_match_connected_components: kernel groups agree with a
  breadth-first search, labelled by least member
- test_edge_topology_of_a_disc_and_an_annulus: Euler characteristic and
  boundary loops of two small meshes
- test_fill_hole_reproduces_a_linear_field: kernel slicing of sloped rows
  through triangles, every interior node hit
- test_fill_hole_with_leaning_sides_hits_every_node: a hole whose sides
  lean far across tall triangles, rows on lines of their vertices and the
  triangles whole pitches away; every interior node hit, a linear field
  reproduced
- test_fill_hole_of_random_leaning_holes_hits_every_node: random jittered
  triangulations, each triangle its own whole pitches away, rows on vertex
  lines, off them by round-off, sloped or steep, sides leaning either way,
  holes anywhere round the annulus and up to nearly a pitch wide; every
  interior node hit, periodic data reproduced to the triangles' accuracy
- test_a_hole_between_chains_is_filled: three blocks round the pitch, the
  middle one split streamwise and crossed part-way; its sides exact, fields
  linear in x and r reproduced
- test_the_seam_bounds_a_cut_with_no_clean_surface: two blocks one behind the
  other, the interface waving either side of the cut and the other way at the
  casing, so neither a line up the span nor the endwalls round the pitch are
  crossed cleanly; filled from the seam to its copy a pitch on
- test_a_cut_crossing_each_block_part_way_keeps_exact_nodes: the same pair,
  grid lines leaning round the annulus, every spanwise surface crossed
  cleanly in one block or the other; a field like a sine round the pitch
  comes back at every node to well within its amplitude
- test_a_surface_crossed_part_way_in_each_block_is_cut_alone: the pair with
  spanwise surfaces wobbling in r, so the one at the interface is crossed
  partly in each block and cut alone; linear fields reproduced
- test_a_block_crossed_only_along_its_span_lines_is_ragged: three blocks in
  series, the middle one's patch across its streamwise and pitch axes; the
  sheet comes from the spanwise rows, linear fields reproduced
- test_an_unsnapped_ragged_grid_is_refused: an interface out by much more
  than round-off leaves a gap, and the error points to Grid.snap_periodic
- test_multiblock_is_the_traverse_sheet_where_there_is_one: one block,
  node for node the traverse sheet
- test_multiblock_ends_on_the_faces_of_an_h_mesh_blade: a passage narrower
  than the pitch, refused by structured_traverse, cut into one block from
  one blade face round to the other; linear fields reproduced
- test_multiblock_runs_round_the_pitch_over_a_tip_gap: the rows over a blade
  stop at its faces, those above it in the tip gap run the whole pitch
- test_multiblock_ends_on_blade_faces_that_are_not_opposite: blade faces
  whose nodes on the cut do not coincide, told from the walls the sides
  lie on
- test_multiblock_returns_a_tip_gap_block_of_its_own: a tip block with fewer
  spanwise nodes than the passage comes back as a block of its own
- test_multiblock_fills_a_hole_beside_a_blade: blocks round part of the pitch,
  the middle one split and crossed part-way; one sheet from one blade face to
  the other, the hole filled
- test_multiblock_keeps_a_cavity_apart_from_a_filled_passage: the same round the
  whole pitch, with a cavity under the hub of fewer spanwise nodes; a block of
  each, both once round the pitch
- test_a_cut_part_way_through_split_spans_is_refused: four blocks, split across
  the span and along x; an inclined cut that crosses only one cleanly is refused
  by both cuts, not returned over that one's part of the span, and one that
  crosses two cleanly runs from hub to casing
- test_a_cut_that_leaves_the_grid_part_way_up: through a passage beside a blade,
  entering by the inlet between hub and casing; whole where it does so on a
  spanwise grid surface, and refused between two, where the exact rows stop short
- test_multiblock_cuts_the_blade_to_blade_surface: a cut at constant r
  through a passage with a blade comes back on the spanwise lines, the
  data interpolated along each to where it crosses
- test_multiblock_cuts_each_blade_row_alone: a cut at constant r through
  two rows of different blade counts comes back a block per row, inlet to
  outlet, each on its own spanwise lines and once round its own pitch
- test_untwist_slides_rows_into_straight_columns: grid lines twisted round
  the annulus, every column at one theta, at twice the density, the hub
  row's own nodes kept exactly
- test_untwist_keeps_periodic_linear_fields_exact: fields linear in x and r
  come through the interpolation along the rows exactly
- test_slide_rows_does_not_overshoot_a_step: the monotone cubic stays within
  the data either side of a jump
- test_a_cut_through_grid_nodes_is_exact: cuts on a grid plane, through
  nodes on a diagonal and on the block's first face, its lines leaning or
  not; linear fields reproduced
- test_a_cut_on_or_through_an_interface_is_exact: on the interface inside
  the middle block of three, and through its node on the hub, either way
  round; never cut again the other way
- test_a_cut_on_a_face_the_grid_ends_at: on the inlet, outlet, hub and
  casing faces, either way round; the face, its rows along the cut as
  given, the area vectors to the cut's left, the same as run the other way
- test_a_repeated_point_in_the_cut_changes_nothing: first, last or middle
  point given twice, the cut running up or down; both cuts as with it once
- test_a_cut_of_no_length_is_refused: every point the same
"""

import ember.fortran
import numpy as np
import pytest

import ember._traverse
import ember.cut
import ember.fluid
import ember.grid
from ember import util
from ember.block import Block
from ember.inlet import InletPatch
from ember.mixing import MixingPatch
from ember.outlet import OutletPatch
from ember.periodic import PeriodicPatch

NB = 12
PITCH = 2 * np.pi / NB


def _linear(x, r, t, ct=1.0):
    """Conserved fields linear in the coordinates, density positive; with
    `ct` zero they are the same a pitch on, as a periodic flow is."""
    return np.stack(
        [
            1.0 + 0.1 * x + 0.2 * r + 0.3 * ct * t,
            100.0 + 5.0 * x - 3.0 * r + 2.0 * ct * t,
            20.0 - x + 4.0 * r + ct * t,
            10.0 + 2.0 * x + r - 5.0 * ct * t,
            2.5e5 + 1e3 * x + 2e3 * r + 5e2 * ct * t,
        ],
        axis=-1,
    )


def _block(x_lim, t_lim, shape=(9, 6, 11), lean=0.0, ct=1.0, wobble=0.0):
    """An annular block, theta turning by `lean` pitches from hub to casing;
    with `wobble`, the spanwise surfaces between the endwalls move in r
    round the pitch by up to that fraction of the span, so they are not
    surfaces of revolution."""
    block = Block(shape=shape)
    block.set_Nb(NB)
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    xrt = util.linmesh3(x_lim, [0.5, 1.0], t_lim, shape)
    span = (xrt[..., 1] - 0.5) / 0.5
    xrt[..., 2] += lean * PITCH * span
    bump = np.sin(np.pi * span) * np.sin(2 * np.pi * xrt[..., 2] / PITCH)
    xrt[..., 1] += wobble * 0.5 * bump
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_conserved(_linear(*np.moveaxis(xrt, -1, 0), ct=ct))
    return block


def _faces(block, i=(), k=()):
    """Periodic patches on the given i and k faces: interfaces and the
    passage's periodic faces alike."""
    for f in i:
        block.patches.append(PeriodicPatch(i=f, j=(0, -1), k=(0, -1)))
    for f in k:
        block.patches.append(PeriodicPatch(i=(0, -1), j=(0, -1), k=f))
    return block


def _numpy_counts(pos):
    return [(np.diff(pos.astype(int), axis=ax) != 0).sum(axis=ax) for ax in range(3)]


def test_crossing_counts_match_numpy():
    rng = np.random.default_rng(1)
    a = np.asfortranarray(rng.standard_normal((7, 5, 6)), dtype=np.float32)
    shape = a.shape
    sgn = np.empty(shape, dtype=np.int8, order="F")
    cnt = [
        np.empty(s, dtype=np.int32, order="F")
        for s in ((shape[1], shape[2]), (shape[0], shape[2]), (shape[0], shape[1]))
    ]
    prev_j = np.empty(shape[0], dtype=np.int8)
    prev_k = np.empty(shape[:2], dtype=np.int8, order="F")
    n_pos = ember.fortran.crossing_counts(
        a, a, 1.0, 0.0, 0.0, sgn, *cnt, prev_j, prev_k
    )
    pos = a >= 0
    assert n_pos == pos.sum()
    np.testing.assert_array_equal(sgn, pos.astype(np.int8))
    for got, want in zip(cnt, _numpy_counts(pos)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("ax", [0, 1, 2])
def test_crossing_patch_matches_numpy(ax):
    rng = np.random.default_rng(2)
    shape = (6, 7, 5)
    # Two crossings on every line along ax: a bump in that coordinate
    s = np.linspace(-1.0, 1.0, shape[ax])
    s = s.reshape([-1 if n == ax else 1 for n in range(3)])
    a = np.asfortranarray(0.5 - s**2 + 0.05 * rng.random(shape), dtype=np.float32)
    data = np.asfortranarray(rng.random((*shape, 3)), dtype=np.float32)
    sgn = np.asfortranarray(a >= 0, dtype=np.int8)
    others = [n for n in range(3) if n != ax]
    n1, n2 = shape[others[0]], shape[others[1]]
    for nth in (1, 2):
        out = np.empty((n1, n2, 3), dtype=np.float32, order="F")
        edge = np.empty((n1, n2), dtype=np.int32, order="F")
        cnt = np.empty((n1, n2), dtype=np.int32, order="F")
        ember.fortran.crossing_patch(
            a, a, 1.0, 0.0, 0.0, sgn, data, ax + 1, nth, 0, 0, out, edge, cnt
        )
        A = np.moveaxis(a, ax, -1).astype(float)
        D = np.moveaxis(data, ax, -2).astype(float)
        want = np.empty((n1, n2, 3))
        for p in range(n1):
            for q in range(n2):
                e = np.nonzero(np.diff((A[p, q] >= 0).astype(int)))[0][nth - 1]
                lo, hi = (e, e + 1) if A[p, q, e] < 0 else (e + 1, e)
                f = A[p, q, lo] / (A[p, q, lo] - A[p, q, hi])
                want[p, q] = D[p, q, lo] + (D[p, q, hi] - D[p, q, lo]) * f
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("ax", [0, 1, 2])
def test_axis_crossing_matches_numpy(ax):
    rng = np.random.default_rng(3)
    shape = (6, 7, 5)
    a = np.asfortranarray(rng.standard_normal(shape), dtype=np.float32)
    data = np.asfortranarray(rng.random((*shape, 3)), dtype=np.float32)
    others = [n for n in range(3) if n != ax]
    n1, n2 = shape[others[0]], shape[others[1]]
    out = np.zeros((n1, n2, 3), dtype=np.float32, order="F")
    cnt = np.empty((n1, n2), dtype=np.int32, order="F")
    n_pos, n_min, n_max = ember.fortran.axis_crossing(
        a,
        a,
        1.0,
        0.0,
        0.0,
        data,
        ax + 1,
        out,
        cnt,
        np.empty_like(cnt),
        np.empty(shape[:2], dtype=np.int8, order="F"),
    )

    # Lines along ax, indexed by the other two axes in order
    d = np.moveaxis(a, ax, -1).astype(float)
    v = np.moveaxis(data, ax, -2).astype(float)
    pos = d >= 0
    change = pos[..., 1:] != pos[..., :-1]
    assert n_pos == pos.sum()
    np.testing.assert_array_equal(cnt, change.sum(axis=-1))
    assert (n_min, n_max) == (change.sum(axis=-1).min(), change.sum(axis=-1).max())
    for p, q in zip(*np.nonzero(change.any(axis=-1))):
        s = int(np.argmax(change[p, q]))
        lo, hi = (s, s + 1) if d[p, q, s] < 0 else (s + 1, s)
        f = d[p, q, lo] / (d[p, q, lo] - d[p, q, hi])
        want = v[p, q, lo] + (v[p, q, hi] - v[p, q, lo]) * f
        np.testing.assert_allclose(out[p, q], want, rtol=1e-5, atol=1e-6)


def _on_an_inclined_cut(rng, shape):
    """Fields x and r of a block, the coefficients of an inclined cut, and
    many of the block's nodes moved onto the cut in double precision: in
    single precision they lie on it to within round-off, either side."""
    ni, nj, _ = shape
    x = np.cumsum(rng.uniform(0.5, 1.5, shape), axis=0) / ni
    r = 1.0 + np.cumsum(rng.uniform(0.5, 1.5, shape), axis=1) / nj
    phi = rng.uniform(0.1, 1.4)
    na, nb = np.cos(phi), np.sin(phi)
    c0 = float(np.median(na * x + nb * r))
    on = rng.random(shape) < rng.uniform(0.2, 0.9)
    x[on] = (c0 - nb * r[on]) / na
    f32 = np.float32
    return (
        np.asfortranarray(x, dtype=f32),
        np.asfortranarray(r, dtype=f32),
        f32(na),
        f32(nb),
        f32(c0),
    )


@pytest.mark.parametrize("seed", range(24))
def test_kernels_agree_on_the_side_of_nodes_on_a_cut(seed):
    # Every kernel works out the distance itself, in its own loops, and the
    # pieces they make must still join: the side each puts a node on must be
    # the side crossing_counts wrote, for nodes on the cut to within
    # round-off too, however the compiler contracts or vectorises each loop
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(3, 12, 3))
    ni, nj, nk = shape
    a, b, na, nb, c0 = _on_an_inclined_cut(rng, shape)
    sgn, cnt, n_pos = ember._traverse._counts((a, b, (na, nb, c0)), shape)
    assert np.array_equal(cnt[0], np.abs(np.diff(sgn.astype(int), axis=0)).sum(0))
    data = np.asfortranarray(np.stack([a, b], axis=-1))

    for ax in range(3):
        n1, n2 = (shape[x] for x in range(3) if x != ax)
        out = np.zeros((n1, n2, 2), dtype=np.float32, order="F")
        c = np.zeros((n1, n2), dtype=np.int32, order="F")
        e = np.zeros((n1, n2), dtype=np.int32, order="F")
        prev = np.zeros((ni, nj), dtype=np.int8, order="F")
        got = ember.fortran.axis_crossing(
            a, b, na, nb, c0, data, ax + 1, out, c, e, prev
        )
        assert got[0] == n_pos
        np.testing.assert_array_equal(c, cnt[ax])

    for s_ax in range(3):
        n1, n2 = (shape[x] for x in range(3) if x != s_ax)
        for js in range(1, shape[s_ax] + 1):
            d2 = np.zeros((n1, n2), dtype=np.float32, order="F")
            eid = np.zeros((n1, n2, 2), dtype=np.int32, order="F")
            vert = np.zeros((2, (n1 - 1) * n2 + n1 * (n2 - 1)), np.float32, order="F")
            seg = np.zeros((2, 2 * (n1 - 1) * (n2 - 1)), np.int32, order="F")
            ember.fortran.surface_cut(
                a, b, na, nb, c0, data, s_ax + 1, js, d2, eid, vert, seg
            )
            np.testing.assert_array_equal(d2 >= 0, np.take(sgn, js - 1, s_ax) == 1)

    # The triangles marching cubes makes are those of crossing_counts' signs
    neg = (sgn == 0).astype(int)
    pattern = np.zeros((ni - 1, nj - 1, nk - 1), dtype=int)
    for v, (oi, oj, ok) in enumerate(ember.cut._VERT_IJK):
        pattern += neg[oi : oi + ni - 1, oj : oj + nj - 1, ok : ok + nk - 1] << v
    per_pattern = (ember.cut._TRITABLE >= 0).sum(axis=1) // 3
    cut = ember.cut._marching_cubes(data, a, b, (na, nb, c0))
    n_face = 0 if cut is None else len(cut[1])
    assert n_face == per_pattern[pattern].sum()


def test_polyline_arc_matches_numpy():
    xr = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    xq = np.array(
        [[-1.0, 0.5], [0.5, -0.2], [1.3, 1.0], [0.8, 3.0], [2.0, 0.2]],
        dtype=np.float32,
    )
    arc = np.empty(len(xq), dtype=np.float32)
    ember.fortran.polyline_arc(np.asfortranarray(xr), np.asfortranarray(xq), arc)
    np.testing.assert_allclose(arc, [-1.0, 0.5, 2.0, 4.0, 1.2], atol=1e-6)


def test_a_ring_comes_back_on_the_blocks_own_lines():
    block = _block([0.0, 1.0], [0.0, PITCH])
    _, nj, nk = block.shape
    x_cut = 0.37
    sheet = ember.cut.structured_traverse(
        block, [[x_cut, 0.4], [x_cut, 1.1]], untwist=0
    )

    assert sheet.shape == (nj, nk)
    x = np.asarray(block.x)[:, 0, 0]
    i0 = np.searchsorted(x, x_cut) - 1
    f = (x_cut - x[i0]) / (x[i0 + 1] - x[i0])
    data = np.asarray(block._data, dtype=float)
    want = data[i0] + (data[i0 + 1] - data[i0]) * f
    np.testing.assert_allclose(sheet._data, want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sheet.t[:, -1] - sheet.t[:, 0], PITCH, rtol=1e-5)


def test_linear_fields_are_exact():
    block = _block([0.0, 1.0], [0.0, PITCH], lean=0.3)
    sheet = ember.cut.structured_traverse(block, [[0.3, 0.4], [0.6, 1.1]], untwist=0)
    want = _linear(
        np.asarray(sheet.x, float),
        np.asarray(sheet.r, float),
        np.asarray(sheet.t, float),
    )
    np.testing.assert_allclose(sheet.conserved, want, rtol=2e-5)


def test_two_blocks_across_an_interface_make_one_sheet():
    shape = (9, 6, 13)
    whole = _block([0.0, 1.0], [0.0, PITCH], shape=shape, ct=0.0)
    split = 5 * PITCH / 12  # the node at k = 5
    lower = _block([0.0, 1.0], [0.0, split], shape=(9, 6, 6), ct=0.0)
    upper = _block([0.0, 1.0], [split, PITCH], shape=(9, 6, 8), ct=0.0)
    xr_cut = [[0.42, 0.4], [0.42, 1.1]]

    one = ember.cut.structured_traverse(whole, xr_cut, untwist=0)
    two = ember.cut.structured_traverse([upper, lower], xr_cut, untwist=0)

    assert two.shape == (6, 13)
    np.testing.assert_allclose(two.xrt, one.xrt, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(two.conserved, one.conserved, rtol=1e-5)


def test_theta_leaning_more_than_a_pitch():
    block = _block([0.0, 1.0], [0.0, PITCH], lean=1.5)
    sheet = ember.cut.structured_traverse(block, [[0.55, 0.4], [0.55, 1.1]])
    t = np.asarray(sheet.t, float)
    assert (np.diff(t, axis=1) > 0).all()
    np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
    r = np.asarray(sheet.r, float)
    assert (np.diff(r[:, 0]) > 0).all()


def test_a_blade_leaves_one_sheet_short_of_a_pitch():
    # One piece of fluid either side of what the grid leaves out is still one
    # structured sheet: it ends on the faces it leaves
    block = _block([0.0, 1.0], [0.0, 0.8 * PITCH])
    sheet = ember.cut.structured_traverse(block, [[0.5, 0.4], [0.5, 1.1]])
    t = np.asarray(sheet.t, float)
    np.testing.assert_allclose(t[:, -1] - t[:, 0], 0.8 * PITCH, rtol=1e-5)


def test_a_sheet_short_of_a_pitch_is_not_untwisted():
    block = _block([0.0, 1.0], [0.0, 0.8 * PITCH])
    with pytest.raises(ValueError, match="untwist=0"):
        ember.cut.structured_traverse(block, [[0.5, 0.4], [0.5, 1.1]], untwist=2)


def test_a_cut_that_misses_is_refused():
    block = _block([0.0, 1.0], [0.0, PITCH])
    with pytest.raises(ValueError, match="does not cross"):
        ember.cut.structured_traverse(block, [[2.0, 0.4], [2.0, 1.1]])


def test_union_labels_match_connected_components():
    a = np.array([0, 3, 5, 6, 2], dtype=np.int32)
    b = np.array([3, 1, 6, 4, 2], dtype=np.int32)
    n = 8
    label = np.empty(n, dtype=np.int32)
    parent = np.empty(n, dtype=np.int32)
    n_label = ember.fortran.union_labels(a, b, label, parent)
    # Groups {0, 1, 3}, {2}, {4, 5, 6}, {7}, numbered by least member
    np.testing.assert_array_equal(label, [0, 0, 1, 0, 2, 2, 2, 3])
    assert n_label == 4


def _topology(faces, nv):
    fm = np.asfortranarray(np.asarray(faces, dtype=np.int32).T)
    nf = fm.shape[1]
    out = [
        np.empty(nv + 1, np.int32),
        np.empty(3 * nf, np.int32),
        np.empty(3 * nf, np.int32),
        np.empty((2, nv), np.int32, order="F"),
        np.empty(nv, np.int32),
        np.empty(3 * nf, np.int32),
        np.empty(3 * nf + 1, np.int32),
    ]
    n_edge, _, n_loop, n_used, status = ember.fortran.edge_topology(
        fm, *out, nv, nf, 3 * nf
    )
    loops, start = out[5], out[6]
    return (
        n_used - n_edge + nf,
        [sorted(loops[start[q] - 1 : start[q + 1] - 1]) for q in range(n_loop)],
        status,
    )


def test_edge_topology_of_a_disc_and_an_annulus():
    # A square of two triangles: one loop round its four corners
    chi, loops, status = _topology([[0, 1, 2], [0, 2, 3]], 4)
    assert (chi, status) == (1, 0)
    assert loops == [[0, 1, 2, 3]]

    # A ring of four quads between an inner and an outer square
    quads = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    chi, loops, status = _topology(tris, 8)
    assert (chi, status) == (0, 0)
    assert sorted(loops) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def _fill_hole(z, t, faces, var, zl, tl, zr, tr, T):
    """Run the hole-filling kernel in single precision; return its output and
    the hits at each node."""
    n, m = T.shape
    out = np.zeros((n, m, var.shape[1]), dtype=np.float32, order="F")
    hits = np.zeros((n, m), dtype=np.int32, order="F")
    f32 = np.float32
    ember.fortran.fill_hole(
        np.asarray(z, dtype=f32),
        np.asarray(t, dtype=f32),
        np.asfortranarray(var, dtype=f32),
        np.asfortranarray(np.asarray(faces).T, dtype=np.int32),
        *(np.asarray(v, dtype=f32) for v in (zl, tl, zr, tr)),
        np.asfortranarray(T.T, dtype=f32),
        f32(1e-5),
        out,
        hits,
    )
    return out, hits


def _quads_to_faces(idx, flip=None):
    """Two triangles per quad of a grid of vertex indices, each quad split
    along its own diagonal if `flip` says so."""
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1)
    q = q.reshape(-1, 4)
    flip = np.zeros(len(q), dtype=bool) if flip is None else flip.ravel()
    a = np.where(flip[:, None], q[:, [0, 1, 3]], q[:, [0, 1, 2]])
    b = np.where(flip[:, None], q[:, [1, 2, 3]], q[:, [0, 2, 3]])
    return np.concatenate([a, b])


def test_fill_hole_reproduces_a_linear_field():
    # Triangles over the unit square in (zeta, theta), data linear in both
    nz, nt = 7, 9
    z, t = np.meshgrid(np.linspace(0, 1, nz), np.linspace(0, 1, nt), indexing="ij")
    faces = _quads_to_faces(np.arange(nz * nt).reshape(nz, nt))
    var = np.stack([1 + 2 * z.ravel() - t.ravel(), 3 * t.ravel()], axis=-1)

    # Sloped rows from the left side to the right, nodes clustered
    n, m = 6, 11
    zl = np.linspace(0.0, 1.0, n)
    zr = np.clip(zl + 0.05 * np.sin(np.pi * zl), 0, 1)
    tl, tr = np.full(n, 0.1), np.full(n, 0.9)
    u = np.linspace(0, 1, m) ** 1.5
    T = tl[:, None] + u[None] * (tr - tl)[:, None]
    out, hits = _fill_hole(z.ravel(), t.ravel(), faces, var, zl, tl, zr, tr, T)
    assert (hits[1:-1] > 0).all()
    Z = zl[:, None] + u[None] * (zr - zl)[:, None]
    want = np.stack([1 + 2 * Z - T, 3 * T], axis=-1)
    np.testing.assert_allclose(out[1:-1], want[1:-1], atol=1e-5)


def test_fill_hole_with_leaning_sides_hits_every_node():
    # Triangles four rows of the hole tall over one pitch, given three pitches
    # on, so the kernel must move them back. Every fourth row lies on a line
    # of their vertices, and the sides lean so far that a triangle right of
    # the hole at its centroid's row still reaches into it a row up
    nz, nt = 4, 41
    z, t = np.meshgrid(np.linspace(0, 1, nz), np.linspace(0, 1, nt), indexing="ij")
    faces = _quads_to_faces(np.arange(nz * nt).reshape(nz, nt))
    var = np.stack([1 + 2 * z.ravel() - t.ravel(), 3 * t.ravel()], axis=-1)

    n, m = 13, 21
    zl = zr = np.linspace(0.0, 1.0, n)
    tl = 0.05 + 0.4 * zl
    tr = tl + 0.45
    T = tl[:, None] + np.linspace(0, 1, m)[None] * (tr - tl)[:, None]
    out, hits = _fill_hole(z.ravel(), t.ravel() + 3, faces, var, zl, tl, zr, tr, T)
    assert (hits[1:-1] > 0).all(), np.argwhere(hits[1:-1] == 0) + [1, 0]
    want = np.stack([1 + 2 * zl[:, None] - T, 3 * T], axis=-1)
    np.testing.assert_allclose(out[1:-1], want[1:-1], atol=1e-5)


@pytest.mark.parametrize("seed", range(48))
def test_fill_hole_of_random_leaning_holes_hits_every_node(seed):
    # Triangles over one pitch with vertices jittered round the pitch on
    # level lines, diagonals either way, each triangle given whole pitches of
    # its own. Rows of the hole on those lines, off them by round-off, sloped
    # or steep; sides leaning either way; the hole anywhere round the
    # annulus, across the seam too, and up to nearly a pitch wide, as the
    # holes between two copies of the seam are. Every node is on some
    # triangle, so every node must be hit; the data are periodic, as a flow
    # is, so it does not matter which copy of a triangle hits it
    rng = np.random.default_rng(seed)
    nz, nt = rng.integers(2, 8), rng.integers(8, 30)
    zg = np.linspace(0.0, 1.0, nz)
    tg = np.linspace(0.0, 1.0, nt)
    t = np.tile(tg, (nz, 1))
    t[:, 1:-1] += rng.uniform(-0.3, 0.3, (nz, nt - 2)) / (nt - 1)
    z = np.repeat(zg[:, None], nt, axis=1)
    flip = rng.random((nz - 1, nt - 1)) < 0.5
    faces = _quads_to_faces(np.arange(nz * nt).reshape(nz, nt), flip)

    # A copy of the vertices for each triangle, moved its own whole pitches
    shift = rng.integers(-3, 4, len(faces))
    zv = z.ravel()[faces].ravel()
    t0 = t.ravel()[faces].ravel()
    tv = t0 + np.repeat(shift, 3)
    phase = 2 * np.pi * t0
    var = np.stack([1 + 2 * zv, np.sin(phase), np.cos(phase)], -1)
    tri = np.arange(3 * len(faces)).reshape(-1, 3)

    inner = rng.uniform(0.02, 0.98, rng.integers(3, 19))
    if nz > 2:
        on = rng.random(inner.size) < 0.4
        inner[on] = rng.choice(zg[1:-1], on.sum())
    zl = np.unique(np.concatenate([[0.0], inner, [1.0]]))
    slope = rng.choice([0.0, 1e-6, -1e-6, 0.01, 0.2, -0.2], zl.size)
    slope[[0, -1]] = 0.0
    zr = np.clip(zl + slope, 0.0, 1.0)
    if (np.diff(zr) <= 0).any():
        zr = zl.copy()
    lean = rng.uniform(-0.6, 0.6)
    width = rng.uniform(0.85, 0.999) if seed % 3 == 0 else rng.uniform(0.15, 0.5)
    tl = rng.uniform(-2.0, 3.0) - 0.5 * (width + lean) + lean * zl
    tr = tl + width
    m = rng.integers(5, 25)
    u = np.concatenate([[0.0], np.sort(rng.random(m - 2)), [1.0]])
    T = tl[:, None] + u[None] * (tr - tl)[:, None]

    out, hits = _fill_hole(zv, tv, tri, var, zl, tl, zr, tr, T)
    assert (hits[1:-1] > 0).all(), np.argwhere(hits[1:-1] == 0) + [1, 0]
    Z = zl[:, None] + u[None] * (zr - zl)[:, None]
    np.testing.assert_allclose(out[1:-1, :, 0], 1 + 2 * Z[1:-1], atol=1e-5)
    # Linear across each triangle, a sine is out by at most an eighth of its
    # second derivative times the square of the triangle's width in theta
    width_t = 1.6 / (nt - 1)
    bound = (2 * np.pi * width_t) ** 2 / 8 + 1e-5
    for q, f in ((1, np.sin), (2, np.cos)):
        assert np.abs(out[1:-1, :, q] - f(2 * np.pi * T[1:-1])).max() < bound


def _three_round_the_pitch():
    """Blocks A, B and C round the pitch, B split streamwise into two."""
    shape_ac, shape_b = (9, 6, 5), (5, 6, 4)
    third = PITCH / 3
    A = _faces(_block([0.0, 1.0], [0.0, third], shape_ac, ct=0.0), k=(0, -1))
    C = _faces(_block([0.0, 1.0], [2 * third, PITCH], shape_ac, ct=0.0), k=(0, -1))
    B1 = _faces(
        _block([0.0, 0.5], [third, 2 * third], shape_b, ct=0.0), i=(-1,), k=(0, -1)
    )
    B2 = _faces(
        _block([0.5, 1.0], [third, 2 * third], shape_b, ct=0.0), i=(0,), k=(0, -1)
    )
    return [A, B1, B2, C]


def test_a_hole_between_chains_is_filled():
    blocks = _three_round_the_pitch()
    sheet = ember.cut.structured_traverse(blocks, [[0.4, 0.4], [0.6, 1.1]], untwist=0)

    t = np.asarray(sheet.t, float)
    assert (np.diff(t, axis=1) > 0).all()
    np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
    want = _linear(np.asarray(sheet.x, float), np.asarray(sheet.r, float), t, ct=0.0)
    np.testing.assert_allclose(sheet.conserved, want, rtol=1e-4)

    # Columns from the clean blocks A and C are those of the same annulus
    # meshed as one block, whose nodes in theta coincide with theirs
    alone = ember.cut.structured_traverse(
        _block([0.0, 1.0], [0.0, PITCH], (9, 6, 13), ct=0.0),
        [[0.4, 0.4], [0.6, 1.1]],
        untwist=0,
    )
    k = t[0] / (PITCH / 12)
    exact = (np.abs(k - np.round(k)) < 1e-4) & ((np.round(k) <= 4) | (np.round(k) >= 8))
    assert exact.sum() == 10
    np.testing.assert_allclose(
        sheet._data[:, exact], alone._data[:, np.round(k[exact]).astype(int)], rtol=1e-5
    )


@pytest.mark.parametrize("lean", [0.0, 0.3])
@pytest.mark.parametrize("factor", [1, 2])
def test_the_seam_bounds_a_cut_with_no_clean_surface(factor, lean, monkeypatch):
    # The interface waves round the pitch, half a wave out at the casing from
    # the hub: every line up the span crosses from one block to the other, so
    # there is no exact patch, and both endwalls are crossed partly in each
    # block, so the rows round the pitch have nowhere to start
    blocks = []
    for x_lim, i in (([0.0, 0.5], (-1,)), ([0.5, 1.0], (0,))):
        block = _block(x_lim, [0.0, PITCH], (5, 6, 9), lean=lean, ct=0.0)
        x, r, t = (np.asarray(v, float) for v in (block.x, block.r, block.t))
        wave = np.sin(2 * np.pi * t / PITCH) * np.cos(np.pi * (r - 0.5) / 0.5)
        x += 0.05 * wave * (1.0 - np.abs(x - 0.5) / 0.5)
        blocks.append(_faces(_with(block, x=x), i=i, k=(0, -1)))

    seams = []
    seam = ember._traverse._seam
    monkeypatch.setattr(
        ember._traverse, "_seam", lambda *a: seams.append(seam(*a)) or seams[-1]
    )
    sheet = ember.cut.structured_traverse(blocks, [[0.49, 0.5], [0.51, 1.0]], factor)

    # Else another way of cutting made the sheet, and this tests nothing
    assert len(seams) == 1
    r, t = np.asarray(sheet.r, float), np.asarray(sheet.t, float)
    np.testing.assert_allclose(r[0], 0.5, rtol=1e-6)
    np.testing.assert_allclose(r[-1], 1.0, rtol=1e-6)
    assert (np.diff(t, axis=1) > 0).all()
    np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
    _assert_linear(sheet)


def test_a_cut_crossing_each_block_part_way_keeps_exact_nodes():
    # Two blocks one behind the other, grid lines leaning round the annulus,
    # crossed by an inclined cut: the front block near the hub, the back one
    # near the casing. Every spanwise surface is crossed cleanly round the
    # pitch in one block or the other, so every node can be interpolated
    # along a grid edge. The field varies like a sine round the pitch, which
    # interpolation across theta does not reproduce.
    amp = np.array([0.05, 2.0, 1.0, 1.0, 5e2])

    def wavy(x, r, t):
        wave = np.sin(4 * np.pi * t / PITCH)[..., None]
        return _linear(x, r, t, ct=0.0) + amp * wave

    blocks = []
    for x_lim, i in (([0.0, 0.5], (-1,)), ([0.5, 1.0], (0,))):
        block = _faces(
            _block(x_lim, [0.0, PITCH], (5, 6, 9), lean=0.3, ct=0.0), i=i, k=(0, -1)
        )
        block.set_conserved(
            wavy(*(np.asarray(v, float) for v in (block.x, block.r, block.t)))
        )
        blocks.append(block)

    sheet = ember.cut.structured_traverse(blocks, [[0.35, 0.4], [0.65, 1.1]], untwist=0)

    want = wavy(*(np.asarray(v, float) for v in (sheet.x, sheet.r, sheet.t)))
    err = np.abs(np.asarray(sheet.conserved, float) - want) / amp
    assert err.max() < 1e-3


def test_a_surface_crossed_part_way_in_each_block_is_cut_alone():
    # Spanwise surfaces that wobble in r round the pitch: where the cut meets
    # the interface, one surface is crossed partly in each block, so no ring
    # covers it and it is cut by marching squares. Fields linear in x and r
    # come through its row's interpolation round the pitch exactly.
    blocks = [
        _faces(
            _block(x_lim, [0.0, PITCH], (9, 11, 17), ct=0.0, wobble=0.08),
            i=i,
            k=(0, -1),
        )
        for x_lim, i in (([0.0, 0.5], (-1,)), ([0.5, 1.0], (0,)))
    ]
    sheet = ember.cut.structured_traverse(blocks, [[0.35, 0.4], [0.65, 1.1]], untwist=0)

    assert sheet.shape == (11, 17)
    t = np.asarray(sheet.t, float)
    assert (np.diff(t, axis=1) > 0).all()
    np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
    want = _linear(np.asarray(sheet.x, float), np.asarray(sheet.r, float), t, ct=0.0)
    np.testing.assert_allclose(sheet.conserved, want, rtol=1e-5)


def test_a_block_crossed_only_along_its_span_lines_is_ragged():
    # Three blocks one behind the other, the middle one short enough that
    # every line along its span crosses the cut once: a patch across its
    # streamwise and pitch axes, reaching neither endwall. It is built from
    # the spanwise rows with the blocks either side.
    x_lims = ([0.0, 0.4], [0.4, 0.6], [0.6, 1.0])
    faces = ((-1,), (0, -1), (0,))
    ni = (4, 3, 4)
    blocks = [
        _faces(_block(x, [0.0, PITCH], (n, 7, 9), lean=0.3, ct=0.0), i=f, k=(0, -1))
        for x, f, n in zip(x_lims, faces, ni)
    ]
    sheet = ember.cut.structured_traverse(blocks, [[0.3, 0.4], [0.7, 1.1]], untwist=0)

    assert sheet.shape == (7, 9)
    t = np.asarray(sheet.t, float)
    np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
    want = _linear(np.asarray(sheet.x, float), np.asarray(sheet.r, float), t, ct=0.0)
    np.testing.assert_allclose(sheet.conserved, want, rtol=1e-5)


def test_an_unsnapped_ragged_grid_is_refused():
    blocks = _three_round_the_pitch()
    # The interface between the two halves of B out by a tenth of a cell
    x = np.array(blocks[2].x, dtype=np.float64)
    x[0] += 0.05
    blocks[2].set_x(x)
    with pytest.raises(ValueError, match="snap_periodic"):
        ember.cut.structured_traverse(blocks, [[0.4, 0.4], [0.6, 1.1]])
    # Nor taken for a solid in the gap it leaves, and dropped
    with pytest.raises(ValueError, match="snap_periodic"):
        ember.cut.structured_multiblock(blocks, [[0.4, 0.4], [0.6, 1.1]])


def _with(block, x=None, r=None, t=None):
    """The block with new coordinates, its fields linear and periodic in them."""
    x = np.asarray(block.x, float) if x is None else x
    r = np.asarray(block.r, float) if r is None else r
    t = np.asarray(block.t, float) if t is None else t
    block.set_x(x)
    block.set_r(r)
    block.set_t(t)
    block.set_conserved(_linear(x, r, t, ct=0.0))
    return block


def _assert_linear(sheet):
    want = _linear(*(np.asarray(v, float) for v in (sheet.x, sheet.r, sheet.t)), ct=0.0)
    np.testing.assert_allclose(sheet.conserved, want, rtol=1e-5)


def test_multiblock_is_the_traverse_sheet_where_there_is_one():
    blocks = [
        _faces(_block(x_lim, [0.0, PITCH], (5, 6, 9), lean=0.3, ct=0.0), i=i, k=(0, -1))
        for x_lim, i in (([0.0, 0.5], (-1,)), ([0.5, 1.0], (0,)))
    ]
    xr_cut = [[0.35, 0.4], [0.65, 1.1]]
    sheet = ember.cut.structured_traverse(blocks, xr_cut, untwist=0)
    cut = ember.cut.structured_multiblock(blocks, xr_cut)

    assert len(cut) == 1
    np.testing.assert_array_equal(cut[0]._data, sheet._data)


def test_multiblock_ends_on_the_faces_of_an_h_mesh_blade():
    # A passage 0.8 of a pitch wide, walls on both k faces: the blade
    block = _block([0.0, 1.0], [0.0, 0.8 * PITCH], (5, 6, 9), ct=0.0)
    xr_cut = [[0.5, 0.4], [0.5, 1.1]]
    sheet = ember.cut.structured_traverse(block, xr_cut)
    cut = ember.cut.structured_multiblock(block, xr_cut)

    # One piece, so the traverse is that piece
    assert len(cut) == 1 and cut[0].shape == (6, 9)
    np.testing.assert_array_equal(sheet._data, cut[0]._data)
    t = np.asarray(cut[0].t, float)
    np.testing.assert_allclose(t[:, -1] - t[:, 0], 0.8 * PITCH, rtol=1e-5)
    _assert_linear(cut[0])


def test_multiblock_runs_round_the_pitch_over_a_tip_gap():
    # The blade spans j < 4; above it the k faces are periodic, the pitch whole
    block = _block([0.0, 1.0], [0.0, PITCH], (5, 6, 9), ct=0.0)
    t = np.asarray(block.t, float)
    j_tip = 4
    t[:, :j_tip] *= 0.8
    block = _with(block, t=t)
    for k in (0, -1):
        block.patches.append(PeriodicPatch(i=(0, -1), j=(j_tip, -1), k=k))
    cut = ember.cut.structured_multiblock(block, [[0.5, 0.4], [0.5, 1.1]])

    assert len(cut) == 1 and cut[0].shape == (6, 9)
    tc = np.asarray(cut[0].t, float)
    width = (tc[:, -1] - tc[:, 0]) / PITCH
    np.testing.assert_allclose(width[:j_tip], 0.8, rtol=1e-5)
    np.testing.assert_allclose(width[j_tip:], 1.0, rtol=1e-5)
    _assert_linear(cut[0])


def test_multiblock_ends_on_blade_faces_that_are_not_opposite():
    # The pressure face moved in r between the endwalls: where the cut meets
    # it, its nodes are not where the suction face's are, as either side of
    # a blade inside an O-grid, so the solid is told from the walls the two
    # sides lie on
    block = _block([0.0, 1.0], [0.0, 0.8 * PITCH], (5, 6, 9), ct=0.0)
    r = np.asarray(block.r, float)
    span = (r - 0.5) / 0.5
    r += 0.02 * np.sin(np.pi * span) * np.linspace(0.0, 1.0, block.shape[2])
    cut = ember.cut.structured_multiblock(_with(block, r=r), [[0.5, 0.4], [0.5, 1.1]])

    assert len(cut) == 1 and cut[0].shape == (6, 9)
    _assert_linear(cut[0])


def test_multiblock_returns_a_tip_gap_block_of_its_own():
    # The passage beside a blade spanning r < 0.9, and a tip block of two
    # spanwise nodes over the blade, matching the passage's k faces above it
    passage = _block([0.0, 1.0], [0.0, 0.8 * PITCH], (5, 6, 9), ct=0.0)
    tip = _block([0.0, 1.0], [0.8 * PITCH, PITCH], (5, 2, 4), ct=0.0)
    tip = _with(tip, r=0.9 + 0.1 * (np.asarray(tip.r, float) - 0.5) / 0.5)
    for k in (0, -1):
        passage.patches.append(PeriodicPatch(i=(0, -1), j=(4, -1), k=k))
        tip.patches.append(PeriodicPatch(i=(0, -1), j=(0, -1), k=k))
    xr_cut = [[0.5, 0.4], [0.5, 1.1]]
    # Two pieces cannot be one sheet
    with pytest.raises(ValueError, match="2 structured pieces"):
        ember.cut.structured_traverse([passage, tip], xr_cut)
    cut = ember.cut.structured_multiblock([passage, tip], xr_cut)

    assert sorted(b.shape for b in cut) == [(2, 4), (6, 9)]
    for b in cut:
        _assert_linear(b)


def test_multiblock_fills_a_hole_beside_a_blade():
    # Three blocks round 0.8 of the pitch, the blade across the rest of it:
    # the middle one is in two halves, each crossed part-way
    blocks = [
        _with(b, t=0.8 * np.asarray(b.t, float)) for b in _three_round_the_pitch()
    ]
    # Those of the blade's own faces are walls, not periodic
    for block, k in ((blocks[0], 0), (blocks[-1], -1)):
        block.patches.clear()
        _faces(block, k=(-1 - k,))
    cut = ember.cut.structured_multiblock(blocks, [[0.4, 0.4], [0.6, 1.1]])

    assert len(cut) == 1
    r, t = np.asarray(cut[0].r, float), np.asarray(cut[0].t, float)
    np.testing.assert_allclose((r[0], r[-1]), ([0.5] * r.shape[1], [1.0] * r.shape[1]))
    assert (np.diff(t, axis=1) > 0).all()
    # From one face of the blade, whichever pitch it is in, round to the other
    turns = t[:, 0] / PITCH
    np.testing.assert_allclose(turns, np.round(turns[0]), atol=1e-6)
    np.testing.assert_allclose(t[:, -1] - t[:, 0], 0.8 * PITCH, rtol=1e-5)
    _assert_linear(cut[0])


def test_multiblock_keeps_a_cavity_apart_from_a_filled_passage():
    # The passage closes round the pitch once its hole is filled. The cavity
    # under its hub is crossed cleanly, but its rows are not the passage's
    cavity = _faces(_block([0.0, 1.0], [0.0, PITCH], (5, 4, 9), ct=0.0), k=(0, -1))
    cavity = _with(cavity, r=0.3 + 0.2 * (np.asarray(cavity.r, float) - 0.5))
    blocks = [*_three_round_the_pitch(), cavity]
    cut = ember.cut.structured_multiblock(blocks, [[0.4, 0.2], [0.6, 1.1]])

    assert [b.shape[0] for b in cut] == [6, 4]
    for b, r_lim in zip(cut, ((0.5, 1.0), (0.3, 0.4))):
        r, t = np.asarray(b.r, float), np.asarray(b.t, float)
        np.testing.assert_allclose((r.min(), r.max()), r_lim, rtol=1e-6)
        assert (np.diff(t, axis=1) > 0).all()
        np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
        _assert_linear(b)


@pytest.mark.parametrize(
    "xr_cut", [[[0.35, 0.4], [0.65, 1.1]], [[0.2, 0.4], [0.8, 1.1]]]
)
def test_a_cut_part_way_through_split_spans_is_refused(xr_cut):
    blocks = []
    for x_lim, i in (([0.0, 0.5], -1), ([0.5, 1.0], 0)):
        for r0, j in ((0.5, -1), (0.75, 0)):
            block = _block(x_lim, [0.0, PITCH], (5, 4, 9), ct=0.0)
            block = _with(block, r=r0 + 0.5 * (np.asarray(block.r, float) - 0.5))
            _faces(block, i=(i,), k=(0, -1))
            block.patches.append(PeriodicPatch(i=(0, -1), j=j, k=(0, -1)))
            blocks.append(block)
    for cut in (ember.cut.structured_traverse, ember.cut.structured_multiblock):
        with pytest.raises(ValueError, match="leave part of it out"):
            cut(blocks, xr_cut)

    sheet = ember.cut.structured_traverse(blocks, [[0.25, 0.4], [0.25, 1.1]])
    assert sheet.shape == (7, 9)
    r = np.asarray(sheet.r, float)
    np.testing.assert_allclose((r.min(), r.max()), (0.5, 1.0), rtol=1e-6)
    _assert_linear(sheet)


@pytest.mark.parametrize("r_in, whole", [(0.6, True), (0.65, False)])
def test_a_cut_that_leaves_the_grid_part_way_up(r_in, whole):
    # Spanwise surfaces at every 0.1 in r: the lines along x that cross the cut
    # start at the first of them above where it comes in
    block = _block([0.0, 1.0], [0.0, 0.8 * PITCH], (9, 6, 9), ct=0.0)
    xr_cut = [[-0.05, r_in - 0.1], [0.5 * (1.1 - r_in), 1.1]]
    if whole:
        [sheet] = ember.cut.structured_multiblock(block, xr_cut)
        r = np.asarray(sheet.r, float)
        np.testing.assert_allclose((r.min(), r.max()), (r_in, 1.0), rtol=1e-6)
        _assert_linear(sheet)
    else:
        with pytest.raises(ValueError, match="leave part of it out"):
            ember.cut.structured_multiblock(block, xr_cut)


def _at_radius(block, r0):
    """The data where each line along j passes radius r0, r rising along it."""
    r = np.asarray(block.r, float)
    data = np.asarray(block._data, float)
    ni, _, nk = block.shape
    want = np.empty((ni, nk, data.shape[-1]))
    for i in range(ni):
        for k in range(nk):
            j = np.searchsorted(r[i, :, k], r0) - 1
            f = (r0 - r[i, j, k]) / (r[i, j + 1, k] - r[i, j, k])
            want[i, k] = data[i, j, k] + (data[i, j + 1, k] - data[i, j, k]) * f
    return want


def test_multiblock_cuts_the_blade_to_blade_surface():
    # Constant r along x, between two spanwise grid surfaces of a passage
    # with a blade: every spanwise line crosses once, so the cut is the
    # data interpolated to the cut along them. Open faces at either
    # end and periodic ones ahead of the blade leave the span the one axis
    # with walls at both ends, as in an H-mesh.
    block = _faces(_block([0.0, 1.0], [0.0, 0.8 * PITCH], (5, 6, 9), ct=0.0), i=(0, -1))
    for k in (0, -1):
        block.patches.append(PeriodicPatch(i=(0, 1), j=(0, -1), k=k))
    xr_cut = [[-0.5, 0.75], [1.5, 0.75]]
    cut = ember.cut.structured_multiblock(block, xr_cut)

    assert len(cut) == 1 and cut[0].shape == (5, 9)
    np.testing.assert_allclose(
        cut[0]._data, _at_radius(block, 0.75), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(np.asarray(cut[0].r, float), 0.75, rtol=1e-6)
    _assert_linear(cut[0])


def _two_rows():
    """Passages of two rows of different blade counts, a mixing plane between
    them, in a grid listing the outlet row first."""
    rows = []
    for x_lim, nb in (((0.0, 1.0), NB), ((1.0, 2.0), 2 * NB)):
        block = _block(x_lim, [0.0, 2 * np.pi / nb], (5, 6, 9), ct=0.0)
        block.set_Nb(nb)
        rows.append(_faces(block, k=(0, -1)))
    a, b = rows
    for block, patch in ((a, InletPatch(i=0)), (a, MixingPatch(i=-1))):
        block.patches.append(patch)
    for block, patch in ((b, MixingPatch(i=0)), (b, OutletPatch(i=-1))):
        block.patches.append(patch)
    grid = ember.grid.Grid([b, a])
    assert grid.n_row == 2
    return grid, a, b


def test_multiblock_cuts_each_blade_row_alone():
    # A cut at constant r through both rows is taken a row at a time, inlet
    # to outlet, each row's block on its own lines and once round its pitch
    grid, a, b = _two_rows()
    cut = ember.cut.structured_multiblock(grid, [[-0.5, 0.75], [2.5, 0.75]])

    assert len(cut) == 2
    for got, block in zip(cut, (a, b)):
        assert got.shape == (5, 9)
        np.testing.assert_allclose(
            got._data, _at_radius(block, 0.75), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(float(np.ptp(got.t)), block.pitch, rtol=1e-6)


def test_unstructured_cuts_each_blade_row_alone():
    # The same cut unstructured: one cut per row, inlet to outlet, each with
    # its own row's blade count and lying within that row
    grid, a, b = _two_rows()
    cut = ember.cut.unstructured(grid, [[-0.5, 0.75], [2.5, 0.75]])

    assert len(cut) == 2
    for got, block in zip(cut, (a, b)):
        assert got.nodes.Nb == block.Nb
        x = np.asarray(got.nodes.x, float)
        assert x.min() >= float(np.min(block.x)) - 1e-6
        assert x.max() <= float(np.max(block.x)) + 1e-6
        np.testing.assert_allclose(np.asarray(got.nodes.r, float), 0.75, rtol=1e-6)
    # A traverse within the second row cuts only that row
    [only] = ember.cut.unstructured(grid, [[1.5, 0.4], [1.5, 1.1]])
    assert only.nodes.Nb == b.Nb


def test_untwist_slides_rows_into_straight_columns():
    block = _block([0.0, 1.0], [0.0, PITCH], lean=1.5, ct=0.0)
    xr_cut = [[0.55, 0.4], [0.55, 1.1]]
    twisted = ember.cut.structured_traverse(block, xr_cut, untwist=0)
    flat = ember.cut.structured_traverse(block, xr_cut, untwist=2)

    nj, nk = twisted.shape
    assert flat.shape == (nj, 2 * (nk - 1) + 1)
    t = np.asarray(flat.t, float)
    np.testing.assert_allclose(t, np.broadcast_to(t[:1], t.shape), atol=1e-6)
    np.testing.assert_allclose(t[0, -1] - t[0, 0], PITCH, rtol=1e-6)
    assert (np.diff(t, axis=1) > 0).all()
    # The hub row does not move: its own nodes are every other column
    np.testing.assert_allclose(flat._data[0, ::2], twisted._data[0], rtol=1e-6)


def test_untwist_keeps_periodic_linear_fields_exact():
    block = _block([0.0, 1.0], [0.0, PITCH], lean=0.7, ct=0.0)
    sheet = ember.cut.structured_traverse(block, [[0.3, 0.4], [0.6, 1.1]], untwist=2)
    want = _linear(np.asarray(sheet.x, float), np.asarray(sheet.r, float), 0.0, ct=0.0)
    np.testing.assert_allclose(sheet.conserved, want, rtol=2e-5)


def test_slide_rows_does_not_overshoot_a_step():
    m = 9
    tn = np.linspace(0.0, 1.0, m, dtype=np.float32)[None]
    tn = np.asfortranarray(
        np.repeat(tn, 2, axis=0) + np.array([[0.0], [0.03]], np.float32)
    )
    step = np.where(np.arange(m) < 4, 1.0, 2.0).astype(np.float32)
    step[-1] = step[0]
    data = np.zeros((2, m, 2), dtype=np.float32, order="F")
    data[..., 0] = tn * 2 * np.pi
    data[..., 1] = step
    out = np.empty((2, 4 * (m - 1) + 1, 2), dtype=np.float32, order="F")
    ember.fortran.slide_rows(tn, data, 0.0, 2 * np.pi, 1, 4, out)
    assert out[..., 1].min() >= 1.0 - 1e-6
    assert out[..., 1].max() <= 2.0 + 1e-6


@pytest.mark.parametrize(
    "line",
    [
        [[0.5, 0.4], [0.5, 1.1]],
        [[0.5, 0.5], [0.5, 1.0]],
        [[0.25, 0.5], [0.75, 1.0]],
        [[0.375, 0.5], [0.5, 1.0]],
        [[0.0, 0.4], [0.0, 1.1]],
    ],
    ids=["i-plane", "i-plane-to-walls", "diagonal", "steep-diagonal", "first-face"],
)
@pytest.mark.parametrize("lean", [0.0, 1.3])
def test_a_cut_through_grid_nodes_is_exact(line, lean):
    # Every node on the cut is exactly on it, on neither side, and the
    # kernels must all put it on the same one: on a grid plane, through
    # nodes on a diagonal, and on the face the block starts at
    block = _block([0.0, 1.0], [0.0, PITCH], (9, 6, 13), lean=lean, ct=0.0)
    sheet = ember.cut.structured_traverse(block, line)
    assert sheet.shape == (6, 13)
    _assert_linear(sheet)


@pytest.mark.parametrize("down", [False, True], ids=["up", "down"])
@pytest.mark.parametrize(
    "line", [[[0.5, 0.4], [0.5, 1.1]], [[0.3, 0.5], [0.7, 1.0]]], ids=["on", "through"]
)
def test_a_cut_on_or_through_an_interface_is_exact(line, down, monkeypatch):
    # On the interface between the two halves of the middle block, and
    # through the node where it meets the hub, run either way: each node of
    # it once, from the block one side or the other, and never by the retry
    # that a cut on a face the grid ends at needs
    def no_retry(sheet):
        raise AssertionError("cut again the other way")

    monkeypatch.setattr(ember._traverse, "_rows_reversed", no_retry)
    line = np.array(line[::-1] if down else line)
    sheet = ember.cut.structured_traverse(_three_round_the_pitch(), line, untwist=0)
    assert sheet.shape == (6, 12)
    _assert_linear(sheet)


FACES = {
    "inlet": ([[0.0, 0.4], [0.0, 1.1]], (6, 13)),
    "outlet": ([[1.0, 0.4], [1.0, 1.1]], (6, 13)),
    "hub": ([[-0.1, 0.5], [1.1, 0.5]], (9, 13)),
    "casing": ([[-0.1, 1.0], [1.1, 1.0]], (9, 13)),
}
"""A cut on each face a block over x in [0, 1] and r in [0.5, 1] ends at,
and the shape of its sheet."""


@pytest.mark.parametrize("down", [False, True], ids=["one-way", "other-way"])
@pytest.mark.parametrize("face", FACES)
def test_a_cut_on_a_face_the_grid_ends_at(face, down):
    # Nodes on the cut count as positive, so one way round the rest of the
    # block is positive too and nothing changes sign: that way the cut is
    # run again the other way and turned back. Either way it is the face,
    # its rows running along the cut as given and its faces' area vectors
    # pointing to the cut's left, as any other cut's do
    line, shape = FACES[face]
    line = np.array(line[::-1] if down else line, dtype=float)
    block = _block([0.0, 1.0], [0.0, PITCH], (9, 6, 13), ct=0.0)
    sheet = ember.cut.structured_traverse(block, line)
    assert sheet.shape == shape
    _assert_linear(sheet)
    along = line[1] - line[0]
    xr = np.stack([np.asarray(sheet.x, float), np.asarray(sheet.r, float)], axis=-1)
    off = (xr - line[0]) @ np.array([along[1], -along[0]])
    np.testing.assert_allclose(off, 0.0, atol=1e-6)
    s = (xr - line[0]) @ along
    assert (np.diff(s, axis=0) > 0).all()
    assert (np.diff(np.asarray(sheet.t, float), axis=1) > 0).all()

    # The cut run the other way is the same sheet, its rows reversed
    back = ember.cut.structured_traverse(block, line[::-1])
    np.testing.assert_allclose(sheet._data, back._data[::-1], rtol=1e-6)

    [cut] = ember.cut.unstructured(block, line)
    [cut_back] = ember.cut.unstructured(block, line[::-1])
    dA = np.asarray(cut.dA, float).sum(axis=0)
    np.testing.assert_allclose(
        dA, -np.asarray(cut_back.dA, float).sum(axis=0), rtol=1e-5
    )
    left = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    np.testing.assert_allclose(dA[:2] / np.linalg.norm(dA), left, atol=1e-6)


@pytest.mark.parametrize("down", [False, True], ids=["up", "down"])
@pytest.mark.parametrize("where", ["first", "last", "middle"])
def test_a_repeated_point_in_the_cut_changes_nothing(where, down):
    # A point on top of the one before it leaves a segment of no length: at
    # an end there is then nothing to carry the cut on along, and the
    # triangles past that end all came out at the same arc length. The cut
    # runs either way, so each end of it is at the hub once
    line = np.array([[0.4, 0.4], [0.5, 0.75], [0.6, 1.1]])
    if down:
        line = line[::-1].copy()
    k = {"first": 0, "last": 2, "middle": 1}[where]
    doubled = np.insert(line, k, line[k], axis=0)
    blocks = _three_round_the_pitch()
    want = ember.cut.structured_traverse(blocks, line, untwist=0)
    got = ember.cut.structured_traverse(blocks, doubled, untwist=0)
    np.testing.assert_array_equal(got._data, want._data)

    [want] = ember.cut.unstructured(blocks, line)
    [got] = ember.cut.unstructured(blocks, doubled)
    np.testing.assert_array_equal(got.i_face, want.i_face)
    np.testing.assert_array_equal(got.nodes._data, want.nodes._data)


def test_a_cut_of_no_length_is_refused():
    block = _block([0.0, 1.0], [0.0, PITCH])
    with pytest.raises(ValueError, match="no length"):
        ember.cut.structured_traverse(block, [[0.5, 0.7], [0.5, 0.7]])
