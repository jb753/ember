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
- test_a_hole_between_chains_is_filled: three blocks round the pitch, the
  middle one split streamwise and crossed part-way; its sides exact, fields
  linear in x and r reproduced
- test_the_seam_bounds_a_cut_with_no_clean_block: two blocks one behind the
  other, crossed part-way by an inclined cut; closes round one pitch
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
"""

import numpy as np
import pytest

import ember.cut
import ember.fluid
import ember.fortran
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
    ni, nj, nk = block.shape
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


def test_fill_hole_reproduces_a_linear_field():
    # Triangles over the unit square in (zeta, theta), data linear in both
    nz, nt = 7, 9
    z, t = np.meshgrid(np.linspace(0, 1, nz), np.linspace(0, 1, nt), indexing="ij")
    idx = np.arange(nz * nt).reshape(nz, nt)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1)
    q = q.reshape(-1, 4)
    faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    var = np.stack([1 + 2 * z.ravel() - t.ravel(), 3 * t.ravel()], axis=-1)

    # Sloped rows from the left side to the right, nodes clustered
    n, m = 6, 11
    zl = np.linspace(0.0, 1.0, n)
    zr = np.clip(zl + 0.05 * np.sin(np.pi * zl), 0, 1)
    tl, tr = np.full(n, 0.1), np.full(n, 0.9)
    u = np.linspace(0, 1, m) ** 1.5
    T = tl[:, None] + u[None] * (tr - tl)[:, None]
    out = np.zeros((n, m, 2), dtype=np.float32, order="F")
    hits = np.zeros((n, m), dtype=np.int32, order="F")
    f32 = np.float32
    ember.fortran.fill_hole(
        z.ravel().astype(f32),
        t.ravel().astype(f32),
        np.asfortranarray(var, dtype=f32),
        np.asfortranarray(faces.T, dtype=np.int32),
        *(v.astype(f32) for v in (zl, tl, zr, tr)),
        np.asfortranarray(T.T, dtype=f32),
        f32(1e-5),
        out,
        hits,
    )
    assert (hits[1:-1] > 0).all()
    Z = zl[:, None] + u[None] * (zr - zl)[:, None]
    want = np.stack([1 + 2 * Z - T, 3 * T], axis=-1)
    np.testing.assert_allclose(out[1:-1], want[1:-1], atol=1e-5)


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


def test_the_seam_bounds_a_cut_with_no_clean_block():
    front = _faces(
        _block([0.0, 0.5], [0.0, PITCH], (5, 6, 9), ct=0.0), i=(-1,), k=(0, -1)
    )
    back = _faces(
        _block([0.5, 1.0], [0.0, PITCH], (5, 6, 9), ct=0.0), i=(0,), k=(0, -1)
    )
    sheet = ember.cut.structured_traverse([front, back], [[0.35, 0.4], [0.65, 1.1]])

    t = np.asarray(sheet.t, float)
    assert (np.diff(t, axis=1) > 0).all()
    np.testing.assert_allclose(t[:, -1] - t[:, 0], PITCH, rtol=1e-5)
    want = _linear(np.asarray(sheet.x, float), np.asarray(sheet.r, float), t, ct=0.0)
    np.testing.assert_allclose(sheet.conserved, want, rtol=1e-4)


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
