"""Tests for volumes of tetrahedra (ember.unstructured).

Module tested: ember.unstructured

Test cases:
- test_volume_matches_structured: splitting hexes keeps the volume, and the six sides
- test_cells_close: the areas of a cell sum to zero, but for vol/r in the radius
- test_dA_points_out_of_first_cell: faces are turned to point out of their first cell
- test_theta_invariant: areas and volumes do not depend on the origin of theta
- test_rows: the cells and the neighbours of each node are complete
- test_input_order_does_not_matter: nodes of cells and triangles may come in any order
- test_boundary: a patch is a surface that averages as the structured face does
- test_volume_refused_by_averages: integrals need a surface
- test_geometry_follows_nodes: changed coordinates change the areas and volumes
- test_copy_and_pickle: cells and patches survive, and a copy owns its nodes
- test_bad_mesh: each fault in a mesh raises an error that names it
- test_hexahedra_match_structured: volumes, areas, neighbours and averages
- test_quads_match_triangles: averages through a surface of either
- test_tri_area_theta_invariant: turning a surface leaves its areas alone
"""

import pickle

import numpy as np
import pytest

import ember.average
from ember.cases import build_duct_grid
from ember.unstructured import UnstructuredBlock


@pytest.fixture(scope="module")
def duct():
    return build_duct_grid(2025, cluster=True, nj=9, nk=9)[0]


@pytest.fixture
def tets(duct):
    return UnstructuredBlock.from_structured(duct)


@pytest.fixture
def hexes(duct):
    return UnstructuredBlock.from_structured(duct, split=False)


def _dA_out(tets):
    """Areas of the faces of each cell, out of the cell, shape (n_cell, 4, 3)."""
    i = tets.i_cell_face
    return -np.sign(i)[..., None] * tets.dA_nd.astype(float)[np.abs(i) - 1]


def test_volume_matches_structured(duct, tets):
    assert (tets.n_node, tets.n_cell) == (duct.size, 6 * 24 * 8 * 8)
    vol = tets.vol_nd.reshape(-1, 6).sum(axis=1)
    np.testing.assert_allclose(vol, duct.vol_nd.ravel(order="F"), rtol=1e-4)
    np.testing.assert_allclose(tets.vol.sum(), duct.vol.sum(), rtol=1e-6)
    for label, side in (("i0", duct[0]), ("j1", duct[:, -1]), ("k0", duct[:, :, 0])):
        area = ember.average.total_area(tets.boundary(label))
        area_structured = ember.average.total_area(side)
        np.testing.assert_allclose(np.abs(area), np.abs(area_structured), atol=1e-7)


def test_cells_close():
    err = []
    for n in (9, 17):
        grid = build_duct_grid(24 * (n - 1) ** 2 * 2, cluster=False, nj=n, nk=n)
        tets = UnstructuredBlock.from_structured(grid[0])
        total = _dA_out(tets).sum(axis=1)
        size = np.abs(tets.dA_nd).max()
        assert np.abs(total[:, [0, 2]]).max() < 1e-6 * size
        r = np.asarray(tets.nodes.r_nd)[tets.i_cell_node].mean(axis=1)
        err.append(np.abs(total[:, 1] / (tets.vol_nd / r) - 1.0).max())
    assert err[0] < 0.02
    assert err[1] < 0.6 * err[0]


def test_dA_points_out_of_first_cell(tets):
    xrt = tets.nodes._xrt_nd.astype(float)
    cell = xrt[tets.i_cell_node].mean(axis=1)
    face = xrt[tets.i_face].mean(axis=1)
    out = face - cell[tets.i_face_cell[:, 0]]
    out[:, 2] *= face[:, 1]
    assert (np.sum(out * tets.dA_nd, axis=1) > 0.0).all()
    on_boundary = tets.i_face_cell[:, 1] < 0
    # Boundary faces come last
    assert (np.diff(on_boundary.astype(int)) >= 0).all()


def test_theta_invariant(duct, tets):
    turned = duct.copy()
    turned.set_t(np.asarray(duct.t) + 1.0)
    turned = UnstructuredBlock.from_structured(turned)
    size = np.abs(tets.dA_nd).max()
    np.testing.assert_allclose(turned.dA_nd, tets.dA_nd, atol=1e-4 * size)
    np.testing.assert_allclose(turned.vol_nd, tets.vol_nd, rtol=1e-3)


def test_rows(tets):
    start, i_cell = tets.i_node_cell
    assert start[-1] == i_cell.size == 4 * tets.n_cell
    for node in (0, 700, tets.n_node - 1):
        cells = np.flatnonzero((tets.i_cell_node == node).any(axis=1))
        np.testing.assert_array_equal(i_cell[start[node] : start[node + 1]], cells)
        start_node, i_node = tets.i_node_node
        near = np.setdiff1d(tets.i_cell_node[cells], node)
        row = i_node[start_node[node] : start_node[node + 1]]
        np.testing.assert_array_equal(row, near)


def test_input_order_does_not_matter(tets):
    rng = np.random.default_rng(0)
    i_tet = rng.permuted(tets.i_cell_node, axis=1)
    patches = {
        label: rng.permuted(tets.i_face[faces], axis=1)
        for label, faces in tets.patch.items()
    }
    other = UnstructuredBlock.from_cells(tets.nodes, i_tet, patches)
    np.testing.assert_allclose(other.vol_nd, tets.vol_nd, rtol=1e-5)
    for label in patches:
        np.testing.assert_allclose(
            ember.average.total_area(other.boundary(label)),
            ember.average.total_area(tets.boundary(label)),
            atol=1e-8,
        )


def test_boundary(duct, tets):
    av = ember.average
    inlet, outlet = tets.boundary("i0"), tets.boundary("i1")
    assert inlet.n_cell == 0
    # Both face out of the domain, and the structured cuts downstream
    np.testing.assert_allclose(av.flow_mass(inlet), -av.flow_mass(duct[0]), rtol=1e-3)
    np.testing.assert_allclose(av.flow_mass(outlet), av.flow_mass(duct[-1]), rtol=1e-3)
    np.testing.assert_allclose(av.mix_out(outlet).P, av.mix_out(duct[-1]).P, rtol=1e-4)
    with pytest.raises(ValueError, match="surface"):
        inlet.boundary("i0")


def test_volume_refused_by_averages(tets):
    for func in (ember.average.flow_mass, ember.average.total_area):
        with pytest.raises(ValueError, match="boundary"):
            func(tets)


def test_geometry_follows_nodes(tets):
    vol, dA = tets.vol_nd, tets.dA_nd
    assert tets.vol_nd is vol
    tets.nodes.set_x(np.asarray(tets.nodes.x) * 2.0)
    np.testing.assert_allclose(tets.vol_nd, 2.0 * vol, rtol=1e-3)
    np.testing.assert_allclose(tets.dA_nd[:, 0], dA[:, 0], atol=1e-9)
    with pytest.raises(ValueError):
        tets.vol_nd[0] = 1.0


def test_copy_and_pickle(tets):
    for other in (tets.copy(), pickle.loads(pickle.dumps(tets))):
        np.testing.assert_array_equal(other.i_cell_node, tets.i_cell_node)
        np.testing.assert_array_equal(other.vol_nd, tets.vol_nd)
        assert list(other.patch) == list(tets.patch)
        assert not other.i_face_cell.flags.writeable
    other = tets.copy()
    other.nodes.set_x(np.asarray(other.nodes.x) * 2.0)
    assert other.vol_nd.sum() > 1.9 * tets.vol_nd.sum()


def test_bad_mesh(tets):
    nodes, i_tet = tets.nodes, tets.i_cell_node
    tris = {k: tets.i_face[v] for k, v in tets.patch.items()}

    def build(i_tet=i_tet, **change):
        return UnstructuredBlock.from_cells(nodes, i_tet, {**tris, **change})

    build()
    with pytest.raises(ValueError, match="more than two cells"):
        build(np.concatenate([i_tet, i_tet[:1], i_tet[:1]]))
    flat = i_tet.copy()
    flat[0, 0] = flat[0, 1]
    with pytest.raises(ValueError, match="shared by more|tetrahedron|no patch"):
        build(flat)
    with pytest.raises(ValueError, match="no patch"):
        build(i0=tris["i0"][1:])
    with pytest.raises(ValueError, match="more than one patch"):
        build(i0=np.concatenate([tris["i0"], tris["i1"][:1]]))
    with pytest.raises(ValueError, match="not faces on the boundary"):
        build(i0=np.concatenate([tris["i0"], tets.i_face[:1]]))
    with pytest.raises(ValueError, match=r"lie in"):
        build(i_tet + 1)
    with pytest.raises(ValueError, match="shape"):
        build(i_tet[:, :3])

    # A node no cell uses, and a cell with no volume
    from ember.unstructured import _nodes_like

    more = _nodes_like(nodes, tets.n_node + 1)
    more._data[:-1] = nodes._data
    more._data[-1] = nodes._data[-1]
    with pytest.raises(ValueError, match="belong to no cell"):
        UnstructuredBlock.from_cells(more, i_tet, tris)
    squashed = nodes.copy()
    squashed.set_x(np.zeros(nodes.shape))
    with pytest.raises(ValueError, match="no volume"):
        UnstructuredBlock.from_cells(squashed, i_tet, tris)

    # Faults that only the faces themselves can have
    args = (nodes, tets.i_face, tets.i_face_cell)
    with pytest.raises(ValueError, match="before the boundary"):
        UnstructuredBlock(nodes, tets.i_face[::-1], tets.i_face_cell[::-1])
    with pytest.raises(ValueError, match="exactly 4 faces"):
        UnstructuredBlock(nodes, tets.i_face[:-1], tets.i_face_cell[:-1])
    with pytest.raises(ValueError, match="not on the boundary"):
        UnstructuredBlock(*args, {"a": [0]})
    with pytest.raises(ValueError, match="Only a volume"):
        UnstructuredBlock(nodes, tets.i_face, patch={"a": [0]})


def test_hexahedra_match_structured(duct, hexes):
    assert (hexes.n_cell, hexes.i_face.shape[1]) == (24 * 8 * 8, 4)
    np.testing.assert_allclose(hexes.vol_nd, duct.vol_nd.ravel(order="F"), rtol=1e-5)
    av = ember.average
    for label, side in (("i1", duct[-1]), ("j1", duct[:, -1]), ("k1", duct[:, :, -1])):
        cut = hexes.boundary(label)
        area, want = av.total_area(cut), av.total_area(side)
        np.testing.assert_allclose(np.abs(area), np.abs(want), rtol=1e-5, atol=1e-8)
    outlet = hexes.boundary("i1")
    np.testing.assert_allclose(av.flow_mass(outlet), av.flow_mass(duct[-1]), rtol=1e-5)

    # Edges, and not the diagonals of faces
    start, i_node = hexes.i_node_node
    node = 12 + 25 * (4 + 9 * 4)
    near = [node + step for step in (-225, -25, -1, 1, 25, 225)]
    np.testing.assert_array_equal(i_node[start[node] : start[node + 1]], near)

    # The nodes of a cell in another place round it
    corners = duct.size
    i_cell = np.arange(corners).reshape(duct.shape, order="F")
    ring = ((1, 0), (1, 1), (0, 1), (0, 0))
    i_cell = np.stack(
        [i_cell[a : a + 24, b : b + 8, c : c + 8] for c in (1, 0) for a, b in ring], -1
    ).reshape(-1, 8)
    patches = {k: hexes.i_face[v] for k, v in hexes.patch.items()}
    other = UnstructuredBlock.from_cells(hexes.nodes, i_cell, patches)
    np.testing.assert_allclose(other.vol_nd.sum(), hexes.vol_nd.sum(), rtol=1e-6)


def test_quads_match_triangles(duct):
    cut = duct[10]
    quads = UnstructuredBlock.from_structured(cut, split=False)
    tris = UnstructuredBlock.from_structured(cut)
    assert 2 * quads.n_face == tris.n_face
    av = ember.average
    np.testing.assert_allclose(quads.dA, av._get_dA(cut).reshape(-1, 3), rtol=1e-5)
    for func in (av.flow_mass, av.total_area):
        np.testing.assert_allclose(func(quads), func(tris), rtol=1e-3, atol=1e-7)


def test_tri_area_theta_invariant(duct):
    side = UnstructuredBlock.from_structured(duct).boundary("j0")
    nodes = side.nodes
    # Lean the surface so that it has area in every direction
    nodes.set_r(np.asarray(nodes.r) + 0.3 * np.asarray(nodes.x))
    dA = side.dA
    assert (np.abs(dA[:, :2]).max(axis=0) > 0.0).all()
    nodes.set_t(np.asarray(nodes.t) + 1.0)
    np.testing.assert_allclose(side.dA, dA, atol=1e-4 * np.abs(dA).max())
