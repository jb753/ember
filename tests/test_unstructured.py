"""Tests for unstructured surface blocks (ember.unstructured).

Module tested: ember.unstructured

Test cases:
- test_constructor_validates: node block, face dtype, shape and index range are checked
- test_faces_read_only_copy: faces are stored as a locked int32 copy
- test_nodes_held_by_reference: the nodes are shared, and cannot be replaced
- test_dA_follows_face_order: reversing the faces reverses the area vectors
- test_concatenate_raises: block concatenation rejects unstructured blocks
- test_mix_out_carries_metadata: the result is a Block with the cut's metadata
- test_copy_and_pickle_keep_faces: faces survive copy and pickle, copy owns its nodes
- test_shared_nodes: triangulating a structured cut stores each node once
- test_matches_structured: integrals and averages agree with the structured cut
- test_quads_match_triangles: averages through a surface of either
- test_area_theta_invariant: turning a surface leaves its areas alone
"""

import pickle

import numpy as np
import pytest

import ember.average
import ember.block_util
import ember.cut
import ember.fluid
from ember import util
from ember.block import Block
from ember.cases import build_duct_grid
from ember.unstructured import UnstructuredBlock


@pytest.fixture
def cut():
    """A 2D structured cut with nonuniform flow."""
    shape = (5, 6)
    xrt = util.linmesh3([0.0, 0.0], [0.8, 1.2], [0.0, 0.3], (1, *shape))[0]
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    r = xrt[..., 1]
    block.set_P_T(1e5 + 1e3 * r, 300.0 + 10.0 * r)
    block.set_Vxrt(np.stack([100.0 + 20.0 * r, 0.0 * r, 30.0 * r], axis=-1))
    block.set_Nb(12)
    return block


@pytest.fixture
def tri(cut):
    return UnstructuredBlock.from_structured(cut)


def test_constructor_validates():
    nodes = Block((4,))
    with pytest.raises(TypeError, match="one-dimensional"):
        UnstructuredBlock(Block((2, 2)), [[0, 1, 2]])
    with pytest.raises(TypeError, match="one-dimensional"):
        UnstructuredBlock(np.zeros(4), [[0, 1, 2]])
    with pytest.raises(TypeError, match="integer"):
        UnstructuredBlock(nodes, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="shape"):
        UnstructuredBlock(nodes, np.zeros((2, 5), dtype=int))
    with pytest.raises(ValueError, match="lie in"):
        UnstructuredBlock(nodes, [[0, 1, 4]])
    with pytest.raises(ValueError, match="lie in"):
        UnstructuredBlock(nodes, [[0, -1, 2]])
    u = UnstructuredBlock(nodes, [[0, 1, 2], [1, 2, 3]])
    assert u.n_face == 2
    assert u.n_node == 4


def test_faces_read_only_copy():
    i_face = np.array([[0, 1, 2]], dtype=np.int64)
    u = UnstructuredBlock(Block((3,)), i_face)
    i_face[0, 0] = 2
    assert u.i_face[0, 0] == 0
    assert u.i_face.dtype == np.int32
    with pytest.raises(ValueError):
        u.i_face[0, 0] = 1


def test_nodes_held_by_reference(tri):
    nodes = tri.nodes
    dA = tri.dA.copy()
    nodes.set_r(np.asarray(nodes.r) * 2.0)
    assert tri.nodes is nodes
    assert not np.allclose(tri.dA, dA)
    with pytest.raises(AttributeError):
        tri.nodes = Block((3,))


def test_dA_follows_face_order(tri):
    rev = UnstructuredBlock(tri.nodes, tri.i_face[:, ::-1])
    np.testing.assert_allclose(rev.dA, -tri.dA)


def test_concatenate_raises(tri):
    with pytest.raises(TypeError, match="UnstructuredBlock"):
        ember.block_util.concatenate(tri, tri)


def test_mix_out_carries_metadata(tri):
    tri.nodes.set_Omega(10.0)
    tri.nodes.set_label("cut")
    out = ember.average.mix_out(tri)
    assert type(out) is Block
    assert out.fluid is tri.nodes.fluid
    assert (out.L_ref, out.Omega, out.Nb, out.label) == (
        tri.nodes.L_ref,
        tri.nodes.Omega,
        tri.nodes.Nb,
        "cut",
    )
    assert len(out.patches) == 0


def test_copy_and_pickle_keep_faces(tri):
    for other in (tri.copy(), pickle.loads(pickle.dumps(tri))):
        assert isinstance(other, UnstructuredBlock)
        np.testing.assert_array_equal(other.i_face, tri.i_face)
        assert not other.i_face.flags.writeable
        np.testing.assert_allclose(other.dA, tri.dA)
    other = tri.copy()
    assert other.nodes is not tri.nodes
    other.nodes.set_r(np.asarray(other.nodes.r) * 2.0)
    assert not np.allclose(other.dA, tri.dA)


def test_shared_nodes(cut, tri):
    ni, nj = cut.shape
    assert tri.n_node == ni * nj
    assert tri.n_face == 2 * (ni - 1) * (nj - 1)
    # Node (i, j) is node i + ni * j of the unstructured block
    np.testing.assert_allclose(tri.nodes.P, np.asarray(cut.P).ravel(order="F"))
    # Every node is used
    assert np.unique(tri.i_face).size == tri.n_node


def test_matches_structured(cut, tri):
    av = ember.average
    np.testing.assert_allclose(av.total_area(tri), av.total_area(cut), rtol=1e-6)
    np.testing.assert_allclose(av.flow_mass(tri), av.flow_mass(cut), rtol=1e-3)
    np.testing.assert_allclose(
        av.mass_average(tri.nodes.s, tri), av.mass_average(cut.s, cut), rtol=1e-3
    )
    np.testing.assert_allclose(
        av.area_average(tri.nodes.P, tri), av.area_average(cut.P, cut), rtol=1e-4
    )
    np.testing.assert_allclose(av.mix_out(tri).P, av.mix_out(cut).P, rtol=1e-4)


@pytest.fixture(scope="module")
def duct():
    return build_duct_grid(2025, cluster=True, nj=9, nk=9)[0]


def test_quads_match_triangles(duct):
    cut = duct[10]
    quads = UnstructuredBlock.from_structured(cut, split=False)
    tris = UnstructuredBlock.from_structured(cut)
    assert 2 * quads.n_face == tris.n_face
    av = ember.average
    np.testing.assert_allclose(quads.dA, av._get_dA(cut).reshape(-1, 3), rtol=1e-5)
    for func in (av.flow_mass, av.total_area):
        np.testing.assert_allclose(func(quads), func(tris), rtol=1e-3, atol=1e-7)


@pytest.mark.parametrize("split", [True, False])
def test_area_theta_invariant(duct, split):
    side = UnstructuredBlock.from_structured(duct[:, 0, :], split=split)
    nodes = side.nodes
    # Lean the surface so that it has area in every direction
    nodes.set_r(np.asarray(nodes.r) + 0.3 * np.asarray(nodes.x))
    dA = side.dA
    assert (np.abs(dA[:, :2]).max(axis=0) > 0.0).all()
    nodes.set_t(np.asarray(nodes.t) + 1.0)
    np.testing.assert_allclose(side.dA, dA, atol=1e-4 * np.abs(dA).max())
