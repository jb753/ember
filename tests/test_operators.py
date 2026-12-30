"""Tests for node/cell distribution operators (ember.fortran).

Module tested: ember.fortran

Test cases:
- test_node_to_cell: Node to cell distribution operations
"""

import ember.fortran
import numpy as np

f32 = np.float32


def test_node_to_cell():
    """Check averaging of nodal values to cell centers."""

    # Make an ijk grid
    ni = 97
    nj = 65
    nk = 73

    # Generate a grid of indices
    iv = np.linspace(0.0, ni - 1.0, ni)
    jv = np.linspace(0.0, nj - 1.0, nj)
    kv = np.linspace(0.0, nk - 1.0, nk)
    i, j, k = np.meshgrid(iv, jv, kv, indexing="ij")

    i = np.asfortranarray(np.expand_dims(i, -1), dtype=f32)
    j = np.asfortranarray(np.expand_dims(j, -1), dtype=f32)
    k = np.asfortranarray(np.expand_dims(k, -1), dtype=f32)

    # Uniform should stay uniform
    xn = np.ones_like(i)
    ni, nj, nk, nv = i.shape
    shape_cell = (ni - 1, nj - 1, nk - 1, nv)
    xc = np.zeros(shape_cell, order="F", dtype=f32)
    ember.fortran.node_to_cell(xn, xc)
    assert np.allclose(xn[:-1, :-1, :-1, :], xc)

    # Discrepancy should be exactly half for linear variation in each direction
    ic = np.zeros(shape_cell, order="F", dtype=f32)
    ember.fortran.node_to_cell(i, ic)
    assert np.allclose(ic - i[:-1, :-1, :-1, :], 0.5)

    jc = np.zeros(shape_cell, order="F", dtype=f32)
    ember.fortran.node_to_cell(j, jc)
    assert np.allclose(jc - j[:-1, :-1, :-1, :], 0.5)

    kc = np.zeros(shape_cell, order="F", dtype=f32)
    ember.fortran.node_to_cell(k, kc)
    assert np.allclose(kc - k[:-1, :-1, :-1, :], 0.5)


if __name__ == "__main__":
    test_node_to_cell()
