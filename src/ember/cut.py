"""Marching cubes algorithm and 3D structured grid cutting utilities.

This module implements the marching cubes algorithm for extracting isosurfaces from 3D
structured grids, along with utilities for creating both structured meridional cuts and
unstructured triangulated cuts, returned as
:class:`~ember.unstructured.UnstructuredBlock`. The marching cubes implementation uses a precomputed lookup
table (TRITABLE) to determine how to triangulate the cell edges an isosurface intersects.
Key functionality includes extracting
unstructured triangular cuts using signed distance fields, creating structured 2D meridional
slices by interpolating along grid lines, and converting between structured quad meshes and
unstructured triangle meshes. The module supports both direct marching cubes output and
subsequent interpolation of unstructured data back onto structured grids for easier analysis.

Cuts along grid surfaces by index
---------------------------------

The functions here extract cuts along an arbitrary meridional curve. To take a
cut along a grid surface of constant index, none of them are needed: a
:class:`~ember.block.Block` supports numpy-style indexing, so ``block[i]`` or
``block[:, j]`` returns a lower-dimensional structured cut that shares the
parent's data as a zero-copy view. See the indexing section of
:mod:`ember.block` for the full rules.
"""

import numpy as np
from pykdtree.kdtree import KDTree

import ember._traverse
import ember.fortran
import ember.grid
from ember import util
from ember.block import Block
from ember.unstructured import _like

_TRITABLE = np.array(
    [
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1],
        [3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1],
        [3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1],
        [3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1],
        [9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1],
        [9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
        [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1],
        [8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1],
        [9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
        [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1],
        [3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1],
        [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1],
        [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1],
        [4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
        [5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1],
        [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1],
        [9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
        [0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
        [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1],
        [10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1],
        [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1],
        [5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1],
        [9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1],
        [1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1],
        [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1],
        [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1],
        [2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1],
        [7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1],
        [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1],
        [11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1],
        [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1],
        [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1],
        [11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
        [1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1],
        [9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1],
        [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1],
        [2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
        [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1],
        [6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1],
        [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1],
        [6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1],
        [5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1],
        [1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
        [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1],
        [6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1],
        [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1],
        [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1],
        [3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
        [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1],
        [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1],
        [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1],
        [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1],
        [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1],
        [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1],
        [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1],
        [10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1],
        [10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1],
        [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1],
        [1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1],
        [0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1],
        [10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1],
        [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1],
        [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1],
        [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1],
        [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1],
        [3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1],
        [6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1],
        [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1],
        [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1],
        [10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1],
        [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1],
        [7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1],
        [7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1],
        [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1],
        [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1],
        [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1],
        [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1],
        [0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1],
        [7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
        [10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
        [2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
        [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1],
        [7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1],
        [2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1],
        [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1],
        [10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1],
        [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1],
        [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1],
        [7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1],
        [6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1],
        [8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1],
        [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1],
        [6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1],
        [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1],
        [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1],
        [8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1],
        [0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1],
        [1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1],
        [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1],
        [10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1],
        [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1],
        [10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
        [5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
        [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1],
        [9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
        [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1],
        [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1],
        [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1],
        [7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1],
        [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1],
        [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1],
        [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1],
        [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1],
        [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1],
        [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1],
        [6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1],
        [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1],
        [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1],
        [6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1],
        [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1],
        [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1],
        [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1],
        [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1],
        [9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1],
        [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1],
        [1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1],
        [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1],
        [0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1],
        [5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1],
        [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1],
        [11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1],
        [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1],
        [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1],
        [2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1],
        [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1],
        [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1],
        [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1],
        [1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1],
        [9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1],
        [9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1],
        [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1],
        [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1],
        [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1],
        [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1],
        [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1],
        [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1],
        [9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1],
        [5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1],
        [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1],
        [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1],
        [8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1],
        [0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1],
        [9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1],
        [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1],
        [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1],
        [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1],
        [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1],
        [11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1],
        [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1],
        [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1],
        [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1],
        [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1],
        [1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1],
        [4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1],
        [3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1],
        [0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1],
        [9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1],
        [1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    dtype=int,
)


def _vijk(shape, v):
    """Get (ni-1,nj-1, nk-1) indexing vectors that will extract vertex number v
    from a 3D matrix of size (ni, nj, nk)."""
    ni, nj, nk = shape
    if v == 0:
        return slice(0, ni - 1), slice(0, nj - 1), slice(0, nk - 1)
    elif v == 1:
        return slice(1, ni), slice(0, nj - 1), slice(0, nk - 1)
    elif v == 2:
        return slice(1, ni), slice(1, nj), slice(0, nk - 1)
    elif v == 3:
        return slice(0, ni - 1), slice(1, nj), slice(0, nk - 1)
    elif v == 4:
        return slice(0, ni - 1), slice(0, nj - 1), slice(1, nk)
    elif v == 5:
        return slice(1, ni), slice(0, nj - 1), slice(1, nk)
    elif v == 6:
        return slice(1, ni), slice(1, nj), slice(1, nk)
    elif v == 7:
        return slice(0, ni - 1), slice(1, nj), slice(1, nk)


def _eijk(i, j, k, e):
    """Get 2 (i,j,k) indexing vectors that will extract the start and end
    points of edge e for cell i, j, k of a 3D matrix."""
    if e == 0:
        return (i, j, k), (i + 1, j, k)
    elif e == 1:
        return (i + 1, j, k), (i + 1, j + 1, k)
    elif e == 2:
        return (i + 1, j + 1, k), (i, j + 1, k)
    elif e == 3:
        return (i, j + 1, k), (i, j, k)
    elif e == 4:
        return (i, j, k + 1), (i + 1, j, k + 1)
    elif e == 5:
        return (i + 1, j, k + 1), (i + 1, j + 1, k + 1)
    elif e == 6:
        return (i + 1, j + 1, k + 1), (i, j + 1, k + 1)
    elif e == 7:
        return (i, j + 1, k + 1), (i, j, k + 1)
    elif e == 8:
        return (i, j, k), (i, j, k + 1)
    elif e == 9:
        return (i + 1, j, k), (i + 1, j, k + 1)
    elif e == 10:
        return (i + 1, j + 1, k), (i + 1, j + 1, k + 1)
    elif e == 11:
        return (i, j + 1, k), (i, j + 1, k + 1)


# How many triangles each corner sign pattern makes, and the corner offsets
# of a cell's 8 vertices and of the two ends of its 12 edges. All are derived
# from the table and helpers above rather than written out again, and are
# handed to the Fortran kernels so that they hold no copy of their own.
_VERT_IJK = np.array(
    [[s.start for s in _vijk((2, 2, 2), v)] for v in range(8)], dtype=np.int32
)
_EDGE_IJK = np.array([_eijk(0, 0, 0, e) for e in range(12)], dtype=np.int32)


def _marching_cubes(data, a, b=None, coeffs=(1.0, 0.0, 0.0)):
    """Take an unstructured cut of 3D data using a signed distance field.

    The kernel forms the distance ``na * a + nb * b - c0`` at each node as it
    goes. With only `a` given, that is `a` itself, a distance field already
    worked out; a straight cut instead passes the meridional coordinates and
    its line's coefficients, and no field is ever built.

    Parameters
    ----------
    data: (ni, nj, nk, nvar) array
        Data variables arranged on a three-dimensional structured grid
        following ember convention with components in last axis.
    a, b: (ni, nj, nk) array
        Fields the signed distance is formed from, zero on the cut.
    coeffs: tuple of float
        ``(na, nb, c0)``. The default makes the distance `a`.

    Returns
    -------
    verts: (n_vert, nvar) array
        Data variables at each vertex of the cut, one vertex per cut edge
        however many triangles share it.
    faces: (n_face, 3) int32 array
        Indices into `verts` of the three vertices of each triangle.

    Returns None if nothing is cut.
    """
    a = np.asfortranarray(a, dtype=np.float32)
    b = a if b is None else np.asfortranarray(b, dtype=np.float32)
    na, nb, c0 = coeffs

    # Room for one triangle per cell, which a cut through a 3D block, crossing
    # a few percent of its cells, comes nowhere near. Pages of an empty array
    # are only mapped in when written, so the room left over costs nothing.
    # A cut that does make more is counted in full, and then run again with
    # room for all of it.
    cap = max(int(np.prod(np.subtract(a.shape, 1))), 1)
    ic_row = np.empty(a.shape[0] - 1, dtype=np.int32)
    i_cut = np.empty_like(ic_row)
    while True:
        lo = np.empty((3, cap), dtype=np.int32, order="F")
        hi = np.empty((3, cap), dtype=np.int32, order="F")
        frac = np.empty((3, cap), dtype=np.float32, order="F")
        n_face = ember.fortran.marching_cubes(
            a,
            b,
            na,
            nb,
            c0,
            _VERT_IJK,
            _TRITABLE,
            _EDGE_IJK,
            lo,
            hi,
            frac,
            ic_row,
            i_cut,
        )
        if n_face <= cap:
            break
        cap = n_face

    # Nothing is cut
    if n_face == 0:
        return None

    # One vertex per cut edge, however many triangles share it. The kernel
    # gives each edge as its pair of nodes, lower first, so the pair is the
    # same from every cell around the edge and keys it. Transposed, the
    # vertices run face by face.
    lo = lo[:, :n_face].T.ravel()
    hi = hi[:, :n_face].T.ravel()
    frac = frac[:, :n_face].T.ravel()
    _, first, inverse = np.unique(
        lo.astype(np.int64) * a.size + hi, return_index=True, return_inverse=True
    )
    faces = inverse.reshape(n_face, 3).astype(np.int32)

    # Interpolate every variable onto the vertices the kernel located. Done
    # here rather than in the kernel so that the data keeps whatever precision
    # it arrived in, and never has to be handed over in bulk. The node indices
    # flatten i fastest, as a block's data is stored, so this is a view.
    flat = data.reshape(-1, data.shape[-1], order="F")
    data_lo = flat[lo[first]]
    data_hi = flat[hi[first]]

    return data_lo + (data_hi - data_lo) * frac[first, np.newaxis], faces


def signed_distance(xr, xr_query):
    """Distance above or below a piecewise line in meridional plane.

    Note that this becomes increasingly inaccurate far away from the
    curve but the zero level is correct (which is sufficient for cutting).

    Parameters
    ----------
    xr : Array, shape (nseg, 2)
        Coordinates of the cut plane segments following ember convention
        with components in last axis.
    xr_query : Array, shape (..., 2)
        Meridional coordinates to evaluate distance at.

    Returns
    -------
    Array, shape (...)
        Signed distance above or below the cut, in single precision like the
        coordinates it is measured from.

    """

    assert xr.shape[-1] == 2, "Segments must have shape (..., 2)"
    assert xr_query.shape[-1] == 2, "Points must have shape (..., 2)"
    assert xr.ndim >= 2, "Segments must be at least 2D"

    shape = xr_query.shape[:-1]

    # A single node spans no segment, so nothing is ever nearer than the
    # sentinel.  The kernel would return its own, so screen the case out here.
    if xr.shape[0] < 2:
        return np.full(shape, np.inf, dtype=np.float32)

    # The kernel indexes points fastest and components slowest, which is the
    # Fortran ordering ember stores nodal arrays in, so the reshape below is a
    # view for a block coordinate array rather than a repack. They are single
    # precision, as the kernel takes them, so they reach it without a copy.
    xr_query = np.asfortranarray(xr_query, dtype=np.float32)
    d = ember.fortran.signed_distance(
        np.asfortranarray(xr, dtype=np.float32),
        xr_query.reshape(-1, 2, order="F"),
    )

    return d.reshape(shape, order="F")


def _line_normal(xr_cut):
    """Unit normal and offset of the line through a single segment.

    Returns ``(nx, nr, c)`` such that ``nx * x + nr * r - c`` is the signed
    distance from the line, with the sign :func:`signed_distance` gives.
    """
    (x0, r0), (x1, r1) = np.asarray(xr_cut, dtype=np.float64)
    bx, br = x1 - x0, r1 - r0
    length = np.sqrt(max(bx * bx + br * br, 1e-9))
    nx, nr = -br / length, bx / length
    return nx, nr, x0 * nx + r0 * nr


def _line_distance(xr_cut, xr_query):
    """Signed distance from the line through a single segment, past both ends.

    Agrees with :func:`signed_distance` wherever the foot of the perpendicular
    falls on the segment, sign included, and carries the same values on along
    the line beyond its ends. Linear in the coordinates, so a few array passes
    rather than the kernel's search over segments. In single precision, as
    the coordinates are.
    """
    nx, nr, c = (np.float32(v) for v in _line_normal(xr_cut))
    xr_query = np.asarray(xr_query, dtype=np.float32)
    d = xr_query[..., 0] * nx
    d += xr_query[..., 1] * nr
    d -= c
    return d


def _distance_args(xr_cut, block):
    """Fields and coefficients the kernels form a block's cut distance from.

    The cut is the zero level of a signed distance. Only its sign and the
    fraction along a grid edge where it vanishes are used, neither of which a
    uniform scaling changes, so it is measured in the block's nondimensional
    coordinates, a view of its data, rather than in scaled copies of them.

    The cut runs on past both ends of the curve, straight along its end
    segments, so through a block it reaches it is the curve and those two
    rays, and the distance is to all three. A single straight segment is
    then just its line, whose distance is linear in the coordinates, so the
    kernels form it node by node from ``(x, r)`` and the line's coefficients
    and no field is built. A polyline cut is :func:`_cut_field`, which the
    default coefficients take as it is.

    Returns the positional arguments ``(a, [b, coeffs])`` that follow the
    data in :func:`_marching_cubes` and :func:`_first_j_crossing`.
    """
    xr_cut_nd = xr_cut / block.L_ref
    xrt_nd = block.xrt_nd
    if len(xr_cut) == 2:
        return xrt_nd[..., 0], xrt_nd[..., 1], _line_normal(xr_cut_nd)
    return (_cut_field(xr_cut_nd, xrt_nd[..., :2]),)


def _cut_field(xr_cut, xr_query):
    """Signed distance to a cut curve and its end rays, exact near the cut.

    The curve is carried on past both ends as straight rays along its end
    segments. Each node is signed by the side of the curve and rays it lies
    on, positive on the left of the direction the curve runs, as
    :func:`signed_distance` signs it near the curve. Unlike
    :func:`signed_distance`, which signs a node by the segment nearest it,
    the sign changes only across the cut itself, never where the nearest
    segment switches.

    The distance is exact wherever the cutting kernels use it, at the nodes
    of every grid edge the cut crosses, and at all nodes near the cut. Further
    off only the sign is worked out, and the magnitude is the largest single
    precision number. See ``cut_distance`` in ``_fortran/distance.f90``.

    Parameters
    ----------
    xr_cut : array_like, shape (n_points, 2)
        Cut curve, of at least two points; neither it nor its rays may cross
        themselves.
    xr_query : Array, shape (ni, nj, nk, 2)
        Meridional coordinates of a block's nodes.

    Returns
    -------
    Array, shape (ni, nj, nk)
        Signed distance, in single precision.
    """
    xr_cut = np.asfortranarray(xr_cut, dtype=np.float32)
    keep = np.empty(xr_cut.shape[0] + 1, dtype=np.int32)
    return ember.fortran.cut_distance(
        xr_cut, np.asfortranarray(xr_query, dtype=np.float32), keep
    )


def _cut_reaches_block(xr_cut, block):
    """Whether a cut curve comes near enough to a block to be worth evaluating.

    Clips each segment of the curve against the block's meridional bounding
    box. A curve that reaches no block's box cannot cross that block, so its
    distance field need never be built.

    The screen is conservative: a segment that enters the bounding box but
    misses the block itself is still accepted, and the sign of the distance
    field then rejects it as before.

    Parameters
    ----------
    xr_cut : array_like, shape (n_segments, 2)
        Meridional :math:`(x, r)` curve segments defining the cut surface.
    block : Block
        Block to test the curve against.

    Returns
    -------
    bool
        False only when no segment of the curve enters the block's box.

    """
    # Taken from the nondimensional coordinates and scaled as four scalars,
    # rather than from block.xrt, which would copy and scale every node
    xrt_nd = block.xrt_nd
    lo = np.array([xrt_nd[..., 0].min(), xrt_nd[..., 1].min()]) * block.L_ref
    hi = np.array([xrt_nd[..., 0].max(), xrt_nd[..., 1].max()]) * block.L_ref

    xr_cut = np.asarray(xr_cut)

    # The same contract signed_distance asserts, checked here because the
    # screen now sees the curve first
    assert xr_cut.shape[-1] == 2, "Segments must have shape (..., 2)"
    assert xr_cut.ndim >= 2, "Segments must be at least 2D"

    # A single segment cuts along the whole of its line, which reaches the box
    # if the box's corners are not all on one side of it
    if len(xr_cut) == 2:
        corners = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], hi])
        d = _line_distance(xr_cut, corners)
        return bool(d.min() <= 0.0 <= d.max())

    seg_start = xr_cut[:-1]
    seg_delta = xr_cut[1:] - seg_start

    # Clip the segment parameter, which runs over [0, 1] along the segment, to
    # the slab between each pair of opposite box faces in turn. What survives
    # in both components at once is the part of the segment inside the box.
    t_in = np.zeros(len(seg_start))
    t_out = np.ones(len(seg_start))
    for c in range(2):
        # A segment constant in this component never crosses either face, so
        # it either lies within the slab for its whole length or misses it
        constant = seg_delta[:, c] == 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t_lo = (lo[c] - seg_start[:, c]) / seg_delta[:, c]
            t_hi = (hi[c] - seg_start[:, c]) / seg_delta[:, c]

        t_in = np.maximum(t_in, np.where(constant, 0.0, np.minimum(t_lo, t_hi)))
        t_out = np.minimum(t_out, np.where(constant, 1.0, np.maximum(t_lo, t_hi)))

        outside = constant & ((seg_start[:, c] < lo[c]) | (seg_start[:, c] > hi[c]))
        t_in = np.where(outside, 1.0, t_in)
        t_out = np.where(outside, 0.0, t_out)

    # An empty interval on every segment means the curve misses the box. A
    # curve of a single node spans no segment and misses by the same token.
    return bool(np.any(t_in <= t_out))


CUT_EXTEND = 0.1
"""How far past each end of a cut curve :func:`unstructured` looks for the
blocks it reaches, as a fraction of the end segment's length. Enough to take in
a block whose wall cells straddle the end of a hub-to-casing line; short enough
not to reach back into the fluid. Within a block it does reach, the cut runs
on along the end segments' lines regardless."""


def _extend_ends(xr_cut, frac):
    """Return `xr_cut` with its first and last segments lengthened by `frac`."""
    if xr_cut.ndim != 2 or xr_cut.shape[0] < 2:
        return xr_cut
    xr_cut = xr_cut.copy()
    xr_cut[0] += frac * (xr_cut[0] - xr_cut[1])
    xr_cut[-1] += frac * (xr_cut[-1] - xr_cut[-2])
    return xr_cut


def unstructured(grid, xr_cut):
    r"""Take an unstructured cut through a grid using marching cubes.

    Extracts a triangulated isosurface where the meridional cut curve
    intersects the grid, by running the marching cubes algorithm on the
    signed distance field of each block. Triangles from all intersected
    blocks are concatenated into a single unstructured block. Within each
    block the curve reaches, or comes within :data:`CUT_EXTEND` of its end
    segments' length of reaching, the cut runs on past both ends straight
    along those segments, so a curve ending on an endwall cuts the wall cells
    cleanly. A single straight segment is thus its whole line, which is also
    the quicker case to evaluate.

    Parameters
    ----------
    grid : Grid or Block
        Grid containing blocks to cut, or a single block.
    xr_cut : array_like, shape (n_segments, 2)
        Meridional :math:`(x, r)` curve segments defining the cut surface.

    Returns
    -------
    cut : UnstructuredBlock or None
        Unstructured triangulated cut, or None if the curve does not
        intersect any block.
    """
    # Convert single Block to list for consistent handling
    if isinstance(grid, Block):
        grid = [grid]

    # A cut curve usually ends on an endwall, but where that wall is sloped the
    # wall cells straddling the cut have nodes past the end of the curve. The
    # cut runs on along the end segments in any block it reaches, so those
    # cells are cut on the line through the walls. Carry the curve on a little
    # before screening the blocks too, so that one whose wall cells are all
    # that straddle it is still reached.
    xr_cut = _extend_ends(np.asarray(xr_cut, dtype=float), CUT_EXTEND)

    # Loop over blocks
    verts = []
    faces = []
    n_vert = 0
    last_block = None
    for block in grid:
        # Reject the blocks the curve does not reach before building any
        # distance field. This also keeps out a block that only the rays
        # running on from the curve's ends would cut.
        if not _cut_reaches_block(xr_cut, block):
            continue

        # Get triangles for this block, or None if the cut misses it
        cut_block = _marching_cubes(block._data, *_distance_args(xr_cut, block))

        # Add them to the list, numbering this block's vertices after those
        # of the blocks before. Vertices on an interface between blocks are
        # kept once per block.
        if cut_block is not None:
            verts.append(cut_block[0])
            faces.append(cut_block[1] + n_vert)
            n_vert += cut_block[0].shape[0]
            last_block = block

    # Join all blocks into one
    if verts:
        out = _like(last_block, n_vert)
        out._data[:] = np.concatenate(verts)
        out.set_faces(np.concatenate(faces))

        return out

    # Return None if no triangles found
    return None


def _first_j_crossing(data, a, b=None, coeffs=(1.0, 0.0, 0.0)):
    r"""Interpolate a block's data to the first sign change along ``j``.

    Walks every :math:`(i, k)` grid line, finds the first ``j`` interval over
    which the signed distance changes sign, and interpolates the data linearly
    to the zero. Lines with no sign change, and lines whose bracketing
    distances are too close together to interpolate between, come back as NaN.

    The kernel forms the distance ``na * a + nb * b - c0`` node by node, as
    :func:`_marching_cubes` does, so with only `a` given that is `a` itself.

    Parameters
    ----------
    data : Array, shape (ni, nj, nk, nvar)
        Nodal block data to interpolate.
    a, b : Array, shape (ni, nj, nk)
        Fields the signed distance is formed from, zero on the cut.
    coeffs : tuple of float
        ``(na, nb, c0)``. The default makes the distance `a`.

    Returns
    -------
    Array, shape (ni, nk, nvar)
        Data on the cut, NaN on the lines that do not cross it.

    """
    a = np.asfortranarray(a, dtype=np.float32)
    b = a if b is None else np.asfortranarray(b, dtype=np.float32)
    ni, nj, nk = a.shape

    j_cut = np.empty((ni, nk), dtype=np.int32, order="F")
    frac = np.empty((ni, nk), dtype=np.float32, order="F")
    d_lo = np.empty(ni, dtype=np.float32)
    n_cut = ember.fortran.first_j_crossing(a, b, *coeffs, j_cut, frac, d_lo)

    cut_data = util.full((ni, nk, data.shape[-1]), np.nan)
    if n_cut:
        # Interpolate every variable across each crossed line's bracketing
        # pair of j stations, done here so the data keeps its own precision.
        # Lines and nodes are both flattened i fastest, as the data is
        # stored, so the flattened data are a view.
        line = np.flatnonzero(j_cut.ravel(order="F") >= 0)
        i, k = line % ni, line // ni
        lo = i + ni * (j_cut.ravel(order="F")[line] + nj * k)
        flat = data.reshape(-1, data.shape[-1], order="F")
        data_lo = flat[lo]
        data_hi = flat[lo + ni]
        out = cut_data.reshape(-1, data.shape[-1], order="F")
        out[line] = data_lo + (data_hi - data_lo) * frac.ravel(order="F")[line, None]

    return cut_data


def structured_meridional(grid, xr_cut):
    r"""Slice a grid along a meridional curve into structured 2D cuts.

    For each block, walks every :math:`(i, k)` grid line and linearly
    interpolates to the first ``j`` location where the signed distance to the
    cut curve changes sign, producing one structured ``(ni, nk)`` cut per
    intersected block. Within a block the curve reaches, the cut runs on
    past both ends straight along the end segments, as in
    :func:`unstructured`, so a single straight segment cuts along its whole
    line.

    Parameters
    ----------
    grid : Grid or Block
        Grid containing blocks to cut, or a single block.
    xr_cut : array_like, shape (n_segments, 2)
        Meridional :math:`(x, r)` curve segments defining the cut surface.

    Returns
    -------
    cut : Grid
        Grid of 2D structured blocks, each shape (ni, nk), holding the cut
        data. Blocks that the curve does not intersect are omitted, so the
        grid is empty when there is no intersection.
    """
    # Convert single Block to list for consistent handling
    if isinstance(grid, Block):
        grid = [grid]

    xr_cut = np.asarray(xr_cut, dtype=float)
    cut_blocks = []

    for block in grid:
        # Reject the blocks the curve does not reach before building any
        # distance field, as in unstructured() above
        if not _cut_reaches_block(xr_cut, block):
            continue

        ni, _, nk = block.shape

        # Interpolate to the first j crossing on every (i, k) line
        cut_data = _first_j_crossing(block._data, *_distance_args(xr_cut, block))

        # Check if we found any valid cuts
        if not np.all(np.isnan(cut_data[..., 0])):
            # Create output block
            out_block = block.empty(shape=(ni, nk))
            out_block._data = cut_data
            cut_blocks.append(out_block)

    return ember.grid.Grid(cut_blocks)


def structured_traverse(grid, xr_cut, factor=1, untwist=0):
    r"""Cut a blade-free traverse plane into one structured sheet.

    The sheet is built from the grid's own lines rather than resampled. Where
    one family of a block's grid lines each crosses the cut the same number of
    times, or a run of them crosses once from hub to casing, each node of the
    sheet is a linear interpolation along one grid edge, exactly as the
    vertices of :func:`unstructured` are. These exact patches are joined across
    interfaces and periodic faces. Between them, where the cut crosses the
    grid lines only part-way, as it does near an O-grid's nose, the sheet is
    filled from the cut's triangles along rows that start and end on the
    exact nodes either side. With no exact patch at all, as where an inclined
    cut crosses one block near the hub and the next near the casing, each
    spanwise surface crossed cleanly round the pitch gives an exact row on
    the grid lines of the row below; one crossed part-way, at the interface,
    is cut alone and interpolated round the pitch between its neighbours.
    Failing that, the sheet is filled between two copies of the periodic
    seam. The sheet runs once round the pitch.

    Axis 0 of the result runs from hub to casing and axis 1 up in
    :math:`\theta`, with the last column the first a pitch on. Rows follow the
    grid's own spanwise surfaces, so they lie at constant :math:`(x, r)` only
    where those surfaces are surfaces of revolution, and the spacing in
    :math:`\theta` follows the grid's. Grid lines twisted round the annulus
    twist the sheet's columns with them; `untwist` instead slides every row
    round to start at the hub's first :math:`\theta`, keeping its own spacing,
    so the boundary columns lie at constant :math:`\theta` and the others
    nearly so, with the data interpolated along each row.

    The grid's periodic pairs must coincide exactly, as
    :meth:`ember.grid.Grid.snap_periodic` makes them: nodes are matched by
    position, to within a few single precision steps.

    Parameters
    ----------
    grid : Grid or Block
        Grid to cut, or a single block.
    xr_cut : array_like, shape (n_points, 2)
        Meridional :math:`(x, r)` curve defining the cut surface, carried on
        straight past both ends.
    factor : int, default 1
        Cells across a filled region per grid cell along its endwalls. The
        exact patches and rows are the grid's own lines and are not refined.
    untwist : int, default 0
        If not zero, slide the rows round so the columns lie at constant
        :math:`\theta`, each interval along a row split into this many, the
        data interpolated by monotone cubics. That costs accuracy where a flow
        feature twists with the grid lines, as near a leading edge, whose
        resolution the straight columns no longer follow: 2 is a reasonable
        choice for a plot. Zero, the default, keeps every node exact.

    Returns
    -------
    Block
        2D structured block, shape ``(n_span, n_pitch)``.

    Raises
    ------
    ValueError
        If the cut misses the grid; meets a blade, tip gap or other solid, so
        does not close round the pitch or leaves a boundary that is not an
        endwall; crosses blocks of different blade counts; or meets grid
        pieces with different numbers of spanwise nodes.
    """
    if isinstance(grid, Block):
        grid = [grid]
    return ember._traverse.traverse(grid, xr_cut, factor, untwist)


def structured_multiblock(grid, xr_cut, factor=1):
    r"""Cut a grid into structured 2D blocks, through blades as well.

    Where the cut makes one sheet, the result is exactly that of
    :func:`structured_traverse`. Where it meets a solid, it is the pieces of
    the same exact patches and filled holes, split at each solid: a blade or
    cusp in an H-mesh, between the two faces it leaves, and a blade inside an
    O-grid, between the patches either side of it. Pieces with fewer
    spanwise nodes than the rest, as the cut makes across a tip gap meshed in
    blocks of its own, are blocks of their own. Every node is either
    interpolated along one grid edge or filled from the cut's triangles as in
    :func:`structured_traverse`.

    Each block runs along the cut curve on axis 0, from hub to casing for a
    traverse plane, and up in :math:`\theta` on axis 1. Pieces that meet share their nodes along the side between
    them.

    Parameters
    ----------
    grid : Grid or Block
        Grid to cut, or a single block, its periodic pairs snapped as for
        :func:`structured_traverse`.
    xr_cut : array_like, shape (n_points, 2)
        Meridional :math:`(x, r)` curve defining the cut surface, carried on
        straight past both ends.
    factor : int, default 1
        Cells across a filled region per grid cell along its endwalls.

    Returns
    -------
    Grid
        The 2D structured blocks of the cut.

    Raises
    ------
    ValueError
        If the cut misses the grid, or leaves a gap between its pieces that
        is neither fluid nor a solid.
    """
    if isinstance(grid, Block):
        grid = [grid]
    blocks = ember._traverse.multiblock(grid, xr_cut, factor)
    # A piece can span several of the grid's blocks, so none of their labels
    for n, block in enumerate(blocks):
        block.set_label(f"cut{n}")
    return ember.grid.Grid(blocks)


def interpolate_to_structured(
    unstructured_block, interp_shape, Beta=0.0, periodic=True, rtol=0.05
):
    r"""Interpolate an unstructured triangular cut onto a structured grid.

    Builds a structured ``(ni, nj)`` grid that **conforms to the meridional
    line** of the cut and **resolves the circumferential direction**, then
    interpolates the triangle-vertex point cloud onto it:

    - index ``i`` runs along the meridional line. A constant-``i`` gridline has
      ``(x, r) = const`` and varies only in theta. Nodes are
      cosine-clustered along the normalised arc length :math:`\zeta \in [0, 1]`
      (double-sided cosine clustering), resolving both extremities of
      the line.
    - index ``j`` runs in theta, uniformly over the fluid on each constant-``i``
      line. Where the cut is clear of any solid that is one full pitch, and
      constant-``j`` gridlines have ``theta = const`` (straight lines). Where it
      passes through a solid, such as an H-mesh trailing edge cusp, each line
      spans one pitch less the solid it meets, found by slicing the cut's
      triangles with it, and the constant-``j`` lines bend to follow the solid.
      Laid over the whole pitch, the nodes on the solid would carry flow.

    Straight constant-theta lines rely on the solution being periodic in theta
    with period ``pitch = 2*pi/Nb``: source points are wrapped modulo the pitch
    so a single uniform theta window is fully covered however the cut's theta
    band skews along the line. Flow variables are interpolated in the unfolded
    :math:`(\zeta, \theta)` unit space using linear interpolation with a
    nearest-neighbour fallback at the arc-length ends.

    Parameters
    ----------
    unstructured_block : UnstructuredBlock
        Unstructured triangulated cut, for example from :func:`unstructured`.
    interp_shape : tuple of int
        Target structured grid shape ``(ni, nj)``.
    Beta : float, optional
        Pitch angle in degrees fixing the meridional travel direction: the
        arc-length-zero end is the one with the smallest projection onto
        ``d = (-sin Beta, cos Beta)``. ``Beta = 0`` puts arc length 0 at minimum
        r; ``Beta = +/-90`` at maximum / minimum x. Default 0.
    periodic : bool, optional
        If True (default), wrap theta modulo the pitch so the uniform theta
        window is fully populated. If False, span the raw cloud theta range and
        rely on the nearest-neighbour fallback outside the data hull.
    rtol : float, optional
        Relative tolerance for the periodic coverage check. With
        ``periodic=True`` the cloud theta span must be at least
        ``(1 - rtol) * pitch`` or a ``ValueError`` is raised. Default 0.05.

    Returns
    -------
    cut : Block, shape (ni, nj)
        Structured block with the coordinates and conserved variables
        interpolated onto the line-conforming grid, and the fluid, length
        scale, rotation, blade count and label of the cut. Solver fields such
        as the wall distance are not carried over.
    """
    ni, nj = interp_shape

    # Gather the vertices onto the corners of each face, as a point cloud of
    # n_face*3 points. The periodic wrap below moves whole faces by whole
    # pitches, so a vertex shared by faces either side of the seam takes a
    # different theta in each and cannot be wrapped once for all of them.
    faces = unstructured_block.faces
    n_face = faces.shape[0]
    xrt = np.asarray(unstructured_block.xrt, dtype=np.float64)[faces].reshape(-1, 3)
    xr = xrt[:, :2]
    t_src = xrt[:, 2]
    variables = np.asarray(unstructured_block.conserved)[faces].reshape(-1, 5)

    # Project the whole cloud onto the meridional line's principal direction
    # with a single SVD. The first right-singular vector is the line's dominant
    # direction; the projection s is effectively distance travelled along it and
    # is reused both to parametrise the reference line and to place every source
    # point in arc length.
    span = max(np.ptp(xr[:, 0]), np.ptp(xr[:, 1]))
    if span <= 0:
        raise ValueError("cut has no meridional extent")
    mean = xr.mean(0)
    _, _, Vt = np.linalg.svd(xr - mean, full_matrices=False)
    e = Vt[0]
    s = (xr - mean) @ e

    # Orient so arc length 0 lies at the end with the smallest projection onto
    # the Beta reference direction d. The SVD sign is arbitrary, so flip s if the
    # minimum-s end disagrees with d.
    beta_rad = np.radians(Beta)
    d = np.array([-np.sin(beta_rad), np.cos(beta_rad)])
    if xr[s.argmin()] @ d > xr[s.argmax()] @ d:
        s, e = -s, -e

    # Reference line: de-duplicate by meridional footprint (snap (x, r) to a grid
    # of size atol), order the nodes by the oriented projection, and accumulate
    # chord length into a normalised arc length zeta_ref.
    atol = 1e-6 * span
    key = np.round(xr / atol)
    _, idx = np.unique(key, axis=0, return_index=True)
    order = idx[np.argsort(s[idx])]
    if order.size < 2:
        raise ValueError("cut has fewer than 2 distinct meridional stations")

    # Chord length through every vertex in turn is not arc length. Vertices
    # scatter across the line by round-off, more where cells are long and
    # thin, and near a wall, where thousands of them crowd into a few microns
    # of it, the zigzag between neighbours adds far more length than the line
    # advances: a hundredth of zeta could be a ten-thousandth of the span.
    # Average the vertices in bins of the projection first, so the scatter
    # cancels rather than accumulates.
    xr_ref, s_ref = _mean_line(xr[order], s[order], e, N_REF_BIN)
    seg = np.sqrt((np.diff(xr_ref, axis=0) ** 2).sum(1))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    zeta_ref = arc / arc[-1]

    # Per-point arc-length coordinate from the same projection.
    zeta_src = np.interp(s, s_ref, zeta_ref)

    # Target line nodes from cosine clustering along zeta (constant across j).
    zeta_t = util.cosine_cluster(ni).astype(np.float64)
    x_t = np.interp(zeta_t, zeta_ref, xr_ref[:, 0])
    r_t = np.interp(zeta_t, zeta_ref, xr_ref[:, 1])

    # Unfold theta to a normalised [0, 1] coordinate for well-conditioned
    # interpolation, and lay out the uniform target theta window.
    if periodic:
        pitch = float(unstructured_block.pitch)
        if not np.isfinite(pitch) or pitch <= 0:
            raise ValueError("periodic=True requires a finite positive pitch (set Nb)")
        span = float(np.ptp(t_src))
        if span < (1.0 - rtol) * pitch:
            raise ValueError(
                f"cut spans only {span:.4g} rad in theta, well under one pitch "
                f"{pitch:.4g}; periodic interpolation would fabricate data"
            )
        # Normalise theta by pitch WITHOUT wrapping: the source triangles were
        # connected in unwrapped theta, so a modulo here would fold the
        # theta=pitch boundary back onto 0 and turn last-cell triangles into
        # huge seam-straddling ones. The +/- one-period tiling below supplies
        # seam continuity instead.
        t0 = float(t_src.min())
        tn_src = (t_src - t0) / pitch
        # Wrap whole triangles instead, by the whole pitches that bring each
        # centroid into [0, 1): its vertices move together, so none straddles
        # the seam, and with the tiling below the window is covered however
        # far the cut's theta band skews along the line. A fan's outlet cut can
        # skew by more than two pitches hub to tip, and one period of tiling
        # either side then left a third of the window at the tip with no
        # triangle over it, filled by the nearest-neighbour fallback.
        tri_tn = tn_src.reshape(-1, 3)
        tn_src = (tri_tn - np.floor(tri_tn.mean(axis=1))[:, None]).ravel()
        # Each pitchwise line spans the fluid the triangles cover at its span:
        # one whole pitch where the cut is clear of any blade, and one pitch
        # less the solid where it passes through one, such as an H-mesh
        # trailing edge cusp. A whole pitch there would lay nodes on the solid.
        start, width = _pitchwise_fluid(
            zeta_t, zeta_src.reshape(-1, 3), tn_src.reshape(-1, 3)
        )
        TT = start[:, None] + width[:, None] * np.linspace(0.0, 1.0, nj)[None, :]
        theta_out = t0 + pitch * TT
        # Tile +/- one period so linear interpolation is continuous at the seam.
        src_pts = np.concatenate(
            [np.column_stack([zeta_src, tn_src + d]) for d in (-1.0, 0.0, 1.0)]
        )
        src_vars = np.concatenate([variables, variables, variables], axis=0)
    else:
        lo, hi = float(t_src.min()), float(t_src.max())
        width = hi - lo if hi > lo else 1.0
        tn_src = (t_src - lo) / width
        tn_t = np.linspace(0.0, 1.0, nj)
        TT = np.broadcast_to(tn_t[None, :], (ni, nj))
        theta_out = lo + width * TT
        src_pts = np.column_stack([zeta_src, tn_src])
        src_vars = variables

    # Target points in the unfolded (zeta, theta_norm) unit space.
    ZT = np.broadcast_to(zeta_t[:, None], (ni, nj))
    target_pts = np.column_stack([ZT.ravel(), TT.ravel()])

    # Interpolate on the block's own triangles (3 consecutive vertices each)
    # rather than re-triangulating the cloud. Reshape the per-vertex unfolded
    # coords and variables back into triangles, tiling +/- one period in the
    # periodic case so the seam stays continuous (mirrors the src_pts tiling).
    nvar_var = variables.shape[1]
    tri_zeta = zeta_src.reshape(n_face, 3)
    tri_tn = tn_src.reshape(n_face, 3)
    tri_var = variables.reshape(n_face, 3, nvar_var)
    if periodic:
        tri_xy = np.concatenate(
            [np.stack([tri_zeta, tri_tn + d], axis=-1) for d in (-1.0, 0.0, 1.0)]
        )
        tri_var = np.concatenate([tri_var, tri_var, tri_var])
    else:
        tri_xy = np.stack([tri_zeta, tri_tn], axis=-1)

    # Linear interpolation in the Fortran kernel: rows returned NaN fell in no
    # triangle (outside the triangulated region, e.g. the zeta ends). Fill those
    # element-wise from the nearest source vertex via a KD-tree, matching the
    # previous scipy linear + nearest-fallback behaviour.
    fa = lambda x: np.asfortranarray(x, dtype=np.float32)  # noqa: E731
    interp = ember.fortran.tri_interp_linear(fa(tri_xy), fa(tri_var), fa(target_pts))
    tree = KDTree(np.ascontiguousarray(src_pts, dtype=np.float32))
    _, idx = tree.query(np.ascontiguousarray(target_pts, dtype=np.float32))
    near = src_vars[idx.ravel()]
    interp = np.where(np.isnan(interp), near, interp)

    # Assemble the structured output block, with the metadata of the cut
    result = Block(shape=(ni, nj))
    result.set_fluid(unstructured_block.fluid)
    result.set_L_ref(unstructured_block.L_ref)
    result.set_Omega(unstructured_block.Omega)
    result.set_Nb(unstructured_block.Nb)
    result.set_label(unstructured_block.label)
    result.set_x(np.broadcast_to(x_t[:, None], (ni, nj)))
    result.set_r(np.broadcast_to(r_t[:, None], (ni, nj)))
    result.set_t(theta_out)
    result.set_conserved(interp.reshape(ni, nj, 5))
    return result


N_REF_BIN = 1000
"""Bins of the projection :func:`interpolate_to_structured` averages the cut's
vertices over to find the line it measures arc length along."""


def _mean_line(xr, s, e, n_bin):
    """Return the mean line through points `xr`, sorted by projection `s`.

    The points are averaged in `n_bin` equal bins of `s`, and empty bins drop
    out. The end bins' means are then slid along the direction `e` that `s`
    projects onto, to the extremes of `s`, so the line spans every point
    without ending on any one point's scatter.

    Returns
    -------
    xr_ref : ndarray, shape (n, 2)
    s_ref : ndarray, shape (n,)
        Strictly increasing.
    """
    lo, hi = s[0], s[-1]
    if not hi > lo:
        raise ValueError("cut has fewer than 2 distinct meridional stations")
    ib = np.clip(((s - lo) / (hi - lo) * n_bin).astype(int), 0, n_bin - 1)
    count = np.bincount(ib, minlength=n_bin)
    full = count > 0
    s_bin = (np.bincount(ib, weights=s, minlength=n_bin) / np.maximum(count, 1))[full]
    xr_bin = (
        np.column_stack(
            [np.bincount(ib, weights=xr[:, c], minlength=n_bin)[full] for c in (0, 1)]
        )
        / count[full, None]
    )

    first = xr_bin[0] + (lo - s_bin[0]) * e
    last = xr_bin[-1] + (hi - s_bin[-1]) * e
    inner = (s_bin > lo) & (s_bin < hi)
    xr_ref = np.concatenate([[first], xr_bin[inner], [last]])
    s_ref = np.concatenate([[lo], s_bin[inner], [hi]])
    return xr_ref, s_ref


def _pitchwise_fluid(zeta_t, tri_zeta, tri_tn, tol=1e-3):
    """Return where the fluid lies on each pitchwise line, in pitches.

    Slices every triangle with each line ``zeta = zeta_t[i]``: a triangle the
    line crosses covers the theta interval between the two edges it crosses,
    or the whole of an edge lying on the line. Merged round one period, those
    intervals are the fluid at that span, because a cut of the grid has
    triangles only where the grid has cells. What they leave uncovered is solid.

    Parameters
    ----------
    zeta_t : ndarray, shape (ni,)
        Arc-length coordinate of each pitchwise line.
    tri_zeta, tri_tn : ndarray, shape (n_face, 3)
        Vertex arc length and theta, in pitches, of each triangle.
    tol : float
        Uncovered arcs narrower than this, in pitches, are round-off between
        neighbouring triangles rather than solid. An edge whose ends are both
        within this of a line, in arc length, lies on it, and one ending within
        this of a line crosses it. Neighbouring triangles each carry their own
        float32 copy of a shared vertex, which a vectorised cut kernel can
        round differently, and a triangle thin in arc length magnifies the
        difference where a line crosses it: well past float32 epsilon, well
        short of any solid a regrid could resolve. A tenth of a percent is
        both. It holds only while arc length is a true distance along the
        line, and the cut's endwall edges lie on it: a percent once failed to
        clear a fan's spinner, when arc length was chained through scattered
        vertices and the cut curve stopped at the wall, and the actual
        mismatch was a ten-thousandth of the span.

    Returns
    -------
    start, width : ndarray, shape (ni,)
        Theta at which the fluid starts on each line, and its extent, both in
        pitches. A line with no solid on it starts at zero and spans one pitch.

    Raises
    ------
    ValueError
        If a line meets more than one solid, which no single run of nodes
        across the pitch can avoid.
    """
    start = np.zeros(len(zeta_t))
    width = np.ones(len(zeta_t))

    # Edges (0, 1), (1, 2) and (2, 0) of every triangle
    za, zb = tri_zeta, np.roll(tri_zeta, -1, axis=1)
    ta, tb = tri_tn, np.roll(tri_tn, -1, axis=1)
    z_min, z_max = np.minimum(za, zb), np.maximum(za, zb)

    for i, z in enumerate(zeta_t):
        # Theta where each edge crosses the line, clamped to the edge; an edge
        # on the line covers both its ends. Edges the line misses drop out of
        # the min and max.
        on_line = (z_min >= z - tol) & (z_max <= z + tol)
        crosses = (z_min <= z + tol) & (z_max >= z - tol)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.clip((z - za) / (zb - za), 0.0, 1.0)
        t_cross = ta + frac * (tb - ta)
        lo = np.where(on_line, np.minimum(ta, tb), t_cross)
        hi = np.where(on_line, np.maximum(ta, tb), t_cross)
        lo = np.where(crosses, lo, np.inf).min(axis=1)
        hi = np.where(crosses, hi, -np.inf).max(axis=1)
        hit = np.isfinite(lo)

        gaps = _periodic_gaps(lo[hit], hi[hit], tol)
        if len(gaps) > 1:
            raise ValueError(
                f"The pitchwise line at zeta={z:.4g} meets {len(gaps)} separate "
                "solids, so the fluid on it is not one run across the pitch."
            )
        if gaps:
            gap_start, gap_end = gaps[0]
            start[i] = gap_end % 1.0
            width[i] = 1.0 - (gap_end - gap_start)

    return start, width


def _periodic_gaps(lo, hi, tol):
    """Return the arcs of one period that no interval ``[lo, hi]`` covers.

    Theta is in pitches and periodic, so intervals are wrapped into [0, 1), one
    running past 1 is split at the seam, and an arc uncovered on both sides of
    the seam is one arc. Each gap is ``(start, end)`` with ``end`` possibly past
    1 when it wraps.
    """
    a = np.mod(lo, 1.0)
    b = a + (hi - lo)
    wraps = b > 1.0
    a = np.concatenate([a, np.zeros(wraps.sum())])
    b = np.concatenate([np.minimum(b, 1.0), b[wraps] - 1.0])
    order = np.argsort(a)

    gaps = []
    reach = 0.0
    for a_i, b_i in zip(a[order], b[order]):
        if a_i > reach + tol:
            gaps.append((reach, a_i))
        reach = max(reach, b_i)
    if reach < 1.0 - tol:
        gaps.append((reach, 1.0))

    # An arc open at both ends of the period is the same arc, across the seam
    if len(gaps) > 1 and gaps[0][0] == 0.0 and gaps[-1][1] == 1.0:
        gaps = [(gaps[-1][0], gaps[0][1] + 1.0)] + gaps[1:-1]

    return gaps


def triangulate_to_unstructured(block):
    """Convert a structured 2D cut into a triangulated unstructured cut.

    Every node becomes a vertex, and every structured quad face is split into
    two triangles, giving ``n_face = 2 (ni - 1) (nj - 1)`` faces.

    Parameters
    ----------
    block : Block, shape (ni, nj)
        2D structured block to triangulate.

    Returns
    -------
    cut : UnstructuredBlock
        Unstructured block with ``n_vert = ni * nj`` vertices.
    """
    # Only work on 2D cuts
    assert block.ndim == 2

    # Every structured quad becomes two triangles:
    #
    # i,j+1 +----+ i+1, j+1
    #       |A / |
    #       | / B|
    #   i,j +----+ i+1, j
    #

    ni, nj = block.shape
    nvar = block._data.shape[-1]

    # Vertices in Fortran order, so node (i, j) is vertex i + ni * j
    out = _like(block, ni * nj)
    out._data[:] = block._data.reshape(ni * nj, nvar, order="F")

    # Corner vertices of every quad, i varying slowest
    i, j = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), indexing="ij")
    v00 = (i + ni * j).ravel()
    v01 = v00 + ni
    v11 = v00 + ni + 1
    v10 = v00 + 1

    # Triangle A is (i,j), (i,j+1), (i+1,j+1); B is (i,j), (i+1,j+1), (i+1,j).
    # Interleave A and B quad by quad.
    faces = np.empty((2 * v00.size, 3), dtype=np.int32)
    faces[0::2] = np.column_stack([v00, v01, v11])
    faces[1::2] = np.column_stack([v00, v11, v10])
    out.set_faces(faces)
    return out
