r"""Flow data on an unstructured surface, or in a volume of tetrahedra or hexahedra.

An :class:`UnstructuredBlock` joins a one-dimensional
:class:`~ember.block.Block` of flow data at a set of nodes to the triangular or
quadrilateral faces that connect them. It is what :func:`ember.cut.unstructured` returns,
and it is accepted by the integrals and averages in :mod:`ember.average`
alongside a structured 2D cut.

Each node is stored once, however many faces share it. The flow is set and
read through :attr:`~UnstructuredBlock.nodes`, an ordinary
:class:`~ember.block.Block` of shape ``(n_node,)``; face quantities have
shape ``(n_face, ...)``.

The nodes are built as any other block, and then joined by their faces::

    nodes = Block((n_node,))
    nodes.set_xrt(xrt)
    nodes.set_fluid(fluid)
    nodes.set_P_T(P, T)
    nodes.set_Vxrt(Vxrt)
    u = UnstructuredBlock(nodes, i_face)  # int, shape (n_face, 3 or 4)

A volume mesh also stores the cells either side of each face, and names its
boundary faces in patches. It is usually built from the nodes of its cells::

    u = UnstructuredBlock.from_cells(nodes, i_cell, {"inlet": i_face, ...})

and :meth:`~UnstructuredBlock.boundary` returns one patch as a surface, for the
integrals and averages.

.. autosummary::

   UnstructuredBlock
"""

from types import MappingProxyType

import numpy as np

import ember.block

__all__ = ["UnstructuredBlock"]

# Faces or cells whose geometry is worked out at once, to bound the size of the
# double precision temporaries
_GEOM_CHUNK = 1 << 18

# Corners of a hexahedral cell taken by each of the six tetrahedra it splits
# into, as (i, j, k) offsets. All six share the diagonal from (0, 0, 0) to
# (1, 1, 1), and every hexahedron is split alike, so neighbours match.
_HEX_TETS = (
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
)


def _locked(arr):
    """Mark an array read-only and return it."""
    arr.flags.writeable = False
    return arr


# Corners of a hexahedral cell in the order from_cells takes them, round the
# bottom and then round the top
_HEX = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)

# Nodes of each face of a cell, in order round it, by the nodes to a cell
_CELL_FACES = {
    4: ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)),
    8: (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ),
}

# Faces to a cell, by the nodes to a face
_N_CELL_FACE = {3: 4, 4: 6}


def _mean_last(x):
    """Mean over a short last axis, which numpy is slow to reduce over."""
    n = x.shape[-1]
    return sum(x[..., i] for i in range(n)) / n


def _face_key(i_face, n_node):
    """One integer per face, the same whatever the order of its nodes. The least
    three are enough, as two faces of a mesh share two nodes at most."""
    a, b, c = np.sort(i_face, axis=1).astype(np.int64).T[:3]
    if n_node < 2**21:
        return (a * n_node + b) * n_node + c
    # The product would overflow, so number the distinct (a, b) pairs first
    _, ab = np.unique(a * n_node + b, return_inverse=True)
    return ab.astype(np.int64) * n_node + c


def _rows(row, col, n_row):
    """Compressed rows of the pairs `(row, col)`: where each row starts in the
    list of columns, and the list, ascending within a row if `col` was."""
    order = np.argsort(row, kind="stable")
    start = np.zeros(n_row + 1, dtype=np.int32)
    np.cumsum(np.bincount(row, minlength=n_row), out=start[1:])
    return _locked(start), _locked(col[order].astype(np.int32))


def _nodes_like(block, n_node):
    """New 1D :class:`~ember.block.Block` carrying the point metadata of `block`.

    The fluid, length scale, rotation, blade count and label come across;
    the patches of `block` do not. The data are left NaN for the caller to
    fill, and are marked set, as :meth:`Block.empty
    <ember._struct.StructuredData.empty>` marks them.
    """
    out = ember.block.Block((n_node,))
    out._metadata.update({k: v for k, v in block._metadata.items() if k != "patches"})
    out._versions = block._versions.copy()
    return out


class UnstructuredBlock:
    def __init__(self, nodes, i_face, i_face_cell=None, patch=None):
        r"""Join flow data at a set of nodes into a surface or a volume.

        Each face is three node indices :math:`(A, B, C)` or four :math:`(A, B, C,
        D)`, in order round it. Its area vector, :attr:`dA`, follows the
        right-hand rule around :math:`A \to B \to C` in the pseudo-Cartesian space
        :math:`(x, r, r\theta)`, the same sense as the face areas of a
        structured cut.

        With `i_face` alone the block is a surface. With `i_face_cell` as well it
        is a volume, of tetrahedra if the faces are triangles and hexahedra if they
        are quadrilaterals. The nodes and volumes of the cells are derived from the
        faces. The nodes of its faces are then reordered where needed, so that
        every area vector points out of the first cell of the face, and so
        out of the domain on a boundary. The nodes must have their coordinates.

        The nodes are held by reference, so the flow on them can be changed
        in place through :attr:`nodes`. The faces are copied and stored
        read-only; to change them, or the number of nodes, build a new
        :class:`UnstructuredBlock`.

        Parameters
        ----------
        nodes : Block, shape (n_node,)
            Flow data at the nodes.
        i_face : array_like of int, shape (n_face, 3 or 4)
            Indices into `nodes` of the nodes of each face, each in
            ``[0, n_node)``. Their order sets the direction of the face's
            area vector by the right-hand rule. In a volume, the faces between
            two cells come first and those on the boundary after them.
        i_face_cell : array_like of int, shape (n_face, 2), optional
            The cells either side of each face, the second -1 on a boundary.
        patch : dict of array_like of int, optional
            Indices of the faces of each boundary patch by its label. Every
            boundary face of a volume must be in exactly one.

        """
        if not isinstance(nodes, ember.block.Block) or nodes.ndim != 1:
            raise TypeError("Nodes must be a one-dimensional Block.")
        self._nodes = nodes
        self._i_face = _locked(self._check_nodes_of("Faces", i_face, (3, 4)))
        self._i_face_cell = None
        self._i_cell_node = None
        self._patch = {}
        self._cache = {}
        #: Boundary condition on each patch of a volume by its label, for
        #: :class:`~ember.unstructured_solver.UnstructuredSolver`
        self.bconds = {}
        if i_face_cell is not None:
            self._init_cells(i_face_cell, patch or {})
        elif patch is not None:
            raise ValueError("Only a volume has patches, and needs i_face_cell.")

    def __setstate__(self, state):
        """Unpickle, locking the faces again (pickle drops the read-only flag)."""
        self.__dict__.update(state)
        index = (self._i_face, self._i_face_cell, self._i_cell_node)
        for arr in (*index, *self._patch.values()):
            if arr is not None:
                arr.flags.writeable = False

    def __getstate__(self):
        """Leave out of a pickle what can be derived again."""
        return {**self.__dict__, "_cache": {}}

    def _cached(self, name, func, geometry=False):
        """What `func` returns, worked out once, or once per change of the
        coordinates if it is `geometry`."""
        version = self._nodes._get_version(("x", "r", "t")) if geometry else None
        if name not in self._cache or self._cache[name][0] != version:
            self._cache[name] = (version, func())
        return self._cache[name][1]

    def _check_nodes_of(self, what, index, n_corner):
        """Copy to int32 a list of node indices, with one of `n_corner` to a row."""
        index = np.asarray(index)
        if not np.issubdtype(index.dtype, np.integer):
            raise TypeError(f"{what} must be integer indices, got {index.dtype}.")
        if index.ndim != 2 or index.shape[1] not in n_corner:
            sizes = " or ".join(str(n) for n in n_corner)
            raise ValueError(f"{what} must have shape (n, {sizes}), got {index.shape}.")
        n_node = self._nodes.shape[0]
        if index.size and (index.min() < 0 or index.max() >= n_node):
            raise ValueError(
                f"{what} indices must lie in [0, {n_node}), got "
                f"[{index.min()}, {index.max()}]."
            )
        return np.array(index, dtype=np.int32)

    def _check_volume(self):
        if self._i_face_cell is None:
            raise ValueError("This UnstructuredBlock is a surface, with no cells.")

    def _dA_nd(self):
        """Area vectors of every face, in single precision."""
        xrt = self._nodes._xrt_nd
        dA = np.empty((self.n_face, 3), dtype=np.float32)
        for i in range(0, self.n_face, _GEOM_CHUNK):
            faces = slice(i, i + _GEOM_CHUNK)
            dA[faces] = ember.block._get_da_poly(xrt[self._i_face[faces]])
        return dA

    def _init_cells(self, i_face_cell, patch):
        """Check and store the cells either side of each face, point the faces
        out of their first cell, and store the boundary patches."""
        i_face_cell = np.asarray(i_face_cell)
        if not np.issubdtype(i_face_cell.dtype, np.integer):
            raise TypeError(f"Cells must be integers, got {i_face_cell.dtype}.")
        if i_face_cell.shape != (self.n_face, 2) or not self.n_face:
            raise ValueError(
                f"Need two cells for each of the {self.n_face} faces, got shape "
                f"{i_face_cell.shape}."
            )
        on_boundary = i_face_cell[:, 1] < 0
        n_interior = self.n_face - np.count_nonzero(on_boundary)
        if i_face_cell.min(axis=0)[0] < 0 or i_face_cell.min() < -1:
            raise ValueError("The first cell of a face must not be negative.")
        if on_boundary[:n_interior].any():
            raise ValueError("Faces between two cells must come before the boundary.")
        self._i_face_cell = _locked(np.array(i_face_cell, dtype=np.int32))
        self._n_interior = n_interior

        # Every cell must be four triangles that share four nodes, or six
        # quadrilaterals that share eight, three to a node
        n_corner = self._i_face.shape[1]
        n_side = _N_CELL_FACE[n_corner]
        if (np.bincount(self._i_face_cell[self._i_face_cell >= 0]) != n_side).any():
            raise ValueError(
                f"Every cell must have exactly {n_side} faces, those being of "
                f"{n_corner} nodes."
            )
        corners = np.sort(
            self._i_face[np.abs(self.i_cell_face) - 1].reshape(-1, n_side * n_corner),
            axis=1,
        )
        i_cell_node = corners[:, ::3]
        if (corners != np.repeat(i_cell_node, 3, axis=1)).any() or (
            np.diff(i_cell_node, axis=1) == 0
        ).any():
            raise ValueError(
                "The faces of every cell must form a tetrahedron or a hexahedron."
            )
        self._i_cell_node = _locked(i_cell_node.copy())

        unused = np.bincount(self._i_face.ravel(), minlength=self.n_node) == 0
        if unused.any():
            raise ValueError(
                f"{unused.sum()} nodes belong to no cell, the first being node "
                f"{np.argmax(unused)}."
            )

        self._orient()
        if not (self.vol_nd > 0.0).all():
            raise ValueError(
                f"{np.sum(~(self.vol_nd > 0.0))} cells have no volume, the first "
                f"being cell {np.argmin(self.vol_nd > 0.0)}."
            )

        n_patch = np.zeros(self.n_face, dtype=int)
        for label, faces in patch.items():
            faces = np.array(faces, dtype=np.int32).ravel()
            if faces.size and (faces.min() < n_interior or faces.max() >= self.n_face):
                raise ValueError(f"Patch {label!r} has faces not on the boundary.")
            np.add.at(n_patch, faces, 1)
            self._patch[label] = _locked(faces)
        for bad, what in (
            (n_patch[n_interior:] == 0, "no patch"),
            (n_patch[n_interior:] > 1, "more than one patch"),
        ):
            if bad.any():
                raise ValueError(
                    f"{bad.sum()} boundary faces are in {what}, the first having "
                    f"nodes {self._i_face[n_interior + np.argmax(bad)].tolist()}."
                )

    def _orient(self):
        """Reorder the nodes of any face whose area points into its first cell."""
        i_face = self._i_face
        first = self._i_face_cell[:, 0]
        flip = np.zeros(self.n_face, dtype=bool)
        xrt_nd = self._nodes._xrt_nd
        for i in range(0, self.n_face, _GEOM_CHUNK):
            xrt = xrt_nd[i_face[i : i + _GEOM_CHUNK]].astype(np.float64)
            cell = xrt_nd[self.i_cell_node[first[i : i + _GEOM_CHUNK]]]
            centre = _mean_last(xrt.swapaxes(1, 2))
            out = centre - _mean_last(cell.astype(np.float64).swapaxes(1, 2))
            out[:, 2] *= centre[:, 1]
            dA = ember.block._get_da_poly(xrt)
            flip[i : i + _GEOM_CHUNK] = np.einsum("fx,fx->f", dA, out) < 0.0
        if flip.any():
            i_face = i_face.copy()
            i_face[flip] = i_face[flip][:, ::-1]
            self._i_face = _locked(i_face)

    def _vol_nd(self):
        """Volume of every cell by the divergence theorem, in single precision.

        As for a structured block, with the face areas about each face's own
        mean angle and the position about the cell's. The areas are worked out
        again in double precision, as the volume is a small difference of them.
        """
        vol = np.empty(self.n_cell, dtype=np.float32)
        xrt_nd = self._nodes._xrt_nd
        for i in range(0, self.n_cell, _GEOM_CHUNK):
            cells = slice(i, i + _GEOM_CHUNK)
            i_cell_face = self.i_cell_face[cells]
            i_face = self._i_face[np.abs(i_cell_face) - 1]
            xrt = xrt_nd[i_face].astype(np.float64)
            n_side, n_corner = i_face.shape[1:]
            dA = ember.block._get_da_poly(xrt.reshape(-1, n_corner, 3))
            dA = dA.reshape(-1, n_side, 3)
            # Every node of a cell is on three of its faces
            t_cell = _mean_last(xrt[..., 2]).mean(axis=1)[:, None, None]
            flow = (
                _mean_last(xrt[..., 0]) * dA[..., 0]
                + 0.5 * _mean_last(xrt[..., 1]) * dA[..., 1]
                + _mean_last(xrt[..., 1] * (xrt[..., 2] - t_cell)) * dA[..., 2]
            )
            # A positive face index is a flow into the cell
            vol[cells] = np.sum(flow * -np.sign(i_cell_face), axis=1) / 3.0
        return vol

    def _to_faces(self, nodal):
        """Average node values onto faces, shape ``(n_face, ...)``."""
        return np.mean(np.asarray(nodal)[self._i_face], axis=1)

    @classmethod
    def _from_structured_volume(cls, block, split):
        """Volume with the cells of a structured 3D block, or six tetrahedra to
        each if `split`."""
        shape = block.shape
        nodes = _nodes_like(block, block.size)
        nodes._data[:] = block._data.reshape(block.size, -1, order="F")
        i_node = np.arange(block.size, dtype=np.int32).reshape(shape, order="F")

        def corner(offset):
            lims = (slice(o, n - 1 + o) for o, n in zip(offset, shape))
            return i_node[tuple(lims)].ravel(order="F")

        # The six tets of a cell together, cells in the order of the nodes
        cells = _HEX_TETS if split else (_HEX,)
        i_cell = np.stack(
            [np.stack([corner(o) for o in cell], axis=-1) for cell in cells], axis=1
        )
        i_cell = i_cell.reshape(-1, i_cell.shape[-1])

        # Faces of the six sides, split on the same diagonals
        patches = {}
        for axis, name in enumerate("ijk"):
            for end, suffix in ((0, "0"), (-1, "1")):
                node = np.take(i_node, end, axis=axis)
                quad = [node[:-1, :-1], node[1:, :-1], node[1:, 1:], node[:-1, 1:]]
                quad = np.stack([corner.ravel() for corner in quad], axis=-1)
                if split:
                    quad = np.concatenate([quad[:, :3], quad[:, [0, 2, 3]]])
                patches[name + suffix] = quad
        return cls.from_cells(nodes, i_cell, patches)

    @classmethod
    def from_cells(cls, nodes, i_cell, patches):
        """Join flow data at a set of nodes into a volume of tetrahedra or hexahedra.

        Parameters
        ----------
        nodes : Block, shape (n_node,)
            Flow data at the nodes, with their coordinates set.
        i_cell : array_like of int, shape (n_cell, 4 or 8)
            Indices into `nodes` of the nodes of each cell. Those of a tetrahedron
            may be in any order. Those of a hexahedron go round one face and then
            round the opposite one from the node joined to the first, as in Gmsh
            and VTK.
        patches : dict of array_like of int, shape (n, 3 or 4)
            Node indices of the faces of each boundary patch by its label,
            the nodes of each in any order. Every face on the boundary must
            be in exactly one patch.

        Returns
        -------
        out : UnstructuredBlock
            Volume block with the cells in the order given.
        """
        # Only to check the node indices
        i_cell = cls(nodes, np.empty((0, 3), dtype=int))._check_nodes_of(
            "Cells", i_cell, tuple(_CELL_FACES)
        )
        corners = np.array(_CELL_FACES[i_cell.shape[1]])
        n_side, n_corner = corners.shape
        n_node = nodes.shape[0]
        i_face = i_cell[:, corners].reshape(-1, n_corner)

        # Bring together the copies of each face, one from each cell on it
        n_patch = [np.shape(faces)[0] for faces in patches.values()]
        i_patch = [
            np.asarray(faces, dtype=i_face.dtype).reshape(-1, n_corner)
            for faces in patches.values()
        ]
        key = _face_key(np.concatenate([i_face, *i_patch]), n_node)
        key, key_patch = key[: i_face.shape[0]], key[i_face.shape[0] :]
        order = np.argsort(key, kind="stable")
        key = key[order]
        start = np.flatnonzero(np.diff(key, prepend=-1))
        count = np.diff(start, append=key.size)
        if (count > 2).any():
            bad = i_face[order[start[np.argmax(count > 2)]]]
            raise ValueError(
                f"{np.sum(count > 2)} faces are shared by more than two cells, the "
                f"first having nodes {bad.tolist()}."
            )

        interior, boundary = start[count == 2], start[count == 1]
        first = order[np.concatenate([interior, boundary])]
        i_face_cell = np.full((first.size, 2), -1, dtype=np.int32)
        i_face_cell[:, 0] = first // n_side
        i_face_cell[: interior.size, 1] = order[interior + 1] // n_side

        # Find each patch face among the faces on the boundary
        found = np.searchsorted(key[boundary], key_patch)
        found = np.minimum(found, boundary.size - 1)
        missing = key[boundary][found] != key_patch
        if missing.any():
            raise ValueError(
                f"{missing.sum()} faces in patches are not faces on the boundary, the "
                "first having nodes "
                f"{np.concatenate(i_patch)[np.argmax(missing)].tolist()}."
            )
        split = np.split(found + interior.size, np.cumsum(n_patch)[:-1])
        return cls(nodes, i_face[first], i_face_cell, dict(zip(patches, split)))

    @classmethod
    def from_structured(cls, block, split=True):
        """Take a structured 2D cut as a surface, or a 3D block as a volume.

        Every node of `block` becomes a node of the result. By default every quad
        face of a cut is split into two triangles, giving ``n_face = 2 (ni - 1) (nj
        - 1)`` faces, and every cell of a 3D block into six tetrahedra. The
        metadata of `block` come across, but not its patches: the patches of a
        volume are the six sides of the block, ``"i0"`` and ``"i1"`` where `i`
        is least and greatest, and so on for `j` and `k`.

        Parameters
        ----------
        block : Block, shape (ni, nj) or (ni, nj, nk)
            Structured block to convert.
        split : bool, optional
            Split the faces and cells. If False, keep them as quadrilaterals and
            hexahedra.

        Returns
        -------
        out : UnstructuredBlock
            Unstructured block, node ``(i, j)`` of `block` being node
            ``i + ni * j``, or node ``(i, j, k)`` node ``i + ni * (j + nj * k)``.
        """
        if block.ndim == 3:
            return cls._from_structured_volume(block, split)
        if block.ndim != 2:
            raise ValueError(f"Only a 2D or 3D block can be split, got {block.ndim}D.")

        # Every structured quad becomes two triangles:
        #
        # i,j+1 +----+ i+1, j+1
        #       |A / |
        #       | / B|
        #   i,j +----+ i+1, j
        #

        ni, nj = block.shape
        nvar = block._data.shape[-1]

        # Nodes in Fortran order, so node (i, j) is node i + ni * j
        nodes = _nodes_like(block, ni * nj)
        nodes._data[:] = block._data.reshape(ni * nj, nvar, order="F")

        # Corner nodes of every quad, i varying slowest
        i, j = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), indexing="ij")
        v00 = (i + ni * j).ravel()
        v01 = v00 + ni
        v11 = v00 + ni + 1
        v10 = v00 + 1

        if not split:
            return cls(nodes, np.column_stack([v00, v01, v11, v10]))

        # Triangle A is (i,j), (i,j+1), (i+1,j+1); B is (i,j), (i+1,j+1),
        # (i+1,j). Interleave A and B quad by quad.
        i_face = np.empty((2 * v00.size, 3), dtype=np.int32)
        i_face[0::2] = np.column_stack([v00, v01, v11])
        i_face[1::2] = np.column_stack([v00, v11, v10])
        return cls(nodes, i_face)

    def boundary(self, label):
        """One boundary patch of a volume as a surface, facing out of the domain.

        Its nodes are a copy of those of the patch, in ascending order, so later
        changes to the flow in the volume do not reach it.

        Parameters
        ----------
        label : str
            Label of the patch.

        Returns
        -------
        out : UnstructuredBlock
            Surface block of the faces of the patch.
        """
        self._check_volume()
        i_node, i_face = np.unique(
            self._i_face[self._patch[label]], return_inverse=True
        )
        nodes = _nodes_like(self._nodes, i_node.size)
        nodes._data[:] = self._nodes._data[i_node]
        return UnstructuredBlock(nodes, i_face.reshape(-1, self._i_face.shape[1]))

    def copy(self):
        """Create a copy with its own nodes.

        The faces and cells are shared, being read-only.

        Returns
        -------
        out : UnstructuredBlock
            A new block whose node data can be changed independently.

        """
        out = UnstructuredBlock.__new__(UnstructuredBlock)
        out.__dict__.update(self.__dict__)
        out._nodes = self._nodes.copy()
        out._cache = {k: v for k, v in self._cache.items() if v[0] is None}
        out.bconds = dict(self.bconds)
        return out

    @property
    def dA(self):
        r"""Face area vectors :math:`\delta\!A` [m^2], shape ``(n_face, 3)``.

        See :attr:`dA_nd` for the nondimensional form and the geometry
        reference.
        """
        return self.dA_nd * self._nodes.L_ref**2

    @property
    def dA_nd(self):
        r"""Face area vectors :math:`\delta\!A / L_\mathrm{ref}^2` [-], shape ``(n_face, 3)``.

        Pseudo-Cartesian components :math:`(x, r, r\theta)` on the trailing
        axis, directed by the right-hand rule around each face's nodes. In a
        volume they are read-only, and point out of the first cell of the face.

        See :ref:`face-areas` for the calculation.
        """
        if self._i_face_cell is None:
            return ember.block._get_da_poly(self._nodes._xrt_nd[self._i_face])
        return self._cached("dA_nd", lambda: _locked(self._dA_nd()), geometry=True)

    @property
    def i_cell_face(self):
        """Faces of each cell of a volume, read-only int32, shape ``(n_cell, 4)`` for
        tetrahedra or ``(n_cell, 6)`` for hexahedra.

        Counted from one, so that the sign can say which way each face points:
        positive into the cell, negative out of it.
        """
        self._check_volume()

        def find():
            n = self._n_interior
            cell = np.concatenate([self._i_face_cell[:, 0], self._i_face_cell[:n, 1]])
            face = np.concatenate(
                [-np.arange(1, self.n_face + 1), np.arange(1, n + 1)]
            ).astype(np.int32)
            n_side = _N_CELL_FACE[self._i_face.shape[1]]
            return _locked(face[np.argsort(cell, kind="stable")].reshape(-1, n_side))

        return self._cached("i_cell_face", find)

    @property
    def i_cell_node(self):
        """Nodes of each cell of a volume, ascending, read-only int32, shape
        ``(n_cell, 4)`` for tetrahedra or ``(n_cell, 8)`` for hexahedra."""
        self._check_volume()
        return self._i_cell_node

    @property
    def i_face(self):
        """Node indices of each face in order round it, read-only int32, shape
        ``(n_face, 3)`` or ``(n_face, 4)``."""
        return self._i_face

    @property
    def i_face_cell(self):
        """Cells either side of each face of a volume, read-only int32, shape
        ``(n_face, 2)``, the second -1 on the boundary; None for a surface."""
        return self._i_face_cell

    @property
    def i_node_cell(self):
        """Cells round each node of a volume, as the pair ``(start, i_cell)``: those
        of node `n` are ``i_cell[start[n]:start[n + 1]]``."""

        def find():
            n_corner = self.i_cell_node.shape[1]
            i_cell = np.repeat(np.arange(self.n_cell, dtype=np.int32), n_corner)
            return _rows(self.i_cell_node.ravel(), i_cell, self.n_node)

        return self._cached("i_node_cell", find)

    @property
    def i_node_node(self):
        """Nodes joined to each node of a volume by an edge, as the pair
        ``(start, i_node)``: those of node `n` are ``i_node[start[n]:start[n + 1]]``."""

        def find():
            n = self.n_node
            # The edges are the sides of the faces
            a = self._i_face.ravel(order="F")
            b = np.roll(self._i_face, -1, axis=1).ravel(order="F")
            edge = np.sort(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
            edge = edge[np.diff(edge, prepend=-1) != 0]
            a, b = edge // n, edge % n
            # Lower neighbours first, so that each row ascends
            return _rows(np.concatenate([b, a]), np.concatenate([a, b]), n)

        return self._cached("i_node_node", find)

    @property
    def n_cell(self):
        """Number of cells, zero for a surface."""
        return 0 if self._i_face_cell is None else self.i_cell_face.shape[0]

    @property
    def n_face(self):
        """Number of faces."""
        return self._i_face.shape[0]

    @property
    def n_node(self):
        """Number of nodes."""
        return self._nodes.shape[0]

    @property
    def nodes(self):
        """Flow data at the nodes, a :class:`~ember.block.Block` of shape ``(n_node,)``."""
        return self._nodes

    @property
    def patch(self):
        """Indices of the faces of each boundary patch of a volume by its label."""
        return MappingProxyType(self._patch)

    @property
    def vol(self):
        r"""Volume of each cell [m^3], shape ``(n_cell,)``."""
        return self.vol_nd * self._nodes.L_ref**3

    @property
    def vol_nd(self):
        r"""Volume of each cell over :math:`L_\mathrm{ref}^3` [-], read-only,
        shape ``(n_cell,)``.

        See :ref:`cell-volumes` for the calculation.
        """
        self._check_volume()
        return self._cached("vol_nd", lambda: _locked(self._vol_nd()), geometry=True)
