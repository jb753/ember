"""Collection of connected blocks forming a complete flow domain.

This module defines the :class:`Grid`, the top-level container for a
multi-block structured simulation. A grid is an ordered collection of
:class:`~ember.block.Block` objects together with the topology that connects
them. A :class:`Grid` stores no flow field of its own: every coordinate and
conserved quantity lives on the constituent blocks.
Therefore the solution is read from one block at a time as for example ``grid[0].P`` to access pressure on the first block.


Construction and file formats
==============================

Like a plain Python list, blocks can be added to a grid at construction or a later time::

    from ember.block import Block
    from ember.grid import Grid

    grid = Grid([Block(shape=(10, 11, 10))])
    rotor = Block(shape=(20, 20, 20))
    rotor.set_label("rotor")
    grid.append(rotor)

The grid then behaves as a standard Python collection: it supports iteration,
:func:`len`, membership testing with ``in``, and the usual mutating operations
(:meth:`Grid.append`, :meth:`Grid.extend`, :meth:`Grid.insert`,
:meth:`Grid.remove`, :meth:`Grid.pop`, :meth:`Grid.clear`). Indexing accepts
either an integer position or a label string, and membership testing accepts
either a block or a label. :attr:`Grid.labels` lists the labels in order, with
``None`` for any unlabelled block::

    len(grid)                 # 2
    grid[1] is grid["rotor"]  # True -- refers to same block
    "rotor" in grid           # True -- membership by label
    rotor in grid             # True -- membership by block
    grid.labels               # [None, 'rotor'] -- None if unlabelled

:meth:`Grid.copy` duplicates a grid, and :meth:`Grid.resample` returns a copy
regridded onto a new node count.

.. autosummary::

   Grid.copy
   Grid.resample

A grid can also be read from and written to two file formats. The reading
methods are constructors, returning a new :class:`Grid`.

* EMB -- :meth:`Grid.read_emb`, :meth:`Grid.write_emb`. Our native format: a pickle of the grid with its blocks, patches, and  labels, optionally gzip-compressed. Being a pickle of the objects themselves, it is the format   that preserves a grid most completely.

* Plot3D -- :meth:`Grid.read_plot3d`, :meth:`Grid.write_plot3d`. The standard multi-block structured interchange format, carrying coordinates only. Boundary patches are stored alongside it in a separate FieldView  boundary file, which may be read and written with the Plot3D file  or on its own via :meth:`Grid.write_fvbnd`.

.. autosummary::

   Grid.read_emb
   Grid.read_plot3d
   Grid.write_emb
   Grid.write_fvbnd
   Grid.write_plot3d

.. _grid-connectivity:

Connectivity
============

What distinguishes a :class:`Grid` from a plain list of blocks is the topology it
derives from the blocks' boundary patches, as found in :attr:`~ember.block.Block.patches`. See also :mod:`ember.patch` for the patch types and their semantics.

:attr:`Grid.patches` presents every patch from every block as one flat, read-only
sequence, filterable by patch type (``grid.patches.inlet``,
``grid.patches.periodic``, and so on). It is a view: patches are still owned by
the block they sit on, and are added and removed there.

:attr:`Grid.connectivity` manages communicators that exchange data across
the seams between blocks, one per patch type, reached as
``grid.connectivity.periodic`` and likewise ``mixing``, ``nonmatch``, ``cusp``.
Pairing each patch to its partner on a neighbouring block, and the exchange
itself, are described in :doc:`communicators`.

Changing grid topology -- adding or removing a block or a patch -- may break the
indexing describing pairing, and unfortunately the cache does not detect this.
In these situations, the cache must be flushed by hand and the next communicator exchange will then pair the new topology from scratch.::

    grid.apply_bconds()  # pairs the periodic patches
    # ...
    grid.append(another_block)
    grid.connectivity.clear()  # drop stale pairs
    grid.apply_bconds()  # will pair the new topology

Blocks joined to one another by periodic patches make up a single blade row.
Rows are separated from one another by mixing patches, and
:attr:`Grid.rows` groups the blocks accordingly, ordering the rows from inlet to
outlet; :attr:`Grid.n_row` is their count. The first row's upstream face is the
domain inlet and the last row's downstream face is the domain outlet. Both
properties will pair the periodic patches for themselves.

Periodic patches pair within a tolerance. :meth:`Grid.snap_periodic` moves every
paired node onto the mean of its copies, a whole pitch apart or none, so nodes
that a mesher meant to coincide do so exactly.

.. autosummary::

   Grid.connectivity
   Grid.n_row
   Grid.patches
   Grid.row_station_bid_pid
   Grid.rows
   Grid.snap_periodic

Global flow field setting
==========================

Rather than setting up each block's flow field individually, a handful of
:class:`Grid` methods populate every block at once from a source outside the
grid: an initial guess constructed from meridional or quasi-3D data, the
solution on another grid, or an unstructured cloud of points, mapped
onto the grid's structured topology via :meth:`Grid.align_cart_unstr`.

.. autosummary::

   Grid.align_cart_unstr
   Grid.apply_guess_meridional
   Grid.apply_guess_quasi3d
   Grid.interp_from_arrays
   Grid.interp_from_grid
   Grid.set_conserved_cart_unstr
   Grid.set_primitive_cart_unstr

Time marching
=============

Many of the grid methods, such as :meth:`Grid.update_residual` and
:meth:`Grid.apply_bconds`, form the inner loop of a time-marching solver. They
are documented in :mod:`ember.solver`, and should be used with care.

During time marching,
:meth:`Grid.get_convergence` returns a :class:`ConvergenceStep` of
residual and station monitors for the current step, which
:class:`~ember.convergence_history.ConvergenceHistory` accumulates into a time
series. :meth:`Grid.check_nan` raises :class:`DivergenceError` if the flow field
has blown up.

.. autosummary::

   Grid.accumulate_avg
   Grid.add_polar_source
   Grid.apply_bconds
   Grid.calculate_wdist
   Grid.check_nan
   Grid.finalise_average
   Grid.get_convergence
   Grid.smooth
   Grid.update_bconds
   Grid.update_cached_conserved
   Grid.update_residual
   Grid.update_sources
   Grid.update_timestep

Metadata
========

Scalar properties of the grid as a whole, rather than per-node data: the
working fluid, reference length, mean radius, and total node count.

.. autosummary::

   Grid.get_r_ref
   Grid.set_fluid
   Grid.set_L_ref
   Grid.size

"""

from ember.collections import _LabelledList, GridPatchCollection
from pykdtree.kdtree import KDTree
import ember.block_util
import ember.fortran
import numpy as np
import itertools
import pickle
import gzip
from dataclasses import dataclass
from ember import util
import ember.average
import ember.block
from ember.patch import (
    CuspPatch,
    InletPatch,
    MixingPatch,
    NonMatchPatch,
    OutletPatch,
    PeriodicPatch,
)
import ember.periodic_communicator
import ember.mixing_communicator
import ember.nonmatch_communicator


# k-slab depth for the tiled kernels (set_visc_force, set_residual), in cell
# planes per slab. INERT, and kept only as a dummy the bench arms can share
# with production: both kernels walk k once with rolling face buffers, which
# subsumes the slab blocking, so set_residual's slab loop is a pure re-nesting
# of `do k = 1, nk-1` and set_visc_force takes kb only as a sanity guard. What
# bounds the concurrent working set is the j-panel width inside each kernel
# (RES_JAREA/RES_JMIN, VISC_JAREA). Do not sweep this; see bench/README.md.
_KB_SLAB = 8

# Stand-in for conserved_filt_nd when SFD is off: set_timestep_sources takes the
# filter state with its own extents and never touches it at zero gain, so a
# zero-size array keeps the (cell-sized) filter buffer unallocated.
_NO_FILT = np.zeros((0, 0, 0, 5), dtype=np.float32, order="F")


class Grid(_LabelledList):
    """An ordered, labelled collection of connected blocks.

    See the :mod:`ember.grid` module documentation for the collection
    interface, the topology derived from block patches, and the file formats.
    """

    def __init__(self, blocks=None):
        """Initialize grid with optional list of blocks.

        Parameters
        ----------
        blocks : list, optional
            Initial list of blocks to add to the grid.
        """
        super().__init__(blocks, item_class=ember.block.Block)

        self.config = None
        self._connectivity = None

    def __getstate__(self):
        """Drop the cached connectivity manager before pickling.

        The manager holds a back-reference to this grid and large precomputed
        communicator index arrays. Excluding it keeps EMB files lean; it is
        rebuilt lazily on first access after unpickling.
        """
        state = self.__dict__.copy()
        state["_connectivity"] = None
        return state

    def __setstate__(self, state):
        """Restore state, leaving connectivity to rebuild lazily."""
        self.__dict__.update(state)
        self._connectivity = None

    def __repr__(self):
        """String representation of the grid."""
        labels = self.labels
        return f"Grid(blocks={len(self)}, labels={labels})"

    def _find_periodic_connected_components(self):
        """Find connected components of blocks linked within a row.

        Blocks connected by periodic, cusp or non-matching patches are in the
        same blade row: all join faces in one frame of reference, unlike a
        mixing plane. Uses BFS to find connected components in that
        connectivity graph. A patch that fails to pair raises, rather than
        leaving its blocks in rows of their own.

        Returns
        -------
        List[List[int]]
            List of row groups, where each group is a list of block indices.
            Blocks within a group are connected by periodic, cusp or
            non-matching patches.
        """
        if len(self) == 0:
            return []

        # Get the connectivity within rows
        row_conn = {}
        for conn in (
            self.connectivity.periodic,
            self.connectivity.cusp,
            self.connectivity.nonmatch,
        ):
            row_conn.update(conn.pair())

        # Build adjacency list for block-to-block connections within a row
        adjacency = {bid: set() for bid in range(len(self))}
        for (bid, pid), ((match_bid, _), transform) in row_conn.items():
            adjacency[bid].add(match_bid)
            adjacency[match_bid].add(bid)

        # Find connected components using BFS
        visited = set()
        components = []

        for start_bid in range(len(self)):
            if start_bid in visited:
                continue

            # BFS to find all blocks in this component
            component = []
            queue = [start_bid]
            visited.add(start_bid)

            while queue:
                bid = queue.pop(0)
                component.append(bid)

                # Add neighbors
                for neighbor_bid in adjacency[bid]:
                    if neighbor_bid not in visited:
                        visited.add(neighbor_bid)
                        queue.append(neighbor_bid)

            components.append(component)

        return components

    def _order_row_groups(self, row_groups):
        """Order row groups from inlet to outlet using mixing patch connectivity.

        Parameters
        ----------
        row_groups : List[List[int]]
            List of row groups (each group is list of block indices)

        Returns
        -------
        List[List[int]]
            Ordered list of row groups from inlet to outlet
        """
        if len(row_groups) <= 1:
            return row_groups

        # Get mixing connectivity: rows are separated by mixing planes, which
        # join row groups.
        mixing_conn = self.connectivity.mixing.pair()

        # Build mapping from block ID to row group index
        bid_to_group = {}
        for group_idx, group in enumerate(row_groups):
            for bid in group:
                bid_to_group[bid] = group_idx

        # Build adjacency for row groups (which groups are connected by mixing patches)
        group_adjacency = {i: set() for i in range(len(row_groups))}
        for (bid, pid), ((match_bid, _), transform) in mixing_conn.items():
            group1 = bid_to_group[bid]
            group2 = bid_to_group[match_bid]
            if group1 != group2:
                group_adjacency[group1].add(group2)
                group_adjacency[group2].add(group1)

        # Find inlet row (contains inlet patches)
        inlet_row_idx = None
        for group_idx, group in enumerate(row_groups):
            for bid in group:
                patches = self[bid].patches
                if len(patches.inlet) > 0:
                    inlet_row_idx = group_idx
                    break
            if inlet_row_idx is not None:
                break

        # Find outlet row (contains outlet patches)
        outlet_row_idx = None
        for group_idx, group in enumerate(row_groups):
            for bid in group:
                patches = self[bid].patches
                if len(patches.outlet) > 0:
                    outlet_row_idx = group_idx
                    break
            if outlet_row_idx is not None:
                break

        if inlet_row_idx is None or outlet_row_idx is None:
            raise ValueError(
                "Cannot order the blade rows from inlet to outlet: the grid has "
                "mixing planes but no inlet or no outlet patch."
            )

        # BFS from inlet to outlet to order rows
        ordered = []
        visited = set()
        queue = [inlet_row_idx]
        visited.add(inlet_row_idx)

        while queue:
            group_idx = queue.pop(0)
            ordered.append(row_groups[group_idx])

            # Add neighbors that haven't been visited
            for neighbor_idx in sorted(group_adjacency[group_idx]):
                if neighbor_idx not in visited:
                    visited.add(neighbor_idx)
                    queue.append(neighbor_idx)

        # Every group must be reached through the mixing planes: one that is
        # not is a block joined to nothing within its row
        orphans = [g for i, g in enumerate(row_groups) if i not in visited]
        if orphans:
            raise ValueError(
                f"Blocks {sorted(b for g in orphans for b in g)} are joined to the "
                "inlet neither within a row nor through mixing planes."
            )

        return ordered

    def _align_cartesian(self, xyz, merged=False):
        """Align Cartesian coordinates with grid by detecting coordinate transformation.

        Parameters
        ----------
        xyz : array_like, shape (N, 3)
            Cartesian coordinates [x, y, z] where N == Grid.size, or where
            N <= Grid.size if `merged`
        merged : bool, optional
            The cloud holds coincident grid nodes once, so N may be less than
            Grid.size; every point must then be the match of some grid node.

        Returns
        -------
        - perm: coordinate permutation tuple
        - signs: coordinate signs tuple
        - block_indices: list of index arrays, one per block with shape block.shape
        """
        xyz = np.asarray(xyz)
        if merged:
            assert xyz.shape[0] <= self.size, (
                f"Input has {xyz.shape[0]} points, more than the grid's {self.size}"
            )
        else:
            assert xyz.shape[0] == self.size, (
                f"Input has {xyz.shape[0]} points, grid has {self.size}"
            )
        assert xyz.shape[1] == 3, "xyz must have 3 columns"

        # Phase 1: Coarse alignment using bounding boxes
        bbox_input = util.bounding_box(xyz)
        # Reduce each block to its own eight corners before taking the bounding
        # box of those, rather than materialising every node of the grid at
        # once: the corners already carry the per-axis extremes, so the box of
        # the corners is the box of the nodes.
        bbox_grid = util.bounding_box(
            np.concatenate(
                [
                    util.bounding_box(
                        np.stack([b.x.ravel(), b.y.ravel(), b.z.ravel()], axis=-1)
                    )
                    for b in self
                ]
            )
        )

        # Test all combinations on bounding box vertices
        transform_errors = []
        for perm in itertools.permutations([0, 1, 2]):
            for sign in itertools.product([-1, 1], repeat=3):
                signs = np.array(sign).reshape(3, 1)

                # Apply transformation to input bbox
                bbox_transformed = bbox_input[:, perm] * signs.T

                # Calculate total squared distance
                total_error = sum(
                    np.min(np.sum((bbox_grid - vertex) ** 2, axis=1))
                    for vertex in bbox_transformed
                )

                transform_errors.append((total_error, perm, signs))

        # Sort by total error
        transform_errors.sort(key=lambda x: x[0])

        # Phase 2: Precise alignment with fallback
        atol = 1e-6 * np.max(np.ptp(bbox_grid, axis=0))

        for _, perm, signs in transform_errors:
            # Build KDTree from transformed input coordinates
            kdtree = KDTree(xyz[:, perm] * signs.T)

            # Try to map all blocks
            block_indices = []
            mapping_failed = False

            for block in self:
                flat = block.flat
                distances, indices = kdtree.query(
                    np.stack([flat.x, flat.y, flat.z], axis=-1),
                    distance_upper_bound=atol,
                )

                if not (distances <= atol).all():
                    mapping_failed = True
                    break

                # flat orders points column-major, so unflatten the same way.
                block_indices.append(indices.reshape(block.shape, order="F"))

            # Counting points cannot check a merged cloud, so check instead that
            # none is left over: a point no node lands on is not of this grid.
            # Unmerged, coincident nodes may all land on one of their copies,
            # leaving the others unused, so the check only holds when merged.
            if merged and not mapping_failed:
                used = np.zeros(xyz.shape[0], dtype=bool)
                for ind in block_indices:
                    used[ind.ravel()] = True
                mapping_failed = not used.all()

            if not mapping_failed:
                return tuple(perm), tuple(signs.ravel()), block_indices

        raise ValueError("No valid coordinate transformation found within tolerance")

    def _station_stats(self, indices):
        """Mass flow and mass-averaged ho/s over one through-flow station.

        ``indices`` is a list of ``(bid, pid)`` patch identifiers naming the
        faces that make up the station (e.g. an inlet split across blocks, or
        the two-or-more mixing patches of one side of a mixing plane). All
        three returns are non-dimensionalised by the fluid reference scales, the
        same convention as ``Block.residual_nd``: mdot by the mass-flux scale
        ``rho_ref * V_ref * L_ref**2``, ho by ``u_ref``, s by ``Rgas_ref``.
        """
        mdot = ho_num = s_num = 0.0
        for bid, pid in indices:
            p = self[bid].patches[pid]
            cut = p.block_view.squeeze()
            m = ember.average.flow_mass(cut) * p.block.Nb
            mdot += m
            ho_num += m * ember.average.mass_average(cut.ho, cut)
            s_num += m * ember.average.mass_average(cut.s, cut)
        blk = self[indices[0][0]]
        fl = blk.fluid
        mdot_ref = fl.rhoV_ref * blk.L_ref**2
        return mdot / mdot_ref, ho_num / mdot / fl.u_ref, s_num / mdot / fl.Rgas_ref

    @classmethod
    def read_emb(cls, filename):
        """Read grid from EMB pickle file.

        Automatically detects and handles both uncompressed and gzip-compressed EMB files.

        Parameters
        ----------
        filename : str
            Input EMB file to read

        Returns
        -------
        Grid
            New grid containing all blocks, patches, flow data, and metadata from EMB file

        Raises
        ------
        FileNotFoundError
            If file does not exist
        """
        # Try gzip first, fall back to uncompressed
        try:
            with gzip.open(filename, "rb") as f:
                grid = pickle.load(f)
        except gzip.BadGzipFile:
            with open(filename, "rb") as f:
                grid = pickle.load(f)

        # Re-establish weak block references in all patches
        for block in grid:
            for patch in block.patches:
                patch.attach_to_block(block)

        return grid

    @classmethod
    def read_plot3d(
        cls, p3d_file: str, fvbnd_file: str = None, flip_k: bool = True
    ) -> "Grid":
        """Read grid from Plot3D format file with optional boundary patches.

        Parameters
        ----------
        p3d_file : str
            Input Plot3D grid file to read
        fvbnd_file : str, optional
            Input FVBND boundary file to read patches from
        flip_k : bool, optional
            Whether to flip the k-axis to match write_plot3d behavior (default True)

        Returns
        -------
        Grid
            New grid containing blocks with coordinates and optional patches from files

        """
        # _plot3d.py imports Grid/Block back, so this import must stay lazy
        # to avoid a circular import.
        from ember._plot3d import read_plot3d, read_fvbnd, infer_Nb  # noqa: PLC0415

        # Read the grid
        grid = read_plot3d(p3d_file, flip_k=flip_k)

        # Optionally read and assign patches
        if fvbnd_file is not None:
            patches_by_block = read_fvbnd(fvbnd_file)

            # Assign patches to blocks
            for block_id, patch_list in patches_by_block.items():
                if block_id >= len(grid):
                    raise ValueError(
                        f"Block ID {block_id} in FVBND file exceeds grid size {len(grid)}"
                    )

                block = grid[block_id]
                # Before the patches: attaching an inlet or outlet reads the
                # pitch, which the file did not carry.
                if any(isinstance(p, (InletPatch, OutletPatch)) for p in patch_list):
                    Nb = infer_Nb(block)
                    if Nb is not None:
                        block.set_Nb(Nb)

                for patch in patch_list:
                    block.patches.append(patch)

        return grid

    def set_conserved_cart_unstr(self, xyz, conserved_cart, merged=False):
        r"""Set conserved variables from Cartesian unstructured data.

        Useful for importing flow solutions from unstructured CFD solvers that
        store data on arbitrary point clouds in Cartesian coordinates.

        Automatically detects the coordinate permutation and sign mapping that
        aligns the Cartesian data with the structured grid, converts coordinates
        to polar, and transforms the momentum vector accordingly.

        The input state
        :math:`(\rho,\ \rho V_x,\ \rho V_y,\ \rho V_z,\ \rho e)` has its
        momentum converted to velocity and rotated into the polar frame
        :math:`(x, r, \theta)` by

        .. math::

            V_r &= V_y \cos\theta - V_z \sin\theta \\
            V_\theta &= -V_y \sin\theta - V_z \cos\theta

        with :math:`\theta = \mathrm{atan2}(-z,\, y)`, then reassembled as
        :math:`(\rho,\ \rho V_x,\ \rho V_r,\ \rho r V_\theta,\ \rho e)`.

        .. warning::

            The total energy :math:`\rho e` is assumed to be measured from
            *this grid's* thermodynamic datum. External solvers generally use
            their own, in which case passing their conserved variables here
            stores the energy on the wrong datum and silently corrupts
            temperature. Convert the foreign internal energy to pressure first
            and use :meth:`set_primitive_cart_unstr`, whose variables are all
            datum-free. See :ref:`datum-state`.

        Parameters
        ----------
        xyz : array_like, shape (N, 3)
            Cartesian coordinates [x, y, z] with components on last axis
        conserved_cart : array_like, shape (N, 5)
            Cartesian conserved flow variables [rho, rhoVx, rhoVy, rhoVz, rhoe] with components on last axis
        merged : bool, optional
            The cloud holds coincident grid nodes once; see
            :meth:`align_cart_unstr`.
        """
        # Validation
        assert xyz.shape[1] == 3, "xyz must have 3 columns"
        assert conserved_cart.shape[1] == 5, "Conserved data must have 5 columns"
        assert conserved_cart.ndim == 2, "Conserved data must be 2D (N, 5)"
        assert xyz.shape[0] == conserved_cart.shape[0], (
            "xyz and conserved_cart must have same number of points"
        )

        # Step 1: Detect coordinate transformation and get block indices
        perm, signs, block_indices = self._align_cartesian(xyz, merged)

        # Step 2: Convert Cartesian conserved variables to polar form
        rho = conserved_cart[..., 0]
        rhoVx_cart = conserved_cart[..., 1]
        rhoVy_cart = conserved_cart[..., 2]
        rhoVz_cart = conserved_cart[..., 3]
        rhoe = conserved_cart[..., 4]

        # Convert momentum to velocity, apply transformation, convert back
        Vxyz_cart = np.stack(
            [rhoVx_cart / rho, rhoVy_cart / rho, rhoVz_cart / rho], axis=-1
        )
        xrt, Vxrt = util.cart_to_pol(xyz, Vxyz_cart, perm, signs)

        # Extract polar components and convert back to momentum
        r = xrt[..., 1]
        rhoVx = rho * Vxrt[..., 0]
        rhoVr = rho * Vxrt[..., 1]
        rhoVt = rho * Vxrt[..., 2] * r

        # Assemble polar conserved variables
        conserved_pol = np.stack([rho, rhoVx, rhoVr, rhoVt, rhoe], axis=-1)

        # Step 3: Set conserved variables on blocks using block indices
        for ib, block in enumerate(self):
            # Use indices from _align_cartesian
            ind = block_indices[ib].flatten(order="F")

            # Set conserved variables
            conserved_block = conserved_pol[ind, :].reshape(
                block.shape + (5,), order="F"
            )
            block.set_conserved(conserved_block)

    def set_fluid(self, fluid_obj):
        """Set equation of state on all blocks, preserving any existing flow field.

        The fluid object specifies the reference scales used to normalise stored
        thermodynamic quantities. This method rescales the stored nondimensional
        flow field so that the underlying dimensional state is unchanged. See
        :py:meth:`ember.block.Block.set_fluid` for full details.

        Parameters
        ----------
        fluid_obj : Fluid
            New fluid / equation of state object.
        """
        for block in self:
            block.set_fluid(fluid_obj)

    def set_L_ref(self, L_ref):
        """Set reference length scale on all blocks, preserving dimensional geometry and flow field.

        The reference length scale is used to normalise stored coordinates. This
        method rescales the stored nondimensional values so that the underlying
        dimensional geometry and flow field are unchanged. See
        :py:meth:`ember.block.Block.set_L_ref` for full details of the
        nondimensionalisation.

        Parameters
        ----------
        L_ref : float
            Reference length scale [m].
        """
        for block in self:
            block.set_L_ref(L_ref)

    def set_primitive_cart_unstr(self, xyz, primitive_cart, merged=False):
        r"""Set primitive variables from Cartesian unstructured data.

        Useful for importing flow solutions from unstructured CFD solvers that
        store data on arbitrary point clouds in Cartesian coordinates.

        Automatically detects the coordinate permutation and sign mapping that
        aligns the Cartesian data with the structured grid, converts coordinates
        to polar, and rotates the velocity vector accordingly.

        The input state :math:`(\rho,\ V_x,\ V_y,\ V_z,\ p)` has its velocity
        rotated into the polar frame :math:`(x, r, \theta)` by

        .. math::

            V_r &= V_y \cos\theta - V_z \sin\theta \\
            V_\theta &= -V_y \sin\theta - V_z \cos\theta

        with :math:`\theta = \mathrm{atan2}(-z,\, y)`, giving the polar
        primitive state :math:`(\rho,\ V_x,\ V_r,\ V_\theta,\ p)`.

        Parameters
        ----------
        xyz : array_like, shape (N, 3)
            Cartesian coordinates [x, y, z] with components on last axis
        primitive_cart : array_like, shape (N, 5)
            Cartesian primitive flow variables [rho, Vx, Vy, Vz, P] with components on last axis
        merged : bool, optional
            The cloud holds coincident grid nodes once; see
            :meth:`align_cart_unstr`.
        """
        # Validation
        assert xyz.shape[1] == 3, "xyz must have 3 columns"
        assert primitive_cart.shape[1] == 5, "Primitive data must have 5 columns"
        assert primitive_cart.ndim == 2, "Primitive data must be 2D (N, 5)"
        assert xyz.shape[0] == primitive_cart.shape[0], (
            "xyz and primitive_cart must have same number of points"
        )

        # Convert to double precision for internal calculations
        xyz_fp64 = np.asarray(xyz, dtype=np.float64)
        primitive_cart_fp64 = np.asarray(primitive_cart, dtype=np.float64)

        # Step 1: Detect coordinate transformation and get block indices
        perm, signs, block_indices = self._align_cartesian(xyz_fp64, merged)

        # Step 2: Convert Cartesian primitive variables to polar form
        rho = primitive_cart_fp64[..., 0]
        Vxyz_cart = primitive_cart_fp64[..., 1:4]  # Extract velocity components
        P = primitive_cart_fp64[..., 4]

        # Convert coordinates and velocities to polar
        xrt, Vxrt = util.cart_to_pol(xyz_fp64, Vxyz_cart, perm, signs)

        # Assemble polar primitive variables
        primitive_pol = np.stack(
            [rho, Vxrt[..., 0], Vxrt[..., 1], Vxrt[..., 2], P], axis=-1
        )

        # Step 3: Set primitive variables on blocks using block indices
        for ib, block in enumerate(self):
            # Use indices from _align_cartesian
            ind = block_indices[ib].flatten(order="F")

            # Set primitive variables (convert back to float32)
            primitive_block = (
                primitive_pol[ind, :]
                .reshape(block.shape + (5,), order="F")
                .astype(np.float32)
            )
            block.set_P_rho(primitive_block[..., 4], primitive_block[..., 0])
            block.set_Vx(primitive_block[..., 1])
            block.set_Vr(primitive_block[..., 2])
            block.set_Vt(primitive_block[..., 3])

    def get_convergence(self):
        """Grid-representative convergence monitors at one step, non-dimensional.

        Stations are taken from :attr:`row_station_bid_pid`, derived from the
        grid's own topology.

        Returns
        -------
        ConvergenceStep
            Residual and station monitors for this step. See
            :class:`ConvergenceStep` for the meaning of each field.

        """

        def _block_residual(b):
            # abs into a cell-shaped view of block.scratch (free during logging,
            # residual_nd already built) to avoid a full-field |residual| temp.
            absres = util.carve_view(b.scratch, b.residual_nd.shape)
            res = np.abs(b.residual_nd, out=absres).mean(axis=(0, 1, 2))
            res[3] /= b.r_mid_nd
            return res

        residual = sum(_block_residual(b) for b in self) / len(self)

        mdot, ho, s = [], [], []
        for up_idx, dn_idx in self.row_station_bid_pid:
            for indices in (up_idx, dn_idx):
                m, h, se = self._station_stats(indices)
                mdot.append(m)
                ho.append(h)
                s.append(se)
        # Throttle monitors come from the throttled outlet, selected by its
        # target rather than by position: patch zero need not be the one
        # carrying it. At most one outlet may be throttled, which
        # ember.solver._validate_throttle enforces at the start of a run. A grid
        # whose outlets all hold a plain pressure leaves the six throttle fields
        # at their zero defaults.
        throttled = [p for p in self.patches.outlet if p.mdot_target is not None]
        return ConvergenceStep(
            residual=residual,
            mdot=np.array(mdot),
            ho=np.array(ho),
            s=np.array(s),
            **(throttled[0].get_throttle_stats() if throttled else {}),
        )

    def get_r_ref(self):
        """Calculate reference radial coordinates for each row of blocks.

        For each element in Grid.rows, calculates the maximum and minimum r
        coordinates across all blocks, then stores the mean value in Grid.r_ref
        as a numpy array with the same length as rows.
        """
        if len(self) == 0:
            self.r_ref = np.array([], dtype=np.float32)
            return

        r_mins = [np.min(b.r) for row in self.rows for b in row]
        r_maxs = [np.max(b.r) for row in self.rows for b in row]
        return np.mean([r_mins, r_maxs], axis=0).astype(np.float32)

    def accumulate_avg(self, n_step_avg):
        """Add the current conserved field into the running time-average.

        Accumulates each block's ``conserved_nd / n_step_avg`` into its
        :attr:`~ember.block.Block.conserved_avg_nd` buffer via the Fortran kernel. Called
        once per step over the final ``n_step_avg`` steps of a march, this
        builds the mean of the converged limit cycle. The buffer is a read-only
        cached array, so its ``flags.writeable`` is toggled around the in-place
        kernel write (mirrors :meth:`update_sources`).

        """
        for block in self:
            avg = block.conserved_avg_nd
            avg.flags.writeable = True
            ember.fortran.accumulate_avg(block.conserved_nd, avg, n_step_avg)
            avg.flags.writeable = False

    def add_polar_source(self):
        """Add the polar source onto the body force on every block, alone.

        The polar half of :meth:`update_timestep` with ``add_sources=True``,
        for a source refresh step that holds ``dt_vol_nd`` (see
        :attr:`~ember.solver.Solver.n_step_dt`). Pass it exactly when
        :meth:`update_sources` has just rebuilt the viscous part, as for
        ``add_sources``. It does not touch the SFD filter, so the solver allows
        it only at zero gain.
        """
        for block in self:
            # A no-op if current; see update_timestep.
            block.update_primitive()
            f_body = block.F_body_nd
            f_body.flags.writeable = True
            ember.fortran.set_polar_source(
                cons=block.conserved_nd,
                r=block.r_nd,
                p=block.P_nd,
                p_offset=block.P_offset_nd,
                vol=block.vol_nd,
                f_body=f_body,
            )
            f_body.flags.writeable = False

    def align_cart_unstr(self, xyz, merged=False):
        r"""Map an unstructured Cartesian point cloud onto this grid's nodes.

        Detects the coordinate permutation and sign flips that bring ``xyz``
        into the grid's own Cartesian frame, then locates each grid node within
        the cloud, returning the index correspondence between the two.

        This is the same alignment performed internally by
        :meth:`set_conserved_cart_unstr` and :meth:`set_primitive_cart_unstr`.
        It is exposed separately so that data can also be sent *out* to an
        unstructured solver on the same correspondence -- for example
        scattering :attr:`~ember.block.Block.wdist` into an external solver's
        node array.

        Parameters
        ----------
        xyz : array_like, shape (N, 3)
            Cartesian coordinates :math:`(x, y, z)`, where ``N`` must equal
            :attr:`size` unless `merged`.
        merged : bool, optional
            The cloud holds each set of coincident grid nodes once, as an
            unstructured mesh does where blocks meet, so ``N`` may be less than
            :attr:`size` and several nodes map to one point. Every point must
            then be the match of at least one node. Default False.

        Returns
        -------
        perm : tuple of int
            Permutation mapping the input's axes onto the grid's.
        signs : tuple of int
            Sign applied to each permuted axis, each ``+1`` or ``-1``.
        block_indices : list of ndarray
            One index array per block, of that block's shape, giving the row of
            ``xyz`` that each node of the block corresponds to.

        Raises
        ------
        ValueError
            If no transformation aligns the cloud with the grid to tolerance, or,
            if `merged`, leaves no point of the cloud unmatched.

        Examples
        --------
        Transfer a nodal field out to the unstructured ordering:

        >>> perm, signs, block_indices = grid.align_cart_unstr(xyz)  # doctest: +SKIP
        >>> out = np.empty(xyz.shape[0])  # doctest: +SKIP
        >>> for block, ind in zip(grid, block_indices):  # doctest: +SKIP
        ...     out[ind.flatten()] = block.wdist.flatten()  # doctest: +SKIP
        """
        return self._align_cartesian(xyz, merged)

    @util.profile
    def apply_bconds(self):
        """Apply all boundary conditions across the grid once.

        Imposes the physical inlet, outlet, and mixing patch conditions on
        every block, interpolates the flow field across non-matching
        interfaces, then averages it across periodic boundaries.

        """
        # No mixing-plane exchange here: it is a target update, not a boundary
        # application, so it belongs once per outer step in update_bconds
        # alongside the reference state its patches freeze there. Running it
        # here as well relaxed the target once per Runge-Kutta substage, which
        # made the effective rate scale with n_stage and let the target chase
        # intermediate stage states that are not a solution at any time level.

        for block in self:
            for patch in block.patches.inlet:
                patch.apply()
            for patch in block.patches.outlet:
                patch.apply()
            for patch in block.patches.mixing:
                patch.apply()

        # Non-matching interfaces before the periodic seams, so a node shared
        # by both ends up periodic-consistent.
        self.connectivity.nonmatch.apply()

        # Close the point-matched periodic seams last.
        self.connectivity.periodic.apply()

    def apply_guess_meridional(self, block_guess, refine_factor=1, snap=True):
        """Apply a circumferentially uniform flow field guess.

        Uses a 1D meridional block as initial guess, interpolating flow
        properties to all blocks in the grid using nearest-neighbor search in
        the (x, r) meridional plane. Optionally refines the guess using
        curvilinear arc-length coordinates for improved interpolation quality.

        Parameters
        ----------
        block_guess : Block
            Block containing the 1D guess flow field with shape (ni,).
            Use block_guess.squeeze() first if your block has singleton dimensions.
        refine_factor : int, optional
            Refinement factor for the guess block (default=1, no refinement).
            If > 1, the guess is interpolated along curvilinear arc length,
            providing a denser point cloud and smoother results.
        snap : bool, optional
            Align the velocity with the ``i`` grid lines wherever a block's two
            ``k`` faces differ in guessed pressure (default True). Right for a
            passage whose ``i`` runs downstream; wrong for blocks whose ``i``
            runs across the pitch or round a blade, where it sets the sign of
            ``Vt`` from the grid direction.

        Raises
        ------
        ValueError
            If block_guess does not have shape (ni,)
        """
        # Validate that block_guess is 1D
        if len(block_guess.shape) != 1:
            raise ValueError(
                f"block_guess must be 1D with shape (ni,), got shape={block_guess.shape}. "
                f"Use block_guess.squeeze() to remove singleton dimensions."
            )

        # Extract 1D coordinates and conserved variables
        x_guess = block_guess.x
        r_guess = block_guess.r
        conserved_guess = block_guess.conserved  # Shape (ni, 5)

        # Compute curvilinear arc-length coordinate
        dx = np.diff(x_guess)
        dr = np.diff(r_guess)
        ds = np.sqrt(dx**2 + dr**2)
        s_guess = np.concatenate([[0.0], np.cumsum(ds)])

        # Apply refinement if requested
        if refine_factor > 1:
            # Resample arc length using util.resample
            s_refined, _ = util.resample(refine_factor, s_guess)

            # Linearly interpolate coordinates as functions of s
            x_refined = np.interp(s_refined, s_guess, x_guess)
            r_refined = np.interp(s_refined, s_guess, r_guess)

            # Linearly interpolate each conserved variable as function of s
            conserved_refined = np.stack(
                [
                    np.interp(s_refined, s_guess, conserved_guess[:, i])
                    for i in range(5)
                ],
                axis=-1,
            )  # Shape (ni*refine_factor, 5)
        else:
            x_refined = x_guess
            r_refined = r_guess
            conserved_refined = conserved_guess

        # Build KDTree from refined meridional coordinates
        xr_refined = np.stack([x_refined, r_refined], axis=-1)
        kdtree = KDTree(xr_refined)

        # Scalar mean pressure over the guess, used as normalisation for blade loading check
        P_guess_mean = np.mean(block_guess.P)

        # Apply to each block
        for block in self:
            # Copy metadata
            block.set_fluid(block_guess.fluid)

            # Find nearest neighbors
            shape_block = block.shape
            x_block = block.x.reshape(-1)
            r_block = block.r.reshape(-1)
            xr_block = np.stack([x_block, r_block], axis=-1)
            _, ind_nearest = kdtree.query(xr_block)

            # Interpolate and set conserved variables
            conserved_interp = conserved_refined[ind_nearest].reshape(*shape_block, 5)
            block.set_conserved(conserved_interp)

            # Snap velocities to i-direction gridlines in blade passages.
            # A blade passage is detected pointwise in (i,j) by a pressure
            # difference across the k-faces exceeding 1e-4 of the guess mean.
            P_k0 = block.P[:, :, 0]
            P_km1 = block.P[:, :, -1]
            loaded = np.abs(P_k0 - P_km1) / P_guess_mean > 1e-4  # (ni, nj) bool
            loaded &= snap

            if np.any(loaded):
                # i-direction unit vector in (x, r) space — centred diffs,
                # one-sided at boundaries.  Shape: (ni, nj, nk).
                x3 = block.x
                r3 = block.r
                dx = np.gradient(x3, axis=0)
                dr = np.gradient(r3, axis=0)
                ds = np.sqrt(dx**2 + dr**2)
                lx = dx / ds  # (ni, nj, nk)
                lr = dr / ds  # (ni, nj, nk)

                # i-direction unit vector in (x, rt) space
                rt3 = block.r * block.t
                drt = np.gradient(rt3, axis=0)
                ds_xrt = np.sqrt(dx**2 + drt**2)
                lrt = drt / ds_xrt  # (ni, nj, nk)

                # Broadcast loaded mask over k
                mask = loaded[
                    :, :, np.newaxis
                ]  # (ni, nj, 1) -> broadcasts to (ni, nj, nk)

                # --- Meridional snap: preserve Vm, align (Vx, Vr) with (lx, lr) ---
                Vx = block.Vx.copy()
                Vr = block.Vr.copy()
                Vm = Vx * lx + Vr * lr  # signed projection onto i-gridline
                Vx_snapped = np.where(mask, Vm * lx, Vx)
                Vr_snapped = np.where(mask, Vm * lr, Vr)
                block.set_Vx(Vx_snapped)
                block.set_Vr(Vr_snapped)
                block.set_Vt(block.Vt)

                # --- Tangential snap: preserve |Vt|, sign from lrt ---
                Vt = block.Vt.copy()
                Vt_snapped = np.where(mask, np.abs(Vt) * np.sign(lrt), Vt)
                block.set_Vt(Vt_snapped)

            # Set turbulent viscosity to mean value
            block.set_mu_turb(np.full(shape_block, np.mean(block_guess.mu)))

    def apply_guess_quasi3d(self, block_guess):
        """Apply quasi-3D flow field guess by interpolating between two meridional planes.

        Uses two 2D meridional faces as boundary conditions on the low- and
        high-theta k-faces of each block, then linearly interpolates conserved
        variables across k as a function of the circumferential coordinate theta.

        Parameters
        ----------
        block_guess : Block, shape (ni, nj, 2)
            A single block whose k=0 face is the low-theta meridional plane and
            k=1 face is the high-theta meridional plane. i is streamwise, j is
            radial.

        Raises
        ------
        ValueError
            If block_guess does not have shape (ni, nj, 2).
        """
        if block_guess.ndim != 3 or block_guess.shape[2] != 2:
            raise ValueError(
                f"block_guess must have shape (ni, nj, 2), got shape={block_guess.shape}."
            )

        # Build one KDTree per boundary face from flattened (x, r) coordinates
        def _build_kdtree(face):
            # face: Block slice of shape (ni, nj)
            xr = np.stack([face.x.ravel(), face.r.ravel()], axis=-1)
            return KDTree(xr), face.conserved.reshape(-1, 5)

        kdtree_lo, conserved_lo_pts = _build_kdtree(block_guess[:, :, 0])
        kdtree_hi, conserved_hi_pts = _build_kdtree(block_guess[:, :, 1])

        mu_mean = 0.5 * (
            np.mean(block_guess[:, :, 0].mu) + np.mean(block_guess[:, :, 1].mu)
        )
        P_guess_mean = 0.5 * (
            np.mean(block_guess[:, :, 0].P) + np.mean(block_guess[:, :, 1].P)
        )

        for block in self:
            block.set_fluid(block_guess.fluid)

            ni, nj, nk = block.shape
            t_k0 = block.t[:, :, 0].mean()
            t_km1 = block.t[:, :, -1].mean()

            if t_k0 <= t_km1:
                k_lo, k_hi = 0, -1
            else:
                k_lo, k_hi = -1, 0

            # Interpolate each guess line onto the corresponding k-face using
            # nearest-neighbour lookup in (x, r), matching apply_guess_meridional.
            def _interp_face(kdtree, conserved_pts, k_idx):
                x_face = block.x[:, :, k_idx].reshape(-1)
                r_face = block.r[:, :, k_idx].reshape(-1)
                xr_face = np.stack([x_face, r_face], axis=-1)
                _, ind = kdtree.query(xr_face)
                return conserved_pts[ind].reshape(ni, nj, 5)

            conserved_face_lo = _interp_face(kdtree_lo, conserved_lo_pts, k_lo)
            conserved_face_hi = _interp_face(kdtree_hi, conserved_hi_pts, k_hi)

            # Theta at the two k-boundary faces, shape (ni, nj)
            t_lo = block.t[:, :, k_lo]  # low-theta face
            t_hi = block.t[:, :, k_hi]  # high-theta face

            # Linearly interpolate across all k at once.
            # block.t shape: (ni, nj, nk); w shape: (ni, nj, nk)
            t_all = block.t  # (ni, nj, nk)
            denom = (t_hi - t_lo)[:, :, np.newaxis]  # (ni, nj, 1)
            w = (t_all - t_lo[:, :, np.newaxis]) / denom  # (ni, nj, nk)

            # conserved_face_lo/hi: (ni, nj, 5) -> (ni, nj, 1, 5) for broadcast
            c_lo = conserved_face_lo[:, :, np.newaxis, :]  # (ni, nj, 1, 5)
            c_hi = conserved_face_hi[:, :, np.newaxis, :]  # (ni, nj, 1, 5)
            w4 = w[:, :, :, np.newaxis]  # (ni, nj, nk, 1)

            conserved_block = (1.0 - w4) * c_lo + w4 * c_hi  # (ni, nj, nk, 5)

            block.set_conserved(conserved_block)

            P_k0 = block.P[:, :, 0]
            P_km1 = block.P[:, :, -1]
            loaded = np.abs(P_k0 - P_km1) / P_guess_mean > 1e-4

            if np.any(loaded):
                dx = np.gradient(block.x, axis=0)
                dr = np.gradient(block.r, axis=0)
                drt = np.gradient(block.r * block.t, axis=0)
                ds = np.sqrt(dx**2 + dr**2 + drt**2)
                lx = dx / ds
                lr = dr / ds
                lrt = drt / ds

                mask = loaded[:, :, np.newaxis]

                Vx = block.Vx.copy()
                Vr = block.Vr.copy()
                Vt = block.Vt.copy()
                V_i = Vx * lx + Vr * lr + Vt * lrt  # speed along i-direction
                Vx_snapped = np.where(mask, V_i * lx, Vx)
                Vr_snapped = np.where(mask, V_i * lr, Vr)
                Vt_snapped = np.where(mask, V_i * lrt, Vt)
                block.set_Vx(Vx_snapped)
                block.set_Vr(Vr_snapped)
                block.set_Vt(Vt_snapped)

            block.set_mu_turb(np.full((ni, nj, nk), mu_mean))

    def calculate_wdist(self, limit_pitch=np.inf, ignore_inviscid=False):
        """
        This method creates a pitchwise-repeated grid to include neighboring passages,
        extracts all wall nodes from the repeated blocks, builds a KDTree for efficient
        nearest neighbor search, and calculates the distance from each node to the
        nearest wall surface.

        Parameters
        ----------
        limit_pitch : float, optional
            Cap the wall distance at ``limit_pitch`` times each row's reference
            blade pitch (``2*pi*r_ref/Nb``). This bakes the mixing-length limit
            directly into the stored wall distance, so downstream turbulence
            models need no separate cap. Defaults to ``np.inf`` (no limit).
        ignore_inviscid : bool, optional
            Leave :py:class:`~ember.patch.InviscidPatch` faces out of the walls
            distance is measured to. A slip wall grows no boundary layer, so a
            turbulence model should not be damped near one. Defaults to
            ``False``, which counts them as walls like any other solid face.

        Examples
        --------
        >>> grid = Grid([block1, block2])
        >>> # Wall distances are now available as block.wdist for each block
        """
        if len(self) == 0:
            return  # No blocks to process

        for row in self.rows:
            _calculate_wdist_row(row, limit_pitch, ignore_inviscid)

    def check_nan(self):
        """Scan every block for NaN density or non-positive pressure; report the first bad block.

        Cheap enough to call each solver step: the density component
        ``conserved_nd[..., 0]`` is inspected, since a NaN in any conserved
        variable propagates into density within a step through the
        pressure/flux coupling. On the duct smoke test this costs ~0.5% of a
        single full-field residual evaluation.

        Pressure is checked as well, because it can go non-positive a step or
        more before anything is NaN: an energy that has fallen below the kinetic
        energy is still a finite density. That check reads
        :attr:`~ember.block.Block.P_nd` after filling the primitive cache, as
        the other consumers of it in the step do, so it costs one reduction and
        leaves the cache current for them.

        Raises
        ------
        DivergenceError
            If any block contains a NaN density or a non-positive pressure. The
            message names the first such block (index and label), the
            ``(i, j, k)`` node bounding box of the bad region, and which of the
            six boundary faces it touches -- enough to tell a boundary-seeded
            blow-up from an interior one. The conserved field is left untouched
            so it can be inspected.
        """
        for iblock, block in enumerate(self):
            rho = block.conserved_nd[..., 0]
            # Scalar screen first: max propagates NaN, so this is exactly
            # isnan(rho).any() without materialising the full boolean mask --
            # a 1 MB temporary per step at 1M cells, on a path that passes
            # every time. Infinities are deliberately not caught. The mask is
            # built below only once it is known to be non-empty, where the
            # bounding box needs it anyway.
            if np.isnan(rho.max()):
                raise DivergenceError(
                    f"NaN in conserved_nd density of block {iblock} "
                    f"({block.label!r}): {_where(block, np.isnan(rho))}"
                )

            # Then pressure, which can go non-positive while density is still
            # finite. See Grid.update_residual: fill the primitive cache at the
            # point of consumption; a no-op if already current. min() propagates
            # NaN, so the one comparison catches both.
            block.update_primitive()
            P = block.P_nd
            if not P.min() > 0.0:
                bad = ~(P > 0.0)
                raise DivergenceError(
                    f"Non-positive pressure in block {iblock} ({block.label!r}): "
                    f"min P_nd {float(np.nanmin(P)):.4g}, {_where(block, bad)}"
                )

    def copy(self, keep_patches=True):
        """Create a deep copy of the grid with copied blocks.

        Returns
        -------
        Grid
            New Grid instance containing copies of all blocks.

        Example
        -------
        >>> grid_copy = grid.copy()
        >>> grid_copy[0].conserved[...] = 0  # Does not affect original grid
        """
        return Grid([b.copy(keep_patches) for b in self])

    def finalise_average(self):
        """Commit the accumulated time-average as the solution.

        Copies each block's :attr:`~ember.block.Block.conserved_avg_nd` into :attr:`~ember.block.Block.conserved_nd`,
        refreshes the conserved-dependent caches, then re-zeros the accumulator
        so any subsequent averaging window starts clean.

        """
        for block in self:
            block.conserved_nd[...] = block.conserved_avg_nd
            block.update_cached_conserved()
            avg = block.conserved_avg_nd
            avg.flags.writeable = True
            avg.fill(0.0)
            avg.flags.writeable = False

    def interp_from_arrays(self, arrays):
        """Interpolate a flow field onto this grid from plain arrays.

        For a field that arrives without a mesh around it -- read back from a
        file, say. Nothing is materialised on the source side, and with no
        patch layout to align to the mapping simply runs end to end in index
        space.

        Parameters
        ----------
        arrays : sequence
            One entry per block, each a sequence of arrays matching
            :data:`ember.block_util.STATE`.

        """
        if len(arrays) != len(self):
            raise ValueError(
                f"Got {len(arrays)} block(s) of arrays for a grid of {len(self)}."
            )
        for tgt_block, block_arrays in zip(self, arrays):
            ember.block_util.interp_from_arrays(tgt_block, block_arrays)

    def interp_from_grid(self, src):
        """Interpolate the solution from another grid onto this one.

        Assumes the source grid has the same block topology as this one, but
        possibly a different resolution. Each block is interpolated in index
        space, which is exact for linear functions on a uniform grid only, and
        which holds patch boundaries where they started.

        The state is transferred as pressure, temperature and velocity, so the
        two grids may carry different fluids -- different reference scales, and
        different entropy and energy datums -- with no conversion needed.

        Parameters
        ----------
        src : Grid
            Source Grid providing the solution.

        """
        for tgt_block, src_block in zip(self, src):
            ember.block_util.interp_from_grid(tgt_block, src_block)

    def resample(self, factors, mult=1):
        """Resample all blocks, returning a new Grid at the new resolution.

        Each block keeps the nodes at its ends and patch boundaries, and shares
        the rest out between the segments those cut it into. Two blocks that
        meet node for node across a periodic or cusp interface must be cut into
        the same segments along it, or the shares differ and the nodes no
        longer meet: so a block's critical indices are first carried across
        every such interface onto its neighbour, and on through the grid until
        none is new.

        Parameters
        ----------
        factors : float or tuple of 3 floats
            Resampling factor, or one per index direction.
        mult : int, optional
            Give each segment a multiple of this many cells, the nearest to its
            span times the factor and at least `mult`, so that multigrid can
            halve every block however the factor divides; eight keeps three
            levels on a grid whose segments are all multiples of eight. One,
            the default, rounds to the nearest cell.
        """
        crit = _resample_crit(self)
        return Grid(
            [ember.block_util.resample(b, factors, c, mult) for b, c in zip(self, crit)]
        )

    @util.profile
    def smooth(self, sf4, sf2, adaptive=False, sf2_T=None):
        """Apply blended 2nd/4th-order artificial dissipation to every block.

        Both kernels share one stencil family and one set of biased boundary
        closures, so ``sf4`` and ``sf2`` mean the same thing either way and a
        run can be switched over without retuning them.

        Parameters
        ----------
        sf4 : float
            Fourth-difference smoothing factor.
        sf2 : float
            Second-difference smoothing factor. Constant everywhere when
            ``adaptive`` is False; the *ceiling* a JST shock sensor scales when
            it is True.
        adaptive : bool
            Use the sensor-driven kernel. ``sf2`` is the pressure sensor
            weight, and the temperature sensor weight too unless ``sf2_T`` is
            given, and the fourth-order factor is clipped against the sensor as
            ``max(sf4 - sf2n, 0)``, so the fourth-order term switches off
            inside a shock.

            Costs two nodal sensor passes over
            :attr:`~ember.block.Block.P_nd` and
            :attr:`~ember.block.Block.T_nd`, and nothing else: both are cache
            hits here. ``update_timestep`` fills the primitive cache every step
            just before the integrator, and the integrator overwrites
            ``conserved_nd`` in place without bumping the conserved versions --
            the march flushes them at the top of the *next* step. So the sensor
            is evaluated on the state as it stood before the integrator ran,
            one step behind the state being smoothed. That lag is deliberate
            and it is what makes the sensor free; it matters only where a
            feature moves an appreciable distance in one step.
        sf2_T : float, optional
            Temperature sensor weight for the adaptive kernel, ``sf2`` when
            omitted; zero senses on pressure alone. Ignored when ``adaptive``
            is False.
        """
        for block in self:
            ni, nj, nk = block.conserved_nd.shape[:3]
            if adaptive:
                # Sensor factors (3 directions) and the accumulated delta.
                sf2n, dx = util.carve_view(block.scratch, (ni, nj, nk, 3), (ni, nj, nk))
                ember.fortran.smooth3d_adaptive(
                    x=block.conserved_nd,
                    p=block.P_nd,
                    t=block.T_nd,
                    sf4=sf4,
                    sf2p=sf2,
                    sf2t=sf2 if sf2_T is None else sf2_T,
                    sf2n=sf2n,
                    dx=dx,
                )
            else:
                # Rolling k-plane buffer for the in-place sweep: min(6,nk)
                # planes (five held for the high-k biased stencils, plus the
                # two-plane writeback lag), carved zero-copy from the block
                # scratch.
                kr = min(6, nk)
                ember.fortran.smooth3d_const(
                    x=block.conserved_nd,
                    sf4=sf4,
                    sf2=sf2,
                    xs=util.carve_view(block.scratch, (ni, nj, kr)),
                )

    def snap_periodic(self):
        r"""Make the coordinates of periodically paired nodes agree exactly.

        Periodic patches pair within a tolerance, so nodes that a mesher meant
        to coincide, across an interface between blocks or a pitch apart
        across a passage's periodic faces, may differ by more than round-off.
        Every set of nodes the pairs join, including the corners where several
        patches meet, takes the mean of its members' :math:`(x, r)`, and the
        mean of their :math:`\theta` once each is moved onto the same pitch.
        Each member then takes that :math:`\theta` back with its own whole
        number of pitches added. Afterwards :math:`x` and :math:`r` agree
        exactly, and :math:`\theta` to within the float32 rounding of adding
        the pitches.

        Only nodes on paired periodic patches move, and by no more than the
        tolerance they were paired within. Cusp, mixing and non-matching
        patches are left alone. The grid is modified in place.

        Returns
        -------
        float
            The furthest any node moved [m], measured as
            :math:`\sqrt{\delta x^2 + \delta r^2 + (r\,\delta\theta)^2}`;
            zero if there are no pairs.
        """
        blocks = list(self)
        offset = np.concatenate([[0], np.cumsum([b.size for b in blocks])])

        # Global node ids, i fastest within each block as the data is stored,
        # of every node and the node it is paired with
        a, b = [], []
        pairs = self.connectivity.periodic._compute_pairs(strict=False)
        for (bid, pid), ((obid, opid), (perm, flip)) in pairs.items():
            src = self[bid].patches[pid].get_ijk_node().reshape(-1, 3)
            tgt = util.apply_perm_flip(
                self[obid].patches[opid].get_ijk_node(), perm, flip
            ).reshape(-1, 3)
            a.append(
                offset[bid]
                + np.ravel_multi_index(tuple(src.T), blocks[bid].shape, order="F")
            )
            b.append(
                offset[obid]
                + np.ravel_multi_index(tuple(tgt.T), blocks[obid].shape, order="F")
            )
        if not a:
            return 0.0
        a = np.concatenate(a)
        b = np.concatenate(b)

        # Label every node with the least id joined to it, through any chain
        # of pairs, by passing the least label across each pair until none
        # changes
        label = np.arange(offset[-1])
        while True:
            least = np.minimum(label[a], label[b])
            new = label.copy()
            np.minimum.at(new, a, least)
            np.minimum.at(new, b, least)
            new = new[new]
            if np.array_equal(new, label):
                break
            label = new

        # Coordinates of every paired node, in double precision
        nodes = np.unique(np.concatenate([a, b]))
        bid = np.searchsorted(offset, nodes, side="right") - 1
        xrt = np.empty((nodes.size, 3))
        pitch = np.empty(nodes.size)
        for ib in np.unique(bid):
            m = bid == ib
            flat = blocks[ib].xrt.reshape(-1, 3, order="F")
            xrt[m] = flat[nodes[m] - offset[ib]]
            pitch[m] = blocks[ib].pitch

        # Each set's least node is its reference: move every member onto the
        # reference's pitch, average, and move each back by its own pitches
        _, group = np.unique(label[nodes], return_inverse=True)
        ref = np.searchsorted(nodes, label[nodes])
        n_pitch = np.round((xrt[:, 2] - xrt[ref, 2]) / pitch)
        t_ref = xrt[:, 2] - n_pitch * pitch
        count = np.bincount(group)
        mean = np.column_stack(
            [
                np.bincount(group, weights=v) / count
                for v in (xrt[:, 0], xrt[:, 1], t_ref)
            ]
        )
        snapped = mean[group]
        snapped[:, 2] += n_pitch * pitch

        moved = np.sqrt(
            (snapped[:, 0] - xrt[:, 0]) ** 2
            + (snapped[:, 1] - xrt[:, 1]) ** 2
            + (xrt[:, 1] * (snapped[:, 2] - xrt[:, 2])) ** 2
        ).max()

        for ib in np.unique(bid):
            m = bid == ib
            block = blocks[ib]
            idx = np.unravel_index(nodes[m] - offset[ib], block.shape, order="F")
            x, r, t = (
                np.array(v, dtype=np.float64) for v in (block.x, block.r, block.t)
            )
            x[idx], r[idx], t[idx] = snapped[m, 0], snapped[m, 1], snapped[m, 2]
            block.set_x(x)
            block.set_r(r)
            block.set_t(t)

        return float(moved)

    @util.profile
    def update_bconds(self, freeze=False, cfl=1.0):
        """Refresh boundary-condition targets across the grid once.

        Advances the slowly-varying BC state that the per-substep
        :meth:`apply_bconds` then imposes: exchanges mixing-plane data,
        snapshots the inlet pressure datum, and re-derives the outlet
        throttle/spanwise pressure target. Should be called once per outer
        timestep, before the Runge-Kutta stages.

        When ``freeze`` is True the targets are held stationary -- the mixing
        exchange and the outlet target re-derivation are skipped -- so an
        averaging window sees a fixed boundary. The ``update_soln`` snapshots
        still run so backflow density relaxation stays anchored to the current
        step.

        ``cfl`` is handed straight to
        :meth:`ember.patch.OutletPatch.update_target`, which weights a mass
        flow throttle's integral by it so one gain holds across a CFL sweep. It
        is passed per call rather than held on the patch so that it is always
        the number the march is running at; the default of 1 integrates per
        call, for a grid stepped by hand.

        """
        if not freeze:
            self.connectivity.mixing.exchange()

        # Every characteristic patch takes update_soln to refresh the frozen
        # mean state its Jacobians and characteristic split are built on, then
        # advance for the one under-relaxed step of the condition itself. Both
        # belong here rather than in apply_bconds: Giles bounds that step per
        # timestep, so taking it per Runge-Kutta stage would scale it with the
        # stage count. apply() imposes the result every stage.
        for block in self:
            for patch in block.patches.inlet:
                patch.update_soln()
                patch.advance()
            # The mixing plane takes update_soln too: without it apply() would
            # compute the reference once and hold it for the whole run, leaving
            # the plane linearised about the initial guess and unable to notice
            # a station reversing. Outside the freeze gate, like the inlet and
            # outlet snapshots and for the same reason. It takes no
            # update_target: both sides take their target from the exchange,
            # not from a prescribed level plus a spanwise adjustment.
            for patch in block.patches.mixing:
                patch.update_soln()
                patch.advance()
            for patch in block.patches.outlet:
                patch.update_soln()
                if not freeze:
                    patch.update_target(cfl)
                patch.advance()

    def update_cached_conserved(self):
        """Refresh conserved-dependent caches on every block.

        Fans :meth:`~ember.block.Block.update_cached_conserved` out across the grid, forcing
        each block's cached properties keyed on the conserved variables to
        recompute on next access. Needed after writing ``conserved_nd`` directly
        (bypassing the setters), e.g. the explicit time march.

        """
        for block in self:
            block.update_cached_conserved()

    @util.profile
    def update_residual(self, sf=0.0):
        """Rebuild the unintegrated net-flow residual on every block.

        Fans the fused ``set_residual`` kernel across the grid, writing each
        block's ``residual_nd`` from its frozen P/T cache, face areas, and body
        force. Purely per-block (no inter-block exchange), so it simply loops.

        Optional post-processing runs in place on each block's residual:
        implicit residual smoothing (``sf``).

        .. note::
           A negative-feedback change limiter (multall's ``DAMP``) used to run
           here, ahead of the smoother, soft-clipping cells whose per-step
           change was a large outlier against the per-variable block mean. It
           was removed: normalising by the running mean made it a
           solution-dependent per-cell gain that never switched off, and
           applying it to the residual broke the telescoping the multigrid
           box-sum restriction relies on. Measured on the clustered duct at
           ``cfl=3.0``, ``fac_mgrid=0.4``, ``n_levels=3``: the same case
           converged 2.59 decades undamped, converged 2.57 decades damped with
           multigrid OFF, and diverged within 25 convergence records with both
           on. It also roughly doubled the time to settle where it did work
           (step 1975 against 975). Reduce ``cfl`` or ``fac_mgrid`` for
           robustness instead -- both are uniform scalars, so neither creates
           a gain field nor disturbs the restriction.

        Parameters
        ----------
        sf : float, optional
            Implicit residual-smoothing (IRS) coefficient (epsilon). ``0`` (the
            default) disables IRS; ``> 0`` applies the exact factored-tridiagonal
            smoother to each block via ``smooth_residual_tri_tiled``. IRS damps
            high-frequency residual content so the explicit march tolerates a
            higher CFL; because it acts only on the residual (which vanishes at
            convergence) it does not change the steady-state solution. Per-block
            only: block/periodic interfaces are treated as zero-gradient. Borrows
            ``block.scratch`` as its work buffer -- free at this point, since
            ``set_residual`` stages its face flows further into the arena and
            the march reuses the head of ``scratch`` only afterwards.

        """
        for block in self:
            # Fill the primitive cache in two fused passes rather than letting
            # the five properties below pull it lazily, one numpy pass at a
            # time (Block.update_primitive). Called here, at the point of
            # consumption, so it cannot go stale; a no-op if already current.
            block.update_primitive()
            i_cusp_start, i_cusp_end = block.i_cusp
            j_cusp_start, j_cusp_end = block.j_cusp
            ni, nj, nk = block.shape
            # Rolling face-flow buffers for the fused k-tiled residual: a
            # k-face plane pair and three rows (one i, two alternating j),
            # borrowed zero-copy from the leading block.scratch storage.
            # planes takes one padding j-row exactly when its component
            # stride ni*nj*4 bytes would be a whole page multiple, so the
            # k-accumulate's component streams never 4K-alias (see
            # set_residual; the pad measurably hurts blocks it cannot help).
            kb = min(_KB_SLAB, nk - 1)
            njp = nj + 1 if (ni * nj) % 1024 == 0 else nj
            # From the arena directly. This is a different phase from the
            # viscous pass, so it reuses the same span the tau/q volume had --
            # which is the point of the arena, and is safe only because the
            # two are never live together.
            planes, rows = util.carve_view(block.scratch, (ni, njp, 5, 2), (ni, 5, 3))
            block.residual_nd.flags.writeable = True
            ember.fortran.set_residual(
                cons=block.conserved_nd,
                p=block.P_nd,
                p_offset=block.P_offset_nd,
                r=block.r_nd,
                omega=block.Omega_nd,
                dai=block.dAi_nd,
                daj=block.dAj_nd,
                dak=block.dAk_nd,
                du=block.residual_nd,
                f_body=block.F_body_nd,
                planes=planes,
                rows=rows,
                **block.ijk_wall_conv,
                i_cusp_start=i_cusp_start,
                i_cusp_end=i_cusp_end,
                j_cusp_start=j_cusp_start,
                j_cusp_end=j_cusp_end,
                kb=kb,
                njp=njp,
                ni=ni,
                nj=nj,
                nk=nk,
            )
            if sf > 0.0:
                # Exact factored-tridiagonal IRS (Jameson ADI): a direct
                # solve. Scratch is just the Thomas coefficients, 2*(nci+ncj+nck)
                # floats; carve a 1D leading view of block.scratch (nodal
                # (ni,nj,nk,5), vastly oversized). Free here: set_residual
                # does not touch it and the march reuses it only after this
                # returns.
                nwork = 2 * ((ni - 1) + (nj - 1) + (nk - 1))
                ember.fortran.smooth_residual_tri_tiled(
                    du=block.residual_nd,
                    sf=sf,
                    work=util.carve_view(block.scratch, (nwork,)),
                    ni=ni,
                    nj=nj,
                    nk=nk,
                )
            block.residual_nd.flags.writeable = False

    @util.profile
    def update_sources(self, inviscid, wall_law="fit"):
        """Zero and rebuild the body force on every block of this grid level.

        Zeroes each ``block.F_body_nd`` and assembles into it the viscous shear
        stresses (unless ``inviscid``). That is only the first half of the body
        force: the polar source and the optional SFD force are cell sources,
        added by the :meth:`update_timestep` that follows with
        ``add_sources=True``, from cell averages that kernel already forms.
        ``F_body_nd`` is complete, and fit for :meth:`update_residual`, only
        after both.

        The viscous calculation is phased across the whole grid: every block's
        BOUNDARY tau/q is computed first, then a single periodic seam exchange
        runs over the face buffers, then interior tau/q and the face fluxes are
        produced together in one walk per block. The nodal transport properties
        both kernels read (mu, kappa, cp) are borrowed from each block's scratch
        arena rather than cached on the block, filled in the first phase and
        read back in the second. This keeps the seam consistent
        for block-to-block periodic interfaces, where a per-block exchange would
        read a stale neighbour halo.

        Parameters
        ----------
        inviscid : bool
            Skip the viscous shear-stress/heat-flux terms when True, leaving
            ``F_body_nd`` zeroed.
        wall_law : {"fit", "reichardt"}
            Skin-friction law at no-slip walls; see
            :attr:`ember.solver.Solver.wall_law`.

        """
        # F_body_nd is a read-only cached buffer. Unlock it for the assembly below
        # and re-lock at the end, so consumers (the residual kernels) only ever
        # see an immutable array.
        for block in self:
            block.F_body_nd.flags.writeable = True
            block.F_body_nd.fill(0.0)

        if not inviscid:
            law = ember.block_util._wall_law_code(wall_law)
            # The face buffers are pure scratch (always writeable); no locking
            # needed. First viscous phase: tau/q on the boundary SHELL only
            # (Pr_turb fixed at 1.0 for the grid march; mixing-length vorticity
            # always evaluated absolute-frame). Interior tau/q is not computed
            # here at all -- set_visc_force produces it inside its own k walk,
            # into a rolling cell-plane pair that never reaches memory -- so
            # what this phase leaves behind, and all the seam exchange below
            # has to carry, is O(surface).
            for block in self:
                # See Grid.update_residual: fill the primitive cache eagerly
                # (T_nd below is otherwise the access that pays for the whole
                # chain in this method).
                block.update_primitive()
                # The transport trio is borrowed from the arena, not cached on
                # the block: this phase and the face-flux phase below are its
                # only readers in the step, so keeping three nodal volumes
                # allocated for the whole run bought nothing. Filled here and
                # read back there -- across the seam exchange, exactly as the
                # face buffers are -- from the one carve that owns the viscous
                # layout (see ember.block._carve_viscous).
                faces, _, _, _, (mu, kappa, cp) = ember.block._carve_viscous(block)
                block._fill_transport_nd(mu=mu, kappa=kappa, cp=cp)
                ember.fortran.set_tau_q_faces(
                    cons=block.conserved_nd,
                    t=block.T_nd,
                    mu=mu,
                    cp=cp,
                    kappa=kappa,
                    pr_turb=1.0,
                    wdist=block.wdist_nd,
                    fac_lam=block.fac_lam,
                    vol=block.vol_nd,
                    dai=block.dAi_nd,
                    daj=block.dAj_nd,
                    dak=block.dAk_nd,
                    r=block.r_nd,
                    omega_block=block.Omega_nd,
                    f_i1=faces[0],
                    f_ini=faces[1],
                    f_j1=faces[2],
                    f_jnj=faces[3],
                    f_k1=faces[4],
                    f_knk=faces[5],
                    **block.ijk_wall_visc,
                )

            # One seam exchange after all boundary tau/q are fresh (see method
            # docstring). It reads each face buffer's layer 0 and writes its
            # partner's layer 1, so unlike the volume exchange it replaced it
            # is a plain copy needing no temporary.
            self.connectivity.periodic.exchange_faces()

            # Second viscous phase: interior tau/q and the face fluxes in one
            # walk, accumulated into F_body_nd -- see set_visc_force's header
            # comment. The cusp seam is handled inside the kernel, from the
            # two k face buffers.
            for block in self:
                i_cusp_start, i_cusp_end = block.i_cusp
                j_cusp_start, j_cusp_end = block.j_cusp
                # Everything the kernel takes from the arena, from one carve
                # (ember.block._carve_viscous): the six face buffers it reads
                # its halo from, the rolling tau/q cell-plane pair it produces
                # into, and the rolling face-flow planes and rows. All four
                # reach this one call, so carving them together is what makes
                # them disjoint.
                # The transport trio comes back out of the same carve that
                # the boundary phase filled it through.
                faces, tq, planes, rows, (mu, kappa, cp) = ember.block._carve_viscous(
                    block
                )
                # mu_turb is a data-row field the public property serves
                # read-only; grab a writeable view so the kernel can leave the
                # cell-centred mixing-length viscosity in place. Tolerate an
                # uninitialised field on entry since this pass is its producer.
                mu_turb = block._get_data_by_keys(
                    ("mu_turb",), raise_uninit=False, writeable=True
                )
                ember.fortran.set_visc_force(
                    cons=block.conserved_nd,
                    vol=block.vol_nd,
                    dai=block.dAi_nd,
                    daj=block.dAj_nd,
                    dak=block.dAk_nd,
                    omega_block=block.Omega_nd,
                    r=block.r_nd,
                    mu=mu,
                    fvisc=block.F_body_nd[..., 1:],
                    t=block.T_nd,
                    cp=cp,
                    kappa=kappa,
                    pr_turb=1.0,
                    wdist=block.wdist_nd,
                    fac_lam=block.fac_lam,
                    mu_turb=mu_turb,
                    f_i1=faces[0],
                    f_ini=faces[1],
                    f_j1=faces[2],
                    f_jnj=faces[3],
                    f_k1=faces[4],
                    f_knk=faces[5],
                    tq=tq,
                    planes=planes,
                    rows=rows,
                    **block.ijk_wall_visc,
                    **block.Omega_wall_nd,
                    i_cusp_start=i_cusp_start,
                    i_cusp_end=i_cusp_end,
                    j_cusp_start=j_cusp_start,
                    j_cusp_end=j_cusp_end,
                    wall_law=law,
                    # 0: panel width from the kernel's own VISC_JAREA. Nothing
                    # marches with anything else; the argument exists so the
                    # tests can sweep it (see test_viscous_phases_golden).
                    jbw_in=0,
                )
                # The kernel has now populated mu_turb; mark it initialised so
                # later reads through the public property succeed.
                block._versions["mu_turb"] += 1

        for block in self:
            block.F_body_nd.flags.writeable = False

    @util.profile
    def update_timestep(
        self,
        rf,
        fac_visc=1.0,
        add_sources=False,
        gain_filt=0.0,
        cfl=0.0,
        delta_filt=1.0,
    ):
        """Recompute the volumetric time step, and the cell sources, on every block.

        ``dt_vol = 1 / max(lam_conv, lam_diff)``: the largest single-direction
        convective radius ``|V_rel . dA_d| + a*||dA_d||`` or turbulent-diffusion
        radius ``fac_visc * (mu_turb/rho)*max_d||dA_d||^2/vol`` (see
        :func:`set_timestep_sources`). The max, not Blazek's sum, makes the CFL
        number the true 1D Courant limit (~``2*sqrt(2)`` for the 4-stage RK
        march). ``rf`` blends ``rf*new + (1-rf)*old`` (``1.0`` for a fresh
        recompute); ``fac_visc`` (>= 1) tightens the viscous limit.

        The same walk finishes the cell sources, from the cell averages it
        already holds:

        * ``add_sources=True`` adds the polar source and, at nonzero
          ``gain_filt``, the SFD force ``gain_filt * (cons_filt - cons_cell) *
          vol`` onto ``F_body_nd``. Pass it exactly when :meth:`update_sources`
          has just rebuilt the viscous part; otherwise ``F_body_nd`` is held.
        * ``gain_filt != 0`` advances the SFD filter ``conserved_filt_nd`` by
          ``dt * (cons_cell - cons_filt) / delta_filt``, ``dt = cfl * dt_vol *
          vol`` on the ``dt_vol`` just computed. Once per step, whatever the
          source cadence; the force reads the filter before the update.

        This is the lone writer of ``dt_vol_nd``, of ``F_body_nd``'s cell
        sources and of ``conserved_filt_nd``, so it owns their
        ``flags.writeable`` toggles. At zero gain the filter is never touched,
        and so never allocated.

        """
        sfd = gain_filt != 0.0
        for block in self:
            # Fill the primitive cache before the carve below, not lazily
            # through `u_nd` after it. Two reasons, and the ordering is load
            # bearing for both: the lazy path is numpy, so it rebuilds `u` and
            # the kinetic energy a second time in the step after
            # set_primitive_kinematic already made them (materialising a whole
            # nodal velocity volume to do it); and it would fire with `a`
            # already carved, leaving no arena for a kernel fill to use. A
            # no-op if the caches are current, which is the common case.
            block.update_primitive()
            # Acoustic speed, nodal, into block.scratch: this is its only
            # whole-block consumer in the step, so there is nothing to gain
            # from caching a volume that would then sit allocated for the whole
            # run. The arena is free here -- update_sources has finished with
            # the tau/q faces and update_residual has not yet carved its
            # planes -- and one (ni,nj,nk) carve is a fifth of what that phase
            # takes anyway.
            a = util.carve_view(block.scratch, block.shape)
            block.fluid.get_a(block._rho_nd_uninit, block.u_nd, out=a)
            P = block.P_nd
            f_body = block.F_body_nd
            cons_filt = block.conserved_filt_nd if sfd else _NO_FILT
            block.dt_vol_nd.flags.writeable = True
            f_body.flags.writeable = True
            cons_filt.flags.writeable = True
            ember.fortran.set_timestep_sources(
                dt_vol=block.dt_vol_nd,
                a=a,
                cons=block.conserved_nd,
                r=block.r_nd,
                omega=block.Omega_nd,
                dai=block.dAi_nd,
                daj=block.dAj_nd,
                dak=block.dAk_nd,
                # Produced by the viscous pass (set_tau_q_soa, via
                # update_sources), so it is still zero on a grid that has not
                # yet marched -- tolerate it uninitialised. Zero mu_turb makes
                # lam_diff vanish and dt_vol fall back to the convective limit.
                mu_turb=block._get_data_by_keys(("mu_turb",), raise_uninit=False),
                vol=block.vol_nd,
                rf=rf,
                fac_visc=fac_visc,
                p=P,
                p_offset=block.P_offset_nd,
                f_body=f_body,
                cons_filt=cons_filt,
                add_sources=int(add_sources),
                gain_filt=gain_filt,
                cfl=cfl,
                delta_filt=delta_filt,
            )
            block.dt_vol_nd.flags.writeable = False
            f_body.flags.writeable = False
            cons_filt.flags.writeable = False

    def write_emb(self, filename, compress=False):
        """Write grid to EMB binary format file.

        Parameters
        ----------
        filename : str
            Output filename for EMB file
        compress : bool, optional
            If True, compress the file using gzip (default False)

        Raises
        ------
        ValueError
            If grid is empty (contains no blocks)
        """
        if len(self) == 0:
            raise ValueError("Cannot write EMB file: grid contains no blocks")

        # Clear weak block references in all patches before pickling
        # They will be re-established after unpickling
        for block in self:
            for patch in block.patches:
                patch._block_ref = None

        try:
            opener = gzip.open if compress else open
            with opener(filename, "wb") as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            # Restore weak references after pickling
            for block in self:
                for patch in block.patches:
                    patch.attach_to_block(block)

    def write_fvbnd(self, filename, region_id=0):
        """Write boundary conditions in FieldView boundary (.fvbnd) format.

        The FVBND format is used by FieldView to specify boundary regions for
        visualization purposes. See FieldView Reference Manual page 520.

        Parameters
        ----------
        filename : str
            Output filename for FieldView boundary file
        region_id : int, optional
            Region identifier for labeling patches (default 0)

        Raises
        ------
        ValueError
            If grid is empty (contains no blocks)
        """
        # _plot3d.py imports Grid/Block back, so this import must stay lazy
        # to avoid a circular import.
        from ember._plot3d import write_fvbnd  # noqa: PLC0415

        write_fvbnd(self, filename, iregion=region_id)

    def write_plot3d(
        self,
        p3d_filename: str,
        fvbnd_filename: str = None,
        flip_k: bool = True,
        iregion: int = 0,
    ) -> None:
        """Write grid to Plot3D format with optional FVBND boundary file.

        Parameters
        ----------
        p3d_filename : str
            Output filename for Plot3D grid file
        fvbnd_filename : str, optional
            Output filename for FVBND boundary file. If None, no boundary file is written
        flip_k : bool, optional
            Whether to flip the k-axis for proper volume orientation in Pointwise (default True)
        iregion : int, optional
            Region number for labeling in FVBND file (default 0)

        Raises
        ------
        ValueError
            If grid is empty (contains no blocks)
        """
        # _plot3d.py imports Grid/Block back, so this import must stay lazy
        # to avoid a circular import.
        from ember._plot3d import write_plot3d, write_fvbnd  # noqa: PLC0415

        # Write coordinate file
        write_plot3d(self, p3d_filename, flip_k=flip_k)

        # Write boundary file if requested
        if fvbnd_filename is not None:
            write_fvbnd(self, fvbnd_filename, iregion=iregion)

    @property
    def connectivity(self):
        """Get the cached connectivity manager for this grid.

        The manager is built once and cached on the grid, so the pairings and
        communicators it owns are computed lazily and reused. Call
        ``grid.connectivity.clear()`` to invalidate the cache after changing the
        grid topology (adding/removing blocks or patches).

        Returns
        -------
        GridConnectivityManager
            Connectivity manager providing access to patch connections
            via patch-type-specific properties and methods.
        """
        if self._connectivity is None:
            self._connectivity = GridConnectivityManager(self)
        return self._connectivity

    @property
    def n_row(self):
        """Get the number of blade rows in the grid.

        Returns
        -------
        int
            Number of blade rows, separated by mixing planes: see :attr:`rows`.

        Examples
        --------
        >>> grid = Grid([block1, block2])  # Single row
        >>> grid.n_row  # Returns 1
        >>>
        >>> grid_multi = Grid([stator_block, rotor_block])  # Two rows
        >>> grid_multi.n_row  # Returns 2
        """
        return len(self.rows)

    @property
    def patches(self):
        """Get read-only view of all patches across all blocks.

        Returns
        -------
        GridPatchCollection
            Read-only collection providing access to all patches from all blocks
            with patch type filtering (periodic, mixing, inlet, outlet, wall).
        """
        return GridPatchCollection(self)

    @property
    def row_station_bid_pid(self):
        """Per-row upstream/downstream measurement-station patch identifiers.

        Returns
        -------
        list of (list of (int, int), list of (int, int))
            ``[(up_idx, dn_idx), ...]``, one pair per blade row ordered inlet to
            outlet. Each entry is a list of ``(bid, pid)`` patch identifiers: the
            row's upstream face (inlet for the first row, otherwise mixing) then
            its downstream face (outlet for the last row, otherwise mixing).
            Consumed by :meth:`get_convergence` and
            :meth:`ember.convergence_history.ConvergenceHistory.from_grid`.
        """
        inflow_types = (InletPatch,)
        outflow_types = (OutletPatch,)
        rows = self.rows
        n_row = len(rows)
        result = []
        for i, row_blocks in enumerate(rows):
            up_idx, dn_idx = [], []
            for b in row_blocks:
                bid = self.index(b)
                for pid, p in enumerate(b.patches):
                    # Tested before the inflow/outflow types because the two
                    # sides of a mixing plane subclass them. The geometry
                    # already says which side of the plane this face is, so
                    # there is nothing to infer from position: an inflow face
                    # (interior on the +x side) is its row's upstream station.
                    if isinstance(p, MixingPatch):
                        if p._sign_interior > 0:
                            up_idx.append((bid, pid))
                        else:
                            dn_idx.append((bid, pid))
                    elif i == 0 and isinstance(p, inflow_types):
                        up_idx.append((bid, pid))
                    elif i == n_row - 1 and isinstance(p, outflow_types):
                        dn_idx.append((bid, pid))
            result.append((up_idx, dn_idx))
        return result

    @property
    def rows(self):
        """Get blade rows: groups of blocks separated by mixing planes.

        A grid with no mixing patches is one row, however its blocks are
        joined. Otherwise, blocks connected by periodic, cusp or non-matching
        patches are in the same row, and the rows are ordered from inlet to
        outlet through the mixing planes between them.

        Returns
        -------
        List[List[Block]]
            List of blade rows, where each row is a list of Block objects,
            ordered from inlet (upstream) to outlet (downstream).

        Raises
        ------
        ValueError
            If a periodic, cusp, non-matching or mixing patch fails to pair;
            if a grid with mixing planes has no inlet or no outlet patch; or
            if a block is joined to the inlet neither within a row nor
            through mixing planes.

        Examples
        --------
        >>> # Single-row grid
        >>> grid = Grid([block1, block2])
        >>> rows = grid.rows  # Returns [[block1, block2]]
        >>>
        >>> # Multi-row grid with mixing patches
        >>> grid = Grid([stator_blocks, rotor_blocks])
        >>> rows = grid.rows  # Returns [[stator_blocks...], [rotor_blocks...]]
        """
        if len(self) == 0:
            return []

        # Rows are separated by mixing planes, so without any there is one
        if not self.patches.mixing:
            return [list(self)]

        # Find groups of blocks connected within a row
        row_groups = self._find_periodic_connected_components()

        # Order the groups from inlet to outlet
        ordered_groups = self._order_row_groups(row_groups)

        # Convert block indices to Block objects
        return [[self[bid] for bid in group] for group in ordered_groups]

    @property
    def size(self):
        """Total number of grid points across all blocks.

        Returns
        -------
        int
            Sum of all block sizes in the grid
        """
        return sum(block.size for block in self)


class GridConnectivity:
    """Manages connectivity between patches of a specific type across all blocks in a grid.

    Takes a Patch subclass and operates only on patches matching that type.
    Provides a simplified interface with a single pair() method.

    Examples
    --------
    >>> from ember.patch import PeriodicPatch
    >>> grid = Grid([block1, block2, block3])
    >>> connectivity = GridConnectivity(grid, PeriodicPatch)
    >>> pairs = connectivity.pair()
    >>> # Returns: [((0, 2), (1, 0), transform)] where transform is check_match output
    """

    def __init__(self, grid, patch_class):
        """Initialize connectivity manager for a specific patch type.

        Parameters
        ----------
        grid : Grid
            The grid containing blocks with patches to analyze for connectivity
        patch_class : type
            Subclass of Patch to filter and operate on
        """
        self.grid = grid
        self.patch_class = patch_class
        self._pairs = {}
        self._pairs_computed = False
        self._communicator = None

    def _compute_pairs(self, rtol=1e-5, strict=True):
        # With ``strict``, a patch with no partner is an error; without, it is
        # left out, for a caller that only wants whatever pairs there are.
        # Collect patches of the specified type from all blocks
        patches = []
        blocks = []
        patch_indices = []

        for block_idx, block in enumerate(self.grid):
            for patch_idx, patch in enumerate(block.patches):
                if isinstance(patch, self.patch_class):
                    patches.append(patch)
                    blocks.append(block)
                    patch_indices.append((block_idx, patch_idx))

        # If no patches or only one, no connectivity possible
        if len(patches) <= 1:
            return {}

        # Build KDTree using only x,r coordinates for spatial search
        xr_coords = np.stack([patch.xrt_centre[:2] for patch in patches])
        tree = KDTree(xr_coords)

        # Track which patches have been paired
        paired = set()
        matches = {}

        atol = 1e-4 * xr_coords[:, 1].mean()

        # Loop over patches and find all matches
        for idx_self, patch in enumerate(patches):
            if idx_self in paired:
                continue

            # Query all patches (we'll skip self in the loop)
            dist, indices = tree.query(
                xr_coords[idx_self : idx_self + 1],
                k=len(patches),
                distance_upper_bound=atol,
            )
            dist = dist[0]
            indices = indices[0]
            imax = len(indices)

            # Loop over all matches (apart from self) and check for pairing
            found_match = False
            for _, idx_other in zip(dist, indices):
                # Skip self and already paired patches
                if idx_other == idx_self or idx_other in paired:
                    continue

                # Skip infinite distances (above distance_upper_bound)
                if idx_other >= imax:
                    continue

                # Get the other patch and block
                patch_other = patches[idx_other]
                block_self = blocks[idx_self]
                block_other = blocks[idx_other]

                # Use the patch's check_match method to determine if they should be paired
                # Patches must be attached to blocks for check_match to work
                patch.attach_to_block(block_self)
                patch_other.attach_to_block(block_other)

                transform = patch.check_match(patch_other, rtol)
                if transform is not None:
                    # Get reverse transform
                    reverse_transform = patch_other.check_match(patch, rtol)

                    # Store both directions in the dictionary
                    matches[patch_indices[idx_self]] = (
                        patch_indices[idx_other],
                        transform,
                    )
                    matches[patch_indices[idx_other]] = (
                        patch_indices[idx_self],
                        reverse_transform,
                    )

                    # Mark both patches as paired and break
                    paired.add(idx_self)
                    paired.add(idx_other)
                    found_match = True
                    break

            if not found_match and strict:
                raise ValueError(
                    f"Unmatched: {patch} bid, pid={patch_indices[idx_self]})\n"
                    "Check:\n"
                    "- Are coordinates intialised?\n"
                    "- Is Nb set?\n"
                    "- Are the patch indices correct?"
                )

        return matches

    def _get_communicator(self):
        """Build (and cache) the communicator for this patch type.

        Private to the connectivity machinery: prefer the delegating methods
        (:meth:`apply`, :meth:`exchange_faces`, :meth:`exchange`) at call sites.

        Returns
        -------
        object
            Communicator instance appropriate for ``self.patch_class``.

        Raises
        ------
        TypeError
            If no communicator is defined for ``self.patch_class``.
        """
        if self._communicator is None:
            if self.patch_class is PeriodicPatch:
                self._communicator = ember.periodic_communicator.PeriodicCommunicator(
                    self.grid, self.pair()
                )
            elif self.patch_class is MixingPatch:
                self._communicator = ember.mixing_communicator.MixingCommunicator(
                    self.grid, self.pair()
                )
            elif self.patch_class is NonMatchPatch:
                self._communicator = ember.nonmatch_communicator.NonMatchCommunicator(
                    self.grid, self.pair()
                )
            else:
                raise TypeError(
                    f"No communicator defined for patch class {self.patch_class!r}"
                )
        return self._communicator

    def apply(self):
        """Apply the communicator's averaging (periodic and non-matching patches)."""
        return self._get_communicator().apply()

    def clear(self):
        """Drop cached pairings and communicator so they rebuild on next use."""
        self._pairs = {}
        self._pairs_computed = False
        self._communicator = None

    def exchange(self):
        """Exchange in/out flux state across mixing-plane patches."""
        return self._get_communicator().exchange()

    def exchange_faces(self):
        """Exchange boundary tau/q across periodic patches, face-buffer form."""
        return self._get_communicator().exchange_faces()

    def pair(self, rtol=1e-5):
        """Pair patches of the specified type, caching the result.

        Filters patches to only include instances of self.patch_class, then uses
        spatial proximity (KDTree in x,r coordinates) to find potential matches
        and delegates to each patch's check_match method for validation. The
        result is cached; call :meth:`clear` to recompute after topology changes.

        Parameters
        ----------
        rtol : float, optional
            Relative tolerance for matching (passed to patch check_match methods)

        Returns
        -------
        dict
            Dictionary where keys are (bid, pid) tuples and values are
            ((matching_bid, matching_pid), transform) tuples. Both patches
            in each pair are included as separate keys.

        Raises
        ------
        ValueError
            If any patch does not have a matching pair
        """
        if not self._pairs_computed:
            self._pairs = self._compute_pairs(rtol)
            self._pairs_computed = True
        return self._pairs


def _resample_crit(grid):
    """Critical indices each block of `grid` must keep when resampled.

    A block's own are its ends and its patch boundaries, which
    :func:`ember.block_util.resample` finds for itself. Returned here, per
    block and direction, are those it must keep besides: wherever a periodic or
    cusp patch joins it node for node to another block, each critical index of
    either inside the patch is carried across to the other, along the
    direction the pair's transform maps it to, and so on through the grid
    until none is new. Both sides of every such interface are then cut into
    the same segments, which the resampling shares the nodes out between.

    A mixing plane matches its two sides span for span but not pitchwise, so
    across one only the spanwise indices are carried: a row with a tip gap
    cuts its span at the top of the blade, and the rows either side of it
    must be cut there too, or their spanwise nodes part.

    An index carried across lands on a node, so keeping it costs nothing but
    the freedom to share that block's nodes out more evenly. Patches without
    a partner carry nothing: resampling never needed the grid to pair, and
    still does not. The pairs are found afresh rather than taken from the
    cache, which would fix them for the solver too.
    """
    own = [
        [
            {0, block.shape[d] - 1}
            | {int(i) for patch in block.patches for i in patch.ijk_lim_abs[d]}
            for d in range(3)
        ]
        for block in grid
    ]
    crit = [[set(s) for s in per_block] for per_block in own]

    # Each link: this patch, the other, and per carried axis (d, e, reversed),
    # axis d of this patch running along axis e of the other.
    links = []
    for conn in (grid.connectivity.periodic, grid.connectivity.cusp):
        for (bid, pid), ((obid, opid), (perm, flip)) in conn._compute_pairs(
            strict=False
        ).items():
            axes = [(d, perm[d], d in flip) for d in range(3)]
            links.append((bid, pid, obid, opid, axes))
    for (bid, pid), ((obid, opid), flipped) in grid.connectivity.mixing._compute_pairs(
        strict=False
    ).items():
        d = grid[bid].patches[pid].span_dim
        e = grid[obid].patches[opid].span_dim
        links.append((bid, pid, obid, opid, [(d, e, bool(flipped))]))

    changed = True
    while changed:
        changed = False
        for bid, pid, obid, opid, axes in links:
            lim = grid[bid].patches[pid].ijk_lim_abs
            olim = grid[obid].patches[opid].ijk_lim_abs
            for d, e, reverse in axes:
                lo, hi = int(lim[d][0]), int(lim[d][1])
                if lo == hi:
                    continue
                olo, ohi = int(olim[e][0]), int(olim[e][1])
                for c in list(crit[bid][d]):
                    if not lo < c < hi:
                        continue
                    oc = ohi - (c - lo) if reverse else olo + (c - lo)
                    if oc not in crit[obid][e]:
                        crit[obid][e].add(oc)
                        changed = True

    return [
        [sorted(crit[b][d] - own[b][d]) for d in range(3)] for b in range(len(grid))
    ]


def _calculate_wdist_row(grid, limit_pitch=np.inf, ignore_inviscid=False):
    """Perform wall distance calc for a single blade row grid.

    If ``limit_pitch`` is finite, the (nondimensional) wall distance is capped
    at ``limit_pitch`` times the row's reference blade pitch. With
    ``ignore_inviscid``, slip walls are not walls to measure distance to.
    """

    # Reference pitch for this row, nondimensionalised by L_ref (shared per row)
    r_ref_nd = np.mean(
        [np.min(block.r_nd) for block in grid] + [np.max(block.r_nd) for block in grid]
    )
    pitch_ref_nd = 2.0 * np.pi * r_ref_nd / grid[0].Nb
    wdist_cap = limit_pitch * pitch_ref_nd

    # Collect nondim polar coordinates
    xrt_wall = []
    for block in grid:
        non_wall = block.patches.slip if ignore_inviscid else None
        xrt_wall.append(block.xrt_nd[block._get_wall_nodes(non_wall), :])

    n_wall = sum(x.shape[0] for x in xrt_wall)
    if n_wall == 0:
        raise ValueError("No wall nodes found; all faces are permeable.")

    # Repeat +/- a pitch for periodicity
    xrt_wall = np.tile(np.concatenate(xrt_wall, axis=0), (3, 1))
    xrt_wall[:n_wall, 2] -= grid[0].pitch
    xrt_wall[n_wall : 2 * n_wall, 2] += grid[0].pitch

    # Scale theta by r to get pseudo-Cartesian coordinates for KDTree
    xrt_wall[:, 2] *= xrt_wall[:, 1]
    kdtree = KDTree(xrt_wall)

    # Calculate distances for each block in the original grid
    for block in grid:
        #
        # Get pseudo-Cartesian coordinates for block nodes
        xrt_block = block.xrt_nd.reshape(-1, 3).copy()
        xrt_block[:, 2] *= xrt_block[:, 1]

        # Query KDTree for nearest wall distances
        distances, _ = kdtree.query(xrt_block)

        # Cap at the mixing-length limit (no-op when limit_pitch is inf)
        np.minimum(distances, wdist_cap, out=distances)

        # Reshape distances back to block shape and store
        block._set_data_by_keys(("wdist",), distances.reshape(block.shape))


class GridConnectivityManager:
    """Provides connectivity access for different patch types in a grid.

    Examples
    --------
    >>> grid = Grid([block1, block2])
    >>> grid.connectivity.periodic.pair()  # Get periodic patch pairs
    >>> grid.connectivity.mixing.pair()    # Get mixing patch pairs
    >>> grid.connectivity.pair()           # Get all patch pairs
    """

    def __init__(self, grid):
        """Initialize connectivity manager for a grid.

        Parameters
        ----------
        grid : Grid
            The grid containing blocks with patches
        """
        self._grid = grid
        # Cache one GridConnectivity per patch class, keyed by the class itself.
        self._by_class = {}

    def _connectivity(self, patch_class):
        """Return the cached GridConnectivity for ``patch_class``, building once."""
        conn = self._by_class.get(patch_class)
        if conn is None:
            conn = GridConnectivity(self._grid, patch_class)
            self._by_class[patch_class] = conn
        return conn

    def clear(self):
        """Drop all cached pairings and communicators across every patch type."""
        self._by_class = {}

    def pair(self, rtol=1e-5):
        """Pair all patch types and return combined connectivity dictionary.

        Parameters
        ----------
        rtol : float, optional
            Relative tolerance for matching (passed to patch check_match methods)

        Returns
        -------
        dict
            Combined dictionary where keys are (bid, pid) tuples and values are
            ((matching_bid, matching_pid), transform) tuples for all patch types.
        """
        # Combine connectivity for all supported patch types
        all_matches = {}
        all_matches.update(self.periodic.pair(rtol))
        all_matches.update(self.mixing.pair(rtol))
        all_matches.update(self.nonmatch.pair(rtol))
        return all_matches

    @property
    def cusp(self):
        """Get connectivity manager for cusp patches."""
        return self._connectivity(CuspPatch)

    # end cusp

    @property
    def mixing(self):
        """Get connectivity manager for mixing patches."""
        return self._connectivity(MixingPatch)

    # end mixing

    @property
    def nonmatch(self):
        """Get connectivity manager for non-matching patches."""
        return self._connectivity(NonMatchPatch)

    # end nonmatch

    @property
    def periodic(self):
        """Get connectivity manager for periodic patches."""
        return self._connectivity(PeriodicPatch)

    # end periodic


# eq=False: the array fields would make a generated __eq__ return an array,
# raising on truth-testing. Identity comparison is all this type needs.
@dataclass(frozen=True, eq=False)
class ConvergenceStep:
    """Grid-wide convergence monitors at a single time step, non-dimensional.

    Produced by :meth:`Grid.get_convergence` and consumed by
    :meth:`ember.convergence_history.ConvergenceHistory.record_convergence`,
    which unpacks the station vectors into one scalar column per station.

    Station vectors are ordered inlet to outlet, each blade row contributing
    its upstream then downstream face
    (``[row0_up, row0_dn, row1_up, row1_dn, ...]``), so they have length
    ``2 * n_row``.
    """

    residual: np.ndarray
    """Block-mean ``|residual_nd|`` per conserved variable, shape ``(5,)``,
    ordered ``(rho, rhoVx, rhoVr, rhorVt, rhoe)``. The ``rhorVt`` entry is
    divided per block by ``block.r_mid_nd`` so its magnitude is comparable to
    the ``rhoVx``/``rhoVr`` residuals; this rescaling is for monitoring only."""

    mdot: np.ndarray
    """Station mass flow rates, shape ``(2 * n_row,)``, non-dimensionalised by
    the fluid mass-flux scale."""

    ho: np.ndarray
    """Station stagnation enthalpies, shape ``(2 * n_row,)``,
    non-dimensionalised by ``u_ref``."""

    s: np.ndarray
    """Station specific entropies, shape ``(2 * n_row,)``,
    non-dimensionalised by ``Rgas_ref``."""

    # The six throttle fields below come from
    # ember.patch.OutletPatch.get_throttle_stats, and stay at zero on a grid
    # whose outlets all hold a plain prescribed pressure.
    mdot_target: float = 0.0
    """Outlet throttle mass flow setpoint [kg/s]; zero when no outlet is
    throttled. Per passage, not per annulus, unlike :attr:`mdot`."""

    mdot_throttle: float = 0.0
    """Mass flow measured at the outlet patch on its last target update [kg/s]."""

    dP_throttle: float = 0.0
    """Total throttle pressure correction applied at the outlet [Pa]."""

    dP_P: float = 0.0
    """Proportional contribution to :attr:`dP_throttle` [Pa]."""

    dP_I: float = 0.0
    """Integral contribution to :attr:`dP_throttle` [Pa]."""

    dP_D: float = 0.0
    """Derivative contribution to :attr:`dP_throttle` [Pa]. Always zero: the
    throttle is a PI controller. The column is retained so the pickled
    ConvergenceHistory (.cnv) layout reads in both directions."""


def _where(block, mask):
    """Describe the bad nodes of a block for a :class:`DivergenceError`.

    How many there are, the ``(i, j, k)`` bounding box they fill, and which of
    the six boundary faces that box touches -- enough to tell a boundary-seeded
    blow-up from an interior one.
    """
    ni, nj, nk = block.ni, block.nj, block.nk
    ii, jj, kk = np.nonzero(mask)
    box = (
        f"i[{ii.min()}:{ii.max()}]/{ni - 1} "
        f"j[{jj.min()}:{jj.max()}]/{nj - 1} "
        f"k[{kk.min()}:{kk.max()}]/{nk - 1}"
    )
    faces = []
    if ii.min() == 0:
        faces.append("i-lo")
    if ii.max() == ni - 1:
        faces.append("i-hi")
    if jj.min() == 0:
        faces.append("j-lo")
    if jj.max() == nj - 1:
        faces.append("j-hi")
    if kk.min() == 0:
        faces.append("k-lo")
    if kk.max() == nk - 1:
        faces.append("k-hi")
    touch = ", ".join(faces) if faces else "interior only"
    return f"{mask.sum()} node(s), bbox {box}, touches [{touch}]"


class DivergenceError(RuntimeError):
    """Raised when a block's flow field contains a NaN or a non-positive pressure.

    A dedicated type lets a solver loop catch divergence precisely and exit
    cleanly (leaving the invalid field in place for debugging) while genuinely
    unexpected errors still propagate. See :meth:`Grid.check_nan`.
    """
