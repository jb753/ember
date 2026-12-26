r"""Inviscid solver for a volume of tetrahedra or hexahedra.

:class:`UnstructuredSolver` marches an :class:`~ember.unstructured.UnstructuredBlock`
that has cells to a steady solution, as :class:`~ember.solver.Solver` does a
structured :class:`~ember.grid.Grid`: the flow is stored at the nodes and the
residual at the cells, with a separate smoothing filter after every step.

Each boundary patch of the mesh is an :class:`Inlet`, an :class:`Outlet`, or else a
slip wall::

    block.bconds["inlet"] = Inlet(Po=1e5, To=300.0)
    block.bconds["outlet"] = Outlet(P=9e4)
    hist = UnstructuredSolver(n_step=2000).run(block)

Two things differ from the structured scheme, because a tetrahedral mesh has five
or six cells to a node and not one. The residuals of the cells round a node can only
cancel, not all vanish, so the change at a node is the time step of the *node* times
their mean, which makes the converged flow conserve whatever the time step. And
faces that touch a wall node tilt to the wall, so the velocity normal to the wall is
removed at the nodes as well as masked out of the flow through the wall's faces.

Hexahedra take the fluxes of the structured solver, averaged over the four nodes of
each face. On tetrahedra the residuals of the cells round a node add up to a flux
along each edge that meets there, and no more, which is less than half the work.

Residual smoothing and multigrid are those of the structured solver with the
neighbours of a node in place of lines of cells, and groups of about eight nodes in
place of blocks of cells. The groups come from the mesh alone, so any mesh has as many
levels as it has nodes for. Neither changes the converged flow by more than the
smoothing filter does.

This is a prototype. It has no viscous terms or periodicity, and its inlet and outlet
reflect waves.

.. autosummary::

   Inlet
   Outlet
   UnstructuredSolver
"""

import logging
import time
from dataclasses import dataclass, replace

import numpy as np

import ember.fortran
from ember import _buffers, _meshfort
from ember.convergence_history import ConvergenceHistory
from ember.grid import _SF2_MAX, ConvergenceStep, DivergenceError
from ember.solver import BaseSolver
from ember.unstructured import UnstructuredBlock, _rows

__all__ = ["Inlet", "Outlet", "UnstructuredSolver"]

logger = logging.getLogger(__name__)

# Highest static pressure at an inlet, over the stagnation pressure. A wave can
# push the pressure inside above stagnation, where there is no inflow to find.
_P_PO_MAX = 0.9999

# Least cosine of the angle between a wall face and the mean of its patch round a
# node. Any less and the patch turns a corner, where one normal is not enough.
_COS_CORNER = 0.8

# Fewest nodes to a thread worth cutting the mesh into parts for
_N_NODE_PART = 8192

# Least sine of the angle between two wall patches that count as two walls
_SIN_WALL = 0.1


@dataclass(frozen=True)
class Inlet:
    """Subsonic inflow with a given stagnation state and direction.

    The static pressure comes from inside the domain, so the inlet reflects
    waves. Put it well upstream of anything of interest.
    """

    Po: float
    """Stagnation pressure [Pa]."""

    To: float
    """Stagnation temperature [K]."""

    Alpha: float = 0.0
    """Yaw angle [deg]."""

    Beta: float = 0.0
    """Pitch angle [deg]."""

    rf: float = 0.3
    """Relaxation of the static pressure towards that inside, once per step."""


@dataclass(frozen=True)
class Outlet:
    """Subsonic outflow at a given static pressure.

    Entropy and velocity come from inside the domain, so the outlet reflects
    waves. Put it well downstream of anything of interest.
    """

    P: float
    """Static pressure [Pa]."""


class _InletNodes:
    """An :class:`Inlet` on the nodes of its patch."""

    def __init__(self, inlet, block, i_node):
        fluid = block.nodes.fluid
        self.inlet, self.fluid, self.i_node = inlet, fluid, i_node
        self.r = np.asarray(block.nodes.r_nd)[i_node]
        self.Po = np.float32(inlet.Po / fluid.P_ref)
        rho, u = fluid.set_P_T(self.Po, np.float32(inlet.To / fluid.T_ref))
        self.ho = fluid.get_h(rho, u)
        self.s = np.full(i_node.shape, fluid.get_s(rho, u), dtype=np.float32)
        Alpha, Beta = np.radians(inlet.Alpha), np.radians(inlet.Beta)
        self.direction = np.array(
            [np.cos(Beta) * np.cos(Alpha), np.sin(Beta) * np.cos(Alpha), np.sin(Alpha)],
            dtype=np.float32,
        )
        self.P = None

    def apply(self, cons):
        cons[:, self.i_node] = self.cons

    def update(self, cons):
        """Move the static pressure towards that of the flow in `cons`."""
        rho, u = _rho_u(cons[:, self.i_node], self.r)
        P = np.minimum(self.fluid.get_P(rho, u), _P_PO_MAX * self.Po)
        self.P = (
            P if self.P is None else self.P + np.float32(self.inlet.rf) * (P - self.P)
        )
        rho, u = self.fluid.set_P_s(self.P, self.s)
        V = np.sqrt(2.0 * np.maximum(self.ho - self.fluid.get_h(rho, u), 0.0))
        self.cons = _cons(rho, u, self.direction[:, None] * V, self.r)


class _OutletNodes:
    """An :class:`Outlet` on the nodes of its patch."""

    def __init__(self, outlet, block, i_node):
        fluid = block.nodes.fluid
        self.fluid, self.i_node = fluid, i_node
        self.r = np.asarray(block.nodes.r_nd)[i_node]
        self.P = np.full(i_node.shape, outlet.P / fluid.P_ref, dtype=np.float32)

    def apply(self, cons):
        here = cons[:, self.i_node]
        rho, u = _rho_u(here, self.r)
        V = here[1:4] / here[0]
        V[2] /= self.r
        rho, u = self.fluid.set_P_s(self.P, self.fluid.get_s(rho, u))
        cons[:, self.i_node] = _cons(rho, u, V, self.r)

    def update(self, cons):
        del cons


def _rho_u(cons, r):
    """Density and internal energy of conserved variables, components first."""
    rho = cons[0]
    ke = 0.5 * (cons[1] ** 2 + cons[2] ** 2 + (cons[3] / r) ** 2) / rho
    return rho, (cons[4] - ke) / rho


def _cons(rho, u, Vxrt, r):
    """Conserved variables, components first."""
    ke = 0.5 * np.sum(Vxrt**2, axis=0)
    return np.stack(
        [rho, rho * Vxrt[0], rho * Vxrt[1], rho * r * Vxrt[2], rho * (u + ke)]
    )


def _wall_projection(block, labels):
    """Nodes on the slip walls `labels`, and the projection of a velocity there on
    to all the walls each is on, shape ``(n, 3, 3)``."""
    nodes, faces = [], {}
    for label in labels:
        faces[label] = block.patch[label]
        nodes.append(np.unique(block.i_face[faces[label]]))
    i_node = np.unique(np.concatenate(nodes)) if nodes else np.empty(0, dtype=np.int32)
    proj = np.tile(np.eye(3), (i_node.size, 1, 1))
    place = np.zeros(block.n_node, dtype=int)
    place[i_node] = np.arange(i_node.size)
    for label, i in faces.items():
        dA = block.dA_nd[i].astype(np.float64)
        at = place[block.i_face[i]]
        norm = np.zeros((i_node.size, 3))
        for corner in at.T:
            np.add.at(norm, corner, dA)
        size = np.linalg.norm(norm, axis=1)
        on = size > 0.0
        norm[on] /= size[on, None]
        unit = dA / np.linalg.norm(dA, axis=1)[:, None]
        if (np.einsum("fcx,fx->fc", norm[at], unit) < _COS_CORNER).any():
            raise ValueError(
                f"Wall patch {label!r} turns a sharp corner. Split it there, as the "
                "flow must be tangent to the wall on both sides."
            )
        # What is left of this normal after the walls so far
        norm = np.einsum("nxy,ny->nx", proj, norm)
        size = np.linalg.norm(norm, axis=1)
        on = size > _SIN_WALL
        norm = np.where(on[:, None], norm / np.where(on, size, 1.0)[:, None], 0.0)
        proj -= norm[:, :, None] * norm[:, None, :]
    return i_node.astype(np.int32), proj


def _smoothing_neighbours(block):
    """Neighbours of each node in the filter, and the gain on their mean.

    Returns ``(start, i_node, gain)`` as ``us_smooth`` takes them. A
    neighbour counts if it is on every boundary patch the node is on, so that the
    filter acts along boundaries. Across each patch it goes by the two nodes most
    nearly straight off it.

    The gain gives the smoothing factors the strength they have in the structured
    solver, for a wave along one direction of the mesh. Of the neighbours in a mesh
    of hexahedra, one in as many as there are directions to move in is a step along
    the wave. Tetrahedra add neighbours across the diagonals, which move along it
    too: 8 of 14 inside and 4 of 6 on a boundary, if six are cut from a hexahedron.
    """
    if len(block.patch) > 64:
        raise ValueError(f"At most 64 boundary patches, got {len(block.patch)}.")
    on = np.zeros(block.n_node, dtype=np.uint64)
    n_patch = np.zeros(block.n_node, dtype=np.int32)
    i_on, bit_on, normal_on = [], [], []
    for bit, faces in enumerate(block.patch.values()):
        i_face = block.i_face[faces]
        i_node, corner = np.unique(i_face, return_inverse=True)
        on[i_node] |= np.uint64(1 << bit)
        n_patch[i_node] += 1
        i_on.append(i_node)
        bit_on.append(np.full(i_node.size, bit, dtype=np.int32))
        dA = np.repeat(block.dA_nd[faces], i_face.shape[1], axis=0)
        normal = [np.bincount(corner.ravel(), a, i_node.size) for a in dA.T]
        normal_on.append(np.stack(normal, axis=-1))
    order = np.argsort(np.concatenate(i_on), kind="stable")

    row_start, col = block.i_node_node
    start = np.empty((block.n_node, 4), dtype=np.int32)
    out = np.empty(col.size + 2 * order.size, dtype=np.int32)
    _meshfort.us_smooth_rows(
        row_start,
        col,
        on.view(np.int64),
        np.append(0, np.cumsum(n_patch)).astype(np.int32),
        np.concatenate(bit_on)[order],
        np.concatenate(normal_on)[order].astype(np.float32).T,
        np.asarray(block.nodes._xrt_nd).T,
        start.T,
        out,
    )
    # By the directions a node is free to move in
    gain = [0.0, 1.0, 1.5, 1.75] if block.i_face.shape[1] == 3 else [0.0, 1.0, 2.0, 3.0]
    gain = np.array(gain, dtype=np.float32)[np.maximum(3 - n_patch, 0)]
    return start, out[: start[-1, 2]], gain


def _alloc(*shape):
    """Zeros in Fortran order, on a cache line as the kernels like it."""
    size = int(np.prod(shape))
    buf = np.zeros(size + 16, dtype=np.float32)
    start = -buf.ctypes.data % 64 // buf.itemsize
    return buf[start : start + size].reshape(shape, order="F")


class _HexKernels:
    """The kernels that are particular to hexahedra, and what they need of the
    mesh, by argument."""

    def __init__(self, block, S, i_wall):
        self.residual = ember.fortran.us_residual_hex
        start_cell, i_node_cell = block.i_node_cell
        self.residual_args = {
            "i_face": block.i_face.T,
            "s": S,
            # f2py takes no empty array
            "i_wall": i_wall if i_wall.size else np.zeros(1, dtype=np.int32),
            "n_wall": i_wall.size,
            "i_cell_face": block.i_cell_face.T,
            "start": start_cell,
            "i_cell": i_node_cell,
            "flow": _alloc(8, block.n_face),
            "resid_cell": _alloc(8, block.n_cell),
        }
        self.timestep = ember.fortran.us_timestep_hex
        self.timestep_args = {
            "s": S,
            "area": np.linalg.norm(block.dA_nd, axis=1),
            "i_cell_node": block.i_cell_node.T,
            "i_cell_face": block.i_cell_face.T,
            "start": start_cell,
            "i_cell": i_node_cell,
            "dt_cell": _alloc(block.n_cell),
        }
        # The time step is that of the structured solver
        self.rate_smooth = np.ones(block.n_node, dtype=np.float32)


class _TetKernels:
    """The kernels that are particular to tetrahedra, and what they need of the
    mesh, by argument."""

    def __init__(self, block, i_wall):
        self.residual = ember.fortran.us_residual_tet
        self.timestep = ember.fortran.us_timestep_tet
        n_node = block.n_node
        r = np.asarray(block.nodes.r_nd)
        Omega = np.float32(block.nodes.Omega_nd)

        # Edges from each node to those above it
        start, i_other = block.i_node_node
        i_node = np.repeat(np.arange(n_node, dtype=np.int32), np.diff(start))
        above = i_other > i_node
        i_node, i_other = i_node[above], i_other[above]
        S = _alloc(4, i_node.size)
        ember.fortran.us_edge_area(
            i_cell_node=block.i_cell_node.T,
            i_cell_face=block.i_cell_face.T,
            i_face=block.i_face.T,
            da=block.dA_nd.T,
            start=self._rows(i_node, n_node),
            i_other=i_other,
            s=S,
        )
        metric = self._metric(block, i_node, i_other, S)
        self.timestep_args = {"metric": metric}
        self.rate_smooth = self._rate_smooth(metric, block, i_node, i_other, S)
        S[2] *= 0.5 * (r[i_node] + r[i_other])
        S[3] = Omega * S[2]

        # One part to a thread, and the edges between parts once for each end
        n_part = int(ember.fortran.omp_pool.pool_nthreads())
        if n_node < _N_NODE_PART * n_part:
            n_part = 1
        part = np.linspace(0, n_node, n_part + 1).astype(np.int32)
        part_of = np.repeat(np.arange(n_part, dtype=np.int32), np.diff(part))
        cut = part_of[i_node] != part_of[i_other]
        if cut.any():
            i_cut = np.stack((i_node[cut], i_other[cut]))
            i_cut = np.concatenate((i_cut, i_cut[::-1]), axis=1)
            S_cut = np.concatenate((S[:, cut], -S[:, cut]), axis=1)
            i_node, i_other = i_node[~cut], i_other[~cut]
            S_in = _alloc(4, i_node.size)
            S_in[:] = S[:, ~cut]
            S = S_in
        else:
            # One that no part has, as f2py takes no empty array
            i_cut, S_cut = np.zeros((2, 1), dtype=np.int32), np.zeros((4, 1))
        order = np.argsort(part_of[i_cut[0]], kind="stable")

        # Each node of each boundary face, with the other two after it
        faces = np.flatnonzero(block.i_face_cell[:, 1] < 0)
        turns = ([0, 1, 2], [1, 2, 0], [2, 0, 1])
        i_corner = np.concatenate([block.i_face[faces][:, t] for t in turns]).T
        S_corner = np.empty((4, i_corner.shape[1]), dtype=np.float32)
        S_corner[:3] = np.tile(block.dA_nd[faces].T, 3)
        r_corner = r[i_corner]
        S_corner[2] *= 0.75 * r_corner[0] + 0.125 * (r_corner[1] + r_corner[2])
        S_corner[3] = Omega * S_corner[2]
        is_open = np.tile(~np.isin(faces, i_wall), 3).astype(np.float32)
        order_corner = np.argsort(i_corner[0], kind="stable")

        self.residual_args = {
            "start": self._rows(i_node, n_node),
            "i_other": i_other,
            "s": S,
            "i_cut": np.asfortranarray(i_cut[:, order]),
            "s_cut": np.asfortranarray(S_cut[:, order], dtype=np.float32),
            "i_corner": np.asfortranarray(i_corner[:, order_corner]),
            "s_corner": np.asfortranarray(S_corner[:, order_corner]),
            "is_open": is_open[order_corner],
            "part": part,
            "part_cut": self._rows(part_of[i_cut[0]] if cut.any() else [], n_part),
            "part_corner": self._rows(part_of[i_corner[0]], n_part),
        }

    @staticmethod
    def _metric(block, i_node, i_other, S):
        """What ``us_timestep_tet`` needs of the areas of the edges at each node."""
        faces = np.flatnonzero(block.i_face_cell[:, 1] < 0)
        metric = _alloc(8, block.n_node)
        _meshfort.us_edge_metric(
            i_node, i_other, S, block.i_face[faces].T, block.dA_nd[faces].T, metric
        )
        return metric

    @staticmethod
    def _rate_smooth(metric, block, i_node, i_other, S):
        """Time step of each node over that of the structured solver at the same CFL.

        The filter acts once a step, so it is this much weaker for the converged flow
        to be smoothed as much. In terms of ``us_timestep_tet``, the structured step
        is the reciprocal of ``a`` times the largest face of a hexahedron. With six
        tetrahedra cut from each, and the faces on the boundary left out, that is
        ``Lambda / 1.5`` in thin cells, and in a cube within 2 per cent of the
        expression here.
        """
        none = np.zeros((3, 1), dtype=np.int32), np.zeros((3, 1), dtype=np.float32)
        edges = _alloc(8, block.n_node)
        _meshfort.us_edge_metric(i_node, i_other, S, *none, edges)
        trace = np.sqrt(edges[:3].sum(axis=0))
        Lambda = edges[6] ** 2 / trace
        return Lambda**0.75 * trace**0.25 / (1.5 * metric[6])

    @staticmethod
    def _rows(row, n_row):
        """Where each row starts in a list sorted by row."""
        start = np.zeros(n_row + 1, dtype=np.int32)
        np.cumsum(
            np.bincount(np.asarray(row, dtype=int), minlength=n_row), out=start[1:]
        )
        return start


class _Groups:
    """Groups of nodes, groups of those and so on, for the multigrid."""

    def __init__(self, block, conf):
        # Nodes that share a cell, which on hexahedra is more than those that share
        # an edge, and gives groups of two by two by two
        n = block.n_node
        if block.i_face.shape[1] == 3:
            graph = block.i_node_node
        else:
            corner = block.i_cell_node.T
            a, b = np.triu_indices(corner.shape[0], 1)
            graph = self._graph(corner[a].ravel(), corner[b].ravel(), n)
        parents, members, count, size = [], [], [], []
        while len(parents) < conf.n_levels and n > 1:
            i_group = np.empty(n, dtype=np.int32)
            n_group = ember.fortran.us_group(*graph, i_group)
            if n_group == n:
                break
            first, member = _rows(i_group, np.arange(n, dtype=np.int32), n_group)
            start = np.empty(n_group + 1, dtype=np.int32)
            i_other = np.empty(graph[1].size, dtype=np.int32)
            mark = np.empty(n_group, dtype=np.int32)
            _meshfort.us_group_rows(
                *graph, i_group, first, member, mark, start, i_other
            )
            graph = start, i_other[: start[-1]]
            size.append(np.bincount(i_group, size[-1] if size else None))
            parents.append(i_group)
            members.append(member)
            count.append(np.diff(first))
            n = n_group
        level = np.cumsum([0] + [s.size for s in size]).astype(np.int32)

        # The members of all the groups in one list, groups of nodes first
        members[1:] = [m + place for place, m in zip(level, members[1:])]
        # A smooth residual gains the same from every level
        gain = [
            conf.fac_mgrid * 0.5**lev * s ** (1.0 / 3.0) for lev, s in enumerate(size)
        ]
        start = np.concatenate([[0], np.cumsum(np.concatenate(count))])
        n_group = level[-1]
        self.lists = {
            "start": start.astype(np.int32),
            "i_member": np.concatenate(members).astype(np.int32),
        }
        self.i_group, self.level = parents[0], level
        self.gain = np.concatenate(gain).astype(np.float32)
        self.rate, self.dt_group = _alloc(n_group), _alloc(n_group)
        self.corr = _alloc(8, n_group)
        self.change = _alloc(8, level[1])
        # One for each stage, as each has the residual of a state of its own
        self.memory = [_alloc(8, level[1]) for _ in range(max(conf.n_stage, 1))]
        self.conf = conf

    @staticmethod
    def _graph(a, b, n):
        """Neighbours of each of `n` items, ascending, from the pairs `(a, b)`."""
        apart = a != b
        a, b = a[apart].astype(np.int64), b[apart]
        # np.unique hashes, which takes several times as long as this
        pair = np.sort(np.minimum(a, b) * n + np.maximum(a, b))
        pair = pair[np.diff(pair, prepend=-1) != 0]
        a, b = pair // n, pair % n
        return _rows(np.concatenate([b, a]), np.concatenate([a, b]), n)

    def correct(self, resid, dt_node, i_stage, first):
        """Add the coarse correction to `resid`, or on the `first` step only record
        what the next needs."""
        ember.fortran.us_coarse(
            resid=resid,
            dt_node=dt_node,
            i_group=self.i_group,
            level=self.level,
            dt_group=self.dt_group,
            change=self.change,
            rf=self.conf.lag_mgrid,
            memory=self.memory[i_stage],
            corr=self.corr,
            first=first,
            **self.lists,
        )

    def record_change(self, x, x0, dt_node):
        """Take in the change of the last step from `x0` to `x`, before the time step
        moves on, and copy `x` to `x0`."""
        ember.fortran.us_coarse_change(
            x=x,
            x0=x0,
            dt_node=dt_node,
            cfl=self.conf.cfl,
            rate=self.rate,
            corr=self.corr,
            change=self.change,
            **self.lists,
        )

    def update_timestep(self, dt_node):
        """Time steps of the groups from those of the nodes."""
        ember.fortran.us_coarse_timestep(
            dt_node=dt_node,
            level=self.level,
            gain=self.gain,
            rate=self.rate,
            dt_group=self.dt_group,
            **self.lists,
        )


class _March:
    """Everything one march owns: the mesh as the kernels want it, the state, and
    their scratch, all allocated here and never during a step.

    The conserved variables are marched in :attr:`cons`, components first, and
    copied back to the nodes of the block by :meth:`write_back`. They are the
    first five components of :attr:`state`, which the kernels take, and whose other
    three are zero.
    """

    def __init__(self, block, conf):
        if not isinstance(block, UnstructuredBlock) or not block.n_cell:
            raise TypeError(
                "UnstructuredSolver needs an UnstructuredBlock that has cells."
            )
        unknown = set(block.bconds) - set(block.patch)
        if unknown:
            raise ValueError(f"Boundary conditions on no patch: {sorted(unknown)}.")
        self.block, self.conf = block, conf
        nodes = block.nodes
        self.fluid = nodes.fluid
        self.Omega = np.float32(nodes.Omega_nd)
        self.r = np.array(nodes.r_nd, dtype=np.float32)
        n_node = block.n_node

        # The transpose of an array in C order is the same memory in the order
        # of the kernels, components first
        start, self.i_neighbour, self.gain = _smoothing_neighbours(block)
        self.start_neighbour = start.T
        # Differences off the boundary
        self.off = _alloc(8, max(int(start[:, 3].max()) + 1, 1))
        self.S = _alloc(4, block.n_face)
        self.S[:3] = block.dA_nd.T
        self.S[2] *= block._to_faces(self.r)
        self.S[3] = self.Omega * self.S[2]

        # Boundary conditions
        kinds = {Inlet: _InletNodes, Outlet: _OutletNodes}
        self.labels = {kind: [] for kind in kinds}
        self.bconds = []
        for label, bcond in block.bconds.items():
            if type(bcond) not in kinds:
                raise TypeError(f"Patch {label!r} must be an Inlet or an Outlet.")
            i_node = np.unique(block.i_face[block.patch[label]])
            self.bconds.append(kinds[type(bcond)](bcond, block, i_node))
            self.labels[type(bcond)].append(label)
        for kind, labels in self.labels.items():
            if not labels:
                raise ValueError(f"The block needs at least one {kind.__name__}.")
        walls = [label for label in block.patch if label not in block.bconds]
        self.i_wall = np.concatenate(
            [np.empty(0, dtype=np.int32), *(block.patch[label] for label in walls)]
        )
        self.i_wall_node, proj = _wall_projection(block, walls)
        self.proj = proj.astype(np.float32).T.copy(order="F")
        self.i_set = np.unique(np.concatenate([b.i_node for b in self.bconds]))

        self.state, self.state0 = _alloc(8, n_node), _alloc(8, n_node)
        self.cons, self.cons0 = self.state[:5], self.state0[:5]
        self.resid = _alloc(8, n_node)
        # Only the scree scheme needs the last residual
        self.rprev = None if conf.n_stage else _alloc(8, n_node)
        self.rho, self.u, self.P = _alloc(n_node), _alloc(n_node), _alloc(n_node)
        self.T, self.a, self.dt_node = _alloc(n_node), _alloc(n_node), _alloc(n_node)
        # Smoothing of the flow and the residual borrow q, which is made again after
        # them, and another like it that the equation of state borrows too
        self.q, self.work = _alloc(8, n_node), _alloc(8, n_node)
        self.rfac = np.zeros(8, dtype=np.float32)
        self.state_avg = _alloc(8, n_node) if conf.n_step_avg > 1 else None
        self.i_step = 0

        if block.i_face.shape[1] == 3:
            self.kernels = _TetKernels(block, self.i_wall)
        else:
            self.kernels = _HexKernels(block, self.S, self.i_wall)
        self.graph = block.i_node_node
        self.groups = None
        if conf.n_levels and conf.fac_mgrid:
            self.groups = _Groups(block, conf)
        # The polar source is what balances a uniform pressure
        self.source, self.K = _alloc(n_node), _alloc(n_node)
        self.q[7] = 1.0
        self.update_residual()
        self.K[:] = -self.resid[2]

        self._check_smoothing()
        self.cons[:] = nodes.conserved_nd.T
        self.P_offset = np.float32(0.0)
        self.update_pressure()
        self.P_offset = self.P.mean()
        self.update_bconds()
        self.apply_bconds()
        self.update_pressure()

    def _check_smoothing(self, n_iter=30):
        """Raise if the smoothing factors could make the filter amplify.

        The largest eigenvalue of each term comes from power iteration, which
        falls a little short of it. A sensor trades one factor for the other, so
        with it the larger of the two terms counts and not their sum.
        """
        conf = self.conf
        x, last = _alloc(*self.state.shape), _alloc(*self.state.shape)

        def largest(**factors):
            x[:] = np.random.default_rng(0).standard_normal(x.shape, dtype=np.float32)
            x[5:] = 0.0
            for _ in range(n_iter):
                x[:] /= np.sqrt(np.mean(x[:5] ** 2))
                last[:] = x
                self._filter(x, **factors)
                np.subtract(last, x, out=x)
            return 1.05 * float(np.sqrt(np.mean(x[:5] ** 2)))

        self.lambda_sf4 = largest(sf2=0.0, sf4=1.0)
        lambda_sf2 = largest(sf2=1.0, sf4=0.0)
        sf4 = conf.cfl * conf.sf4
        if conf.adaptive_smoothing:
            amount = max(
                self.lambda_sf4 * sf4,
                self.lambda_sf4 * max(sf4 - _SF2_MAX, 0.0) + lambda_sf2 * _SF2_MAX,
            )
            limit = f"cfl*{self.lambda_sf4:.1f}*sf4"
        else:
            amount = self.lambda_sf4 * sf4 + lambda_sf2 * conf.cfl * conf.sf2
            limit = f"cfl*({self.lambda_sf4:.1f}*sf4 + {lambda_sf2:.1f}*sf2)"
        if amount > 2.0:
            raise ValueError(
                f"Smoothing factors sf4={conf.sf4} and sf2={conf.sf2} at a CFL of "
                f"{conf.cfl} would amplify the flow on this mesh. Keep "
                f"{limit} below 2; it is {amount:.2f}."
            )

    def _filter(self, x, sf2, sf4, adaptive=False, sf2_T=None):
        """Smooth ``x`` as :meth:`ember.grid.Grid.smooth` does a grid. The sensor is on
        the pressure and temperature last worked out, a step behind the flow."""
        ember.fortran.us_smooth(
            x=x,
            p=self.P,
            t=self.T,
            start=self.start_neighbour,
            i_node=self.i_neighbour,
            gain=self.gain,
            rate=self.kernels.rate_smooth,
            sf2_p=sf2,
            sf2_t=sf2 if sf2_T is None else sf2_T,
            sf4=sf4,
            s2_max=_SF2_MAX,
            adaptive=int(adaptive),
            g=self.q,
            off=self.off,
        )

    def get_convergence(self):
        """Monitors after a step: how far it moved the flow, and the flow through
        the inlet and outlet."""
        change = np.abs(self.cons - self.cons0).mean(axis=1, dtype=np.float64)
        change[3] /= self.block.nodes.r_mid_nd
        # As ember.average would, but that a patch may have no net flow
        s_node = self.fluid.get_s(self.rho, self.u)
        stations = []
        for kind, sign in ((Inlet, -1.0), (Outlet, 1.0)):
            faces = np.concatenate([self.block.patch[i] for i in self.labels[kind]])
            i_node = self.block.i_face[faces]
            rhoV = self.q[4:7][:, i_node].mean(axis=2, dtype=np.float64)
            flow = sign * np.einsum("xf,xf->f", rhoV, self.S[:3, faces])
            mdot = flow.sum()
            ho = flow @ self.q[3][i_node].mean(axis=1) / mdot
            s = flow @ s_node[i_node].mean(axis=1) / mdot
            stations.append((mdot * self.block.nodes.Nb, ho, s))
        mdot, ho, s = np.array(stations).T
        return ConvergenceStep(residual=change, mdot=mdot, ho=ho, s=s)

    def advance(self):
        """Take one step, from a flow that meets the boundary conditions, whose
        pressure is current, to another."""
        conf = self.conf
        if self.groups and self.i_step:
            self.groups.record_change(self.state, self.state0, self.dt_node)
        else:
            _buffers.par_copy(self.state0, self.state)
        if self.i_step % conf.n_step_dt == 0:
            self.update_timestep()
        n_stage = max(conf.n_stage, 1)
        for i_stage in range(n_stage):
            if i_stage:
                self.apply_bconds()
                self.update_pressure()
            self.update_residual()
            self.march(self.improve_residual(i_stage), conf.cfl / (n_stage - i_stage))
        self.i_step += 1
        self.smooth(self.state)
        self.update_bconds()
        self.apply_bconds()
        self.update_pressure()

    def apply_bconds(self):
        """Impose the boundary conditions: walls, then inlets and outlets, which
        have the last word where they meet."""
        if self.i_wall_node.size:
            ember.fortran.us_wall(
                self.state, self.r, self.Omega, self.i_wall_node, self.proj
            )
        for bcond in self.bconds:
            bcond.apply(self.cons)

    def check(self):
        """Raise :class:`~ember.grid.DivergenceError` on a NaN or a pressure that
        is not positive."""
        # The least of the pressures is NaN if any of them is
        if not self.P.min() > 0.0:
            bad = ~(self.P > 0.0)
            i = np.argmax(bad)
            x, r, t = self.block.nodes._xrt_nd[i] * self.block.nodes.L_ref
            raise DivergenceError(
                f"{bad.sum()} nodes of {bad.size} have a NaN or non-positive "
                f"pressure, the first being node {i} at x={x:.4g}, r={r:.4g}, "
                f"t={t:.4g}."
            )

    def improve_residual(self, i_stage):
        """The residual that stage `i_stage` marches with, from that of the flow: the
        scree scheme, multigrid and residual smoothing, any of which may be off."""
        conf = self.conf
        if self.rprev is not None:
            # The first step has no last residual, and so takes no lag
            ember.fortran.us_extrapolate(
                self.resid, self.rprev, 1.0 if self.i_step else 0.0
            )
        if not self.groups and not conf.sf_resid:
            return self.resid

        # The residual does not vanish where a boundary condition undoes part of
        # what it does, and must not reach the nodes round there. At a wall that part
        # comes out. An inlet or outlet still needs its own, as it takes the rest of
        # its state from the flow, but no other node may see it.
        if self.i_wall_node.size:
            ember.fortran.us_wall(
                self.resid, self.r, self.Omega, self.i_wall_node, self.proj
            )
        kept = self.resid[:, self.i_set]
        self.resid[:, self.i_set] = 0.0
        if self.groups:
            self.groups.correct(
                self.resid, self.dt_node, i_stage, first=self.i_step == 0
            )
        out = self.resid
        # Every other stage is enough to smooth, if the last is one
        if conf.sf_resid and (conf.n_stage - 1 - i_stage) % 2 == 0:
            start, i_other = self.graph
            ember.fortran.us_smooth_resid(
                resid=self.resid,
                start=start,
                i_other=i_other,
                sf=conf.sf_resid,
                work=self.work,
                y=self.q,
            )
            out = self.q
            kept /= 1.0 + conf.sf_resid
        out[:, self.i_set] += kept
        return out

    def march(self, resid, scale):
        """Set the flow to that before the step plus `scale` time steps of `resid`."""
        ember.fortran.us_march(
            cons=self.state,
            cons0=self.state0,
            resid=resid,
            dt_node=self.dt_node,
            scale=scale,
            dampin=self.conf.dampin,
            rfac=self.rfac,
        )

    def smooth(self, x):
        """Smooth ``x`` by the settings of the solver, for a step at its CFL."""
        conf = self.conf
        self._filter(
            x,
            conf.sf2 * conf.cfl,
            conf.sf4 * conf.cfl,
            adaptive=conf.adaptive_smoothing,
            sf2_T=None if conf.sf2_T is None else conf.sf2_T * conf.cfl,
        )

    def update_bconds(self):
        """Move the boundary conditions that follow the flow, once per step."""
        for bcond in self.bconds:
            bcond.update(self.cons)

    def update_pressure(self):
        """Pressure at the nodes from the flow, and what else follows from it."""
        ember.fortran.us_primitive(self.state, self.r, self.rho, self.u)
        # The fluid gives the enthalpy and temperature with the pressure
        h = _buffers.carve_view(self.work, (self.r.size,))
        self.fluid.get_P_h_T(self.rho, self.u, self.P, h, self.T)
        ember.fortran.us_pack(
            cons=self.state,
            r=self.r,
            p=self.P,
            k=self.K,
            p_offset=self.P_offset,
            omega=self.Omega,
            q=self.q,
            source=self.source,
        )

    def update_residual(self):
        """Residual at the nodes, summed over the cells round each."""
        self.kernels.residual(
            q=self.q,
            source=self.source,
            resid=self.resid,
            **self.kernels.residual_args,
        )

    def update_timestep(self):
        """Time step at the nodes, over the number of cells round each."""
        self.fluid.get_a(self.rho, self.u, out=self.a)
        self.kernels.timestep(
            q=self.q,
            r=self.r,
            a=self.a,
            omega=self.Omega,
            dt_node=self.dt_node,
            **self.kernels.timestep_args,
        )
        if self.groups:
            self.groups.update_timestep(self.dt_node)

    def write_back(self, state=None):
        """Copy the flow to the nodes of the block."""
        nodes = self.block.nodes
        nodes.conserved_nd[:] = (self.state if state is None else state)[:5].T
        nodes.update_cached_conserved()


@dataclass(frozen=True)
class UnstructuredSolver(BaseSolver):
    """Settings of a march on an unstructured mesh, with the names they have in
    :class:`~ember.solver.Solver`."""

    n_step: int = 5000
    """Number of steps."""

    n_step_log: int = 50
    """Steps between records of the convergence history."""

    n_step_avg: int = 1
    """Average the flow over this many steps at the end."""

    n_step_dt: int = 5
    """Steps between updates of the time step, which is held in between."""

    n_stage: int = 4
    """Runge-Kutta stages per step, or 0 for the scree scheme."""

    cfl: float = 2.5
    """CFL number. With the other defaults hexahedra take up to about 2.5 and
    tetrahedra 3.5."""

    sf_resid: float = 4.0
    """Implicit residual smoothing factor, or 0 for none. It takes two sweeps, over
    all neighbours at once, so this does not compare with that of the structured
    solver, which solves exactly along each direction in turn."""

    n_levels: int = 4
    """Most levels of groups of nodes for the multigrid, or 0 for none."""

    fac_mgrid: float = 0.25
    """Factor on the coarse correction, or 0 for no multigrid."""

    lag_mgrid: float = 0.25
    """Relaxation of the lagged term that makes the coarse correction vanish at
    convergence."""

    sf4: float = 0.005
    """Fourth-order smoothing factor, as strong as that of the structured solver for a
    wave along one direction of the mesh."""

    sf2: float = 1.0
    """Second-order smoothing factor, likewise. With :attr:`adaptive_smoothing`, the
    weight on the shock sensor. Without it, constant everywhere, and then far smaller
    values are wanted, such as 0.002."""

    sf2_T: float | None = None
    """Weight on the temperature limb of the sensor, or None for that on the
    pressure. Read only when :attr:`adaptive_smoothing` is set."""

    adaptive_smoothing: bool = True
    """Drive the second-order smoothing with the shock sensor of the structured
    solver. There is one to a node, from the mean over its neighbours, and not one to
    each direction."""

    dampin: float = 25.0
    """Limit on the change at a node over the mean change; 0 for none."""

    def __post_init__(self):
        if self.n_step_dt < 1:
            raise ValueError(f"n_step_dt must be >= 1, got {self.n_step_dt}.")
        if self.n_stage < 0:
            raise ValueError(f"n_stage must be >= 0, got {self.n_stage}.")
        if self.n_levels < 0:
            raise ValueError(f"n_levels must be >= 0, got {self.n_levels}.")
        if self.sf_resid < 0.0 or self.fac_mgrid < 0.0:
            raise ValueError("sf_resid and fac_mgrid must not be negative.")
        if not 0.0 < self.lag_mgrid <= 1.0:
            raise ValueError(
                f"lag_mgrid must be above 0 and at most 1, got {self.lag_mgrid}."
            )
        if not 0 <= self.n_step_avg <= self.n_step:
            raise ValueError(
                f"n_step_avg must be from 0 to n_step={self.n_step}, got "
                f"{self.n_step_avg}."
            )

    def run(self, grid, workdir=None):
        """March a volume of tetrahedra or hexahedra in place.

        Parameters
        ----------
        grid : UnstructuredBlock
            Volume block, with an initial guess on its nodes and the inlets and
            outlets in its ``bconds``. Patches with no entry are slip walls.
        workdir : str, optional
            Ignored; the solver runs in memory.

        Returns
        -------
        ConvergenceHistory
            One record every :attr:`n_step_log` steps. Its residuals are the mean
            change of each conserved variable over a whole step, smoothing
            included, and unlike the residual of the cells go to round-off as the
            march converges.
        """
        del workdir
        march = _March(grid, self)
        hist = ConvergenceHistory(shape=(-(-self.n_step // self.n_step_log),), n_row=1)
        for key, value in (
            ("n_node", grid.n_node),
            ("fluid", grid.nodes.fluid),
            ("_time_start", np.array(time.perf_counter(), dtype=np.float64)),
            ("i_log", -1),
        ):
            hist._set_metadata_by_key(key, value)

        for i_step in range(self.n_step):
            try:
                march.check()
            except DivergenceError as err:
                logger.error("Solver diverged at step %d: %s", i_step, err)
                hist.diverged = True
                break
            march.advance()
            if i_step % self.n_step_log == 0:
                hist.record_convergence(i_step, march.get_convergence())
                logger.info("%s", hist.format_message(n_step=self.n_step))
            if march.state_avg is not None and i_step >= self.n_step - self.n_step_avg:
                march.state_avg += march.state / np.float32(self.n_step_avg)
        average = march.state_avg if not hist.diverged else None
        march.write_back(average)
        return hist.trim()

    def soft(self, n_step=None):
        """Return a copy detuned for a robust start; see :meth:`ember.solver.BaseSolver.soft`."""
        return replace(
            self,
            n_step=self.n_step if n_step is None else n_step,
            cfl=1.0 if self.n_stage > 0 else 0.4,
            sf2=0.02,
            sf4=0.02,
            adaptive_smoothing=False,
            dampin=10.0,
            n_levels=0,
            n_step_avg=1,
        )
