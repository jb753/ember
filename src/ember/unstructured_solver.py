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

This is a prototype. It has no viscous terms, residual smoothing, multigrid, shock
sensor or periodicity, and its inlet and outlet reflect waves.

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
from ember import _buffers
from ember.convergence_history import ConvergenceHistory
from ember.grid import ConvergenceStep, DivergenceError
from ember.solver import BaseSolver
from ember.unstructured import UnstructuredBlock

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
    """Neighbours of each node in the filter, and directions it is free to move in.

    Returns ``(start, i_node, n_free)`` as ``us_smooth`` takes them. A
    neighbour counts if it is on every boundary patch the node is on, so that the
    filter acts along boundaries and not across them.
    """
    if len(block.patch) > 64:
        raise ValueError(f"At most 64 boundary patches, got {len(block.patch)}.")
    on = np.zeros(block.n_node, dtype=np.uint64)
    n_patch = np.zeros(block.n_node, dtype=np.int32)
    for bit, faces in enumerate(block.patch.values()):
        i_node = np.unique(block.i_face[faces])
        on[i_node] |= np.uint64(1 << bit)
        n_patch[i_node] += 1

    row_start, col = block.i_node_node
    row = np.repeat(np.arange(block.n_node, dtype=np.int32), np.diff(row_start))
    counts = (on[row] & ~on[col]) == 0  # Counts for this node
    counted_by = (on[col] & ~on[row]) == 0  # Counts this node
    # Those that only count, then both ways, then only counted by
    group = np.where(counts, np.where(counted_by, 1, 0), 2)
    keep = counts | counted_by
    row, col, group = row[keep], col[keep], group[keep]
    order = np.argsort(row.astype(np.int64) * 3 + group, kind="stable")

    start = np.zeros((block.n_node, 4), dtype=np.int32)
    for g in range(3):
        start[:, g + 1] = np.bincount(row[group == g], minlength=block.n_node)
    start[1:, 0] = np.cumsum(start.sum(axis=1))[:-1]
    np.cumsum(start, axis=1, out=start)
    return start, col[order], np.maximum(3 - n_patch, 0).astype(np.int32)


def _alloc(*shape):
    """Zeros in Fortran order, on a cache line as the kernels like it."""
    size = int(np.prod(shape))
    buf = np.zeros(size + 16, dtype=np.float32)
    start = -buf.ctypes.data % 64 // buf.itemsize
    return buf[start : start + size].reshape(shape, order="F")


class _HexResidual:
    """What ``us_residual_hex`` needs of a mesh of hexahedra, by argument."""

    def __init__(self, block, S, i_wall, start_cell, i_node_cell):
        self.kernel = ember.fortran.us_residual_hex
        self.args = {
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


class _TetResidual:
    """What ``us_residual_tet`` needs of a mesh of tetrahedra, by argument."""

    def __init__(self, block, i_wall):
        self.kernel = ember.fortran.us_residual_tet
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

        self.args = {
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
    def _rows(row, n_row):
        """Where each row starts in a list sorted by row."""
        start = np.zeros(n_row + 1, dtype=np.int32)
        np.cumsum(
            np.bincount(np.asarray(row, dtype=int), minlength=n_row), out=start[1:]
        )
        return start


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
        n_node, n_face, n_cell = block.n_node, block.n_face, block.n_cell

        # The transpose of an array in C order is the same memory in the order
        # of the kernels, components first
        self.i_cell_face = block.i_cell_face.T
        self.i_cell_node = block.i_cell_node.T
        self.start_cell, self.i_node_cell = block.i_node_cell
        start, self.i_neighbour, self.n_free = _smoothing_neighbours(block)
        self.start_neighbour = start.T
        dA = block.dA_nd
        self.S = _alloc(4, n_face)
        self.S[:3] = dA.T
        self.S[2] *= block._to_faces(self.r)
        self.S[3] = self.Omega * self.S[2]
        self.area = np.sqrt(np.einsum("fx,fx->f", dA, dA))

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

        self.state, self.state0 = _alloc(8, n_node), _alloc(8, n_node)
        self.cons, self.cons0 = self.state[:5], self.state0[:5]
        self.resid = _alloc(8, n_node)
        # The scree scheme keeps the last residual; Runge-Kutta reads none
        self.rprev = self.resid if conf.n_stage else _alloc(8, n_node)
        self.lag = 0.0
        self.rho, self.u, self.P = _alloc(n_node), _alloc(n_node), _alloc(n_node)
        self.a, self.dt_node, self.dt_cell = (
            _alloc(n_node),
            _alloc(n_node),
            _alloc(n_cell),
        )
        # The filter borrows q, which is made again after it, and another like it
        # that the equation of state borrows too
        self.q, self.work = _alloc(8, n_node), _alloc(8, n_node)
        self.rfac = np.zeros(8, dtype=np.float32)
        self.state_avg = _alloc(8, n_node) if conf.n_step_avg > 1 else None
        self.i_step = 0

        if block.i_face.shape[1] == 3:
            self.residual = _TetResidual(block, self.i_wall)
        else:
            self.residual = _HexResidual(
                block, self.S, self.i_wall, self.start_cell, self.i_node_cell
            )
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

        The largest eigenvalue of the fourth-order term comes from power
        iteration, which falls a little short of it. That of the second-order
        term is at most twice the directions a node is free to move in.
        """
        conf = self.conf
        x, last = _alloc(*self.state.shape), _alloc(*self.state.shape)
        x[:] = np.random.default_rng(0).standard_normal(x.shape, dtype=np.float32)
        for _ in range(n_iter):
            x /= np.sqrt(np.mean(x**2))
            last[:] = x
            self._filter(x, sf2=0.0, sf4=1.0)
            np.subtract(last, x, out=x)
        self.lambda_sf4 = 1.05 * float(np.sqrt(np.mean(x**2)))
        amount = conf.cfl * (self.lambda_sf4 * conf.sf4 + 6.0 * conf.sf2)
        if amount > 2.0:
            raise ValueError(
                f"Smoothing factors sf4={conf.sf4} and sf2={conf.sf2} at a CFL of "
                f"{conf.cfl} would amplify the flow on this mesh. Keep "
                f"cfl*({self.lambda_sf4:.1f}*sf4 + 6*sf2) below 2; it is {amount:.2f}."
            )

    def _filter(self, x, sf2, sf4):
        ember.fortran.us_smooth(
            x=x,
            start=self.start_neighbour,
            i_node=self.i_neighbour,
            n_free=self.n_free,
            sf2=sf2,
            sf4=sf4,
            g=self.q,
            filt=self.work,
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
        _buffers.par_copy(self.state0, self.state)
        if self.i_step % conf.n_step_dt == 0:
            self.update_timestep()
        self.i_step += 1
        self.update_residual()
        if conf.n_stage == 0:
            # The first step has no last residual, and so takes no lag
            self.march(conf.cfl, lag=self.lag)
            _buffers.par_copy(self.rprev, self.resid)
            self.lag = 1.0
        else:
            for i_stage in range(conf.n_stage):
                if i_stage:
                    self.apply_bconds()
                    self.update_pressure()
                    self.update_residual()
                self.march(conf.cfl / (conf.n_stage - i_stage), lag=0.0)
        self._filter(self.state, conf.sf2 * conf.cfl, conf.sf4 * conf.cfl)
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

    def march(self, scale, lag):
        ember.fortran.us_march(
            cons=self.state,
            cons0=self.state0,
            resid=self.resid,
            rprev=self.rprev,
            dt_node=self.dt_node,
            scale=scale,
            lag=lag,
            dampin=self.conf.dampin,
            rfac=self.rfac,
        )

    def update_bconds(self):
        """Move the boundary conditions that follow the flow, once per step."""
        for bcond in self.bconds:
            bcond.update(self.cons)

    def update_pressure(self):
        """Pressure at the nodes from the flow, and what else follows from it."""
        ember.fortran.us_primitive(self.state, self.r, self.rho, self.u)
        # The fluid gives the enthalpy and temperature with the pressure
        n = self.r.size
        h, T = _buffers.carve_view(self.work, (n,), (n,))
        self.fluid.get_P_h_T(self.rho, self.u, self.P, h, T)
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
        self.residual.kernel(
            q=self.q,
            source=self.source,
            resid=self.resid,
            **self.residual.args,
        )

    def update_timestep(self):
        """Time step at the nodes, over the number of cells round each."""
        self.fluid.get_a(self.rho, self.u, out=self.a)
        ember.fortran.us_timestep(
            q=self.q,
            r=self.r,
            a=self.a,
            omega=self.Omega,
            s=self.S,
            area=self.area,
            i_cell_node=self.i_cell_node,
            i_cell_face=self.i_cell_face,
            start=self.start_cell,
            i_cell=self.i_node_cell,
            dt_cell=self.dt_cell,
            dt_node=self.dt_node,
        )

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
    """CFL number. The time step of a node is the least of the cells round it, and
    of a cell the least over its faces."""

    sf4: float = 0.008
    """Fourth-order smoothing factor."""

    sf2: float = 0.002
    """Second-order smoothing factor, constant everywhere. There is no shock
    sensor, so this is not the `sf2` of the structured solver's default."""

    dampin: float = 25.0
    """Limit on the change at a node over the mean change; 0 for none."""

    def __post_init__(self):
        if self.n_step_dt < 1:
            raise ValueError(f"n_step_dt must be >= 1, got {self.n_step_dt}.")
        if self.n_stage < 0:
            raise ValueError(f"n_stage must be >= 0, got {self.n_stage}.")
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
            dampin=10.0,
            n_step_avg=1,
        )
