"""Tests for the tetrahedral solver (ember.unstructured_solver).

Module tested: ember.unstructured_solver, ember/_fortran/unstructured.f90

Each kernel is held to a plain numpy version of it here, in double precision.

Test cases, on tetrahedra and hexahedra where both apply:
- test_residual_matches_reference
- test_edges_match_cells: fluxes along the edges of tetrahedra tend to those through
  the faces of the cells, at second order inside
- test_residual_conserves: the flow inside does not change the sum of the residuals
- test_uniform_flow_has_no_residual
- test_residual_converges: to the exact divergence
- test_residual_theta_invariant: turning the mesh changes nothing
- test_timestep_matches_reference
- test_timestep_of_cubes: against the sum over edges it stands for
- test_timestep_held: for n_step_dt steps
- test_march_limits: the update and its limiter
- test_extrapolate: the scree lag
- test_smooth_resid_matches_reference: and constants are kept
- test_groups: every node in one, groups connected and about eight to one
- test_coarse_correction_matches_reference: over two steps, for the lagged term
- test_wall_projection: no flow through walls that turn, or along the third at a corner
- test_wall_patch_with_a_corner_refused
- test_smoother_matches_reference: and so L^T is the adjoint of L
- test_smoother_matches_structured: with and without the sensor, for a wave along each
  direction of a mesh
- test_smoothing_rate_is_that_of_structured: for cells of any proportions
- test_smoother_damps: constants kept, noise never grown, every node but corners damped
- test_smoothing_limit_enforced
- test_threads_do_not_matter: kernels give the same answer on any number of threads
- test_no_walls: a block may have none
- test_one_group: nor need it have nodes for every level
- test_uniform_flow_stays: over 1000 steps of either scheme
- test_no_growing_modes: noise dies away
- test_converged_flow_does_not_depend_on_cfl
- test_converged_flow_does_not_depend_on_node_timestep
- test_converged_flow_does_not_depend_on_multigrid
- test_residual_smoothing_error_falls_with_refinement
- test_acceleration_converges_faster: than without, in steps
- test_loss_falls_with_refinement: on regular and irregular meshes
- test_hexahedra_match_structured: the converged flow is that of the structured solver
- test_run_writes_back_and_records: history, averaging and divergence
- test_run_validates
"""

import ember.fortran
import numpy as np
import pytest

from ember.block import Block
from ember.cases import build_duct_grid
from ember.fluid import PerfectFluid
from ember.grid import Grid
from ember.solver import Solver
from ember.unstructured import UnstructuredBlock
from ember.unstructured_solver import (
    Inlet,
    Outlet,
    UnstructuredSolver,
    _cons,
    _March,
    _rho_u,
)

PO, TO, P_OUT = 1e5, 300.0, 0.93e5
SMALL = (13, 5, 5)
both_cells = pytest.mark.parametrize("split", [True, False], ids=["tet", "hex"])


def make_duct(shape=(17, 7, 7), bump=0.15, jitter=0.0, turn=0.0, swirl=0.0, split=True):
    """A duct of unit side and length 3 at radius 5, its outer wall drawn in by the
    fraction `bump` half way along, at the uniform state its ends call for."""
    a, b, c = np.meshgrid(*(np.linspace(0.0, 1.0, n) for n in shape), indexing="ij")
    rng = np.random.default_rng(0)
    for q, n in zip((a, b, c), shape):
        inside = (q > 1e-9) & (q < 1.0 - 1e-9)
        q += np.where(inside, jitter * rng.uniform(-0.5, 0.5, shape) / (n - 1), 0.0)
    block = Block(shape)
    block.set_x(3.0 * a)
    block.set_r(4.5 + b * (1.0 - bump * np.sin(np.pi * a) ** 2))
    block.set_t((c - 0.5) / 5.0 + turn)
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
    rho, u = fluid.set_P_T(PO, TO)
    ho, s, a_o = (f(rho, u) for f in (fluid.get_h, fluid.get_s, fluid.get_a))
    rho, u = fluid.set_P_s(P_OUT, s)
    V = np.sqrt(2.0 * (ho - fluid.get_h(rho, u)))
    T = fluid.get_T(rho, u)
    block.set_fluid(fluid.change_datum(P_OUT, T).change_ref(1.2, a_o, 287.0))
    block.set_Nb(1)
    block.set_P_T(np.full(shape, P_OUT), np.full(shape, T))
    block.set_Vxrt(np.stack([np.full(shape, V), 0.0 * a, swirl * V + 0.0 * a], -1))
    tets = UnstructuredBlock.from_structured(block, split=split)
    tets.bconds["i0"] = Inlet(Po=PO, To=TO)
    tets.bconds["i1"] = Outlet(P=P_OUT)
    return tets


def make_march(tets, noise=0.0, **conf):
    march = _March(tets, UnstructuredSolver(**conf))
    if noise:
        # Change every variable at every node, for no term to be zero
        rng = np.random.default_rng(1)
        size = np.array([1.0, 0.3, 0.3, 1.5, 2.0])[:, None] * noise
        march.cons += (size * rng.standard_normal(march.cons.shape)).astype("f4")
        march.update_pressure()
    return march


class Reference:
    """The scheme in numpy and double precision, on the mesh of a march."""

    def __init__(self, march):
        block = march.block
        self.march, self.block, self.fluid = march, block, march.fluid
        self.r = np.asarray(block.nodes.r_nd, dtype=float)
        self.dA = block.dA_nd.astype(float)
        self.i_face, self.i_cell_node = block.i_face, block.i_cell_node
        self.Omega, self.P_offset = float(march.Omega), float(march.P_offset)
        self.n_cell_of = np.bincount(self.i_cell_node.ravel()).astype(float)
        self.boundary = np.flatnonzero(block.i_face_cell[:, 1] < 0)
        self.is_tet = self.i_face.shape[1] == 3
        faces = np.abs(block.i_cell_face) - 1
        self.dA_cell = -np.sign(block.i_cell_face)[..., None] * self.dA[faces]

        # L as a list of (row, column) pairs, from the definition
        on = np.zeros((block.n_node, len(block.patch)), dtype=bool)
        for i, faces in enumerate(block.patch.values()):
            on[self.i_face[faces].ravel(), i] = True
        gain = [0.0, 1.0, 1.5, 1.75] if self.is_tet else [0.0, 1.0, 2.0, 3.0]
        self.d = np.array(gain)[np.maximum(3 - on.sum(axis=1), 0)]
        a, b = self.i_face.ravel(), np.roll(self.i_face, 1, axis=1).ravel()
        pairs = np.unique(
            np.concatenate([a, b]) * block.n_node + np.concatenate([b, a])
        )
        row, col = pairs // block.n_node, pairs % block.n_node
        # For each patch a node is on, the node most nearly straight off it and the one
        # most nearly straight on from there, on all the other patches of the first
        x, r, t = np.asarray(block.nodes._xrt_nd, dtype=float)[:].T

        def straight(i, direction, patches, p_off=None):
            j = col[row == i]
            j = j[on[j][:, patches].all(axis=1)]
            j = j if p_off is None else j[~on[j, p_off]]
            d = np.stack([x[j] - x[i], r[j] - r[i], (r[j] + r[i]) / 2 * (t[j] - t[i])])
            along = direction @ d / np.linalg.norm(d, axis=0)
            best = along.argmax()
            return j[best], d[:, best]

        self.off = []
        for p, faces in enumerate(block.patch.values()):
            for i in np.flatnonzero(on[:, p]):
                normal = self.dA[faces][(self.i_face[faces] == i).any(axis=1)].sum(
                    axis=0
                )
                patches = np.flatnonzero(on[i] & (np.arange(on.shape[1]) != p))
                j, d = straight(i, -normal, patches, p)
                self.off.append((i, j, straight(j, d, patches)[0]))
        self.off = np.array(self.off).T
        counts = (~on[row] | on[col]).all(axis=1) & (self.d[row] > 0)
        self.row, self.col = row[counts], col[counts]
        self.degree = np.bincount(self.row, minlength=block.n_node).astype(float)

        # The source balances a uniform pressure
        q = np.zeros((9, block.n_node))
        q[8] = 1.0
        self.K = -(self.from_edges(q) if self.is_tet else self.from_cells(q))[2]

    def P(self, cons):
        return self.fluid.get_P(*_rho_u(cons, self.r)).astype(float)

    def flux(self, q, dA, r, open_=1.0):
        """Flow through areas `dA` at radius `r` of the averages `q`."""
        mdot = open_ * (q[0] * dA[:, 0] + q[1] * dA[:, 1] + q[2] * r * dA[:, 2])
        torque = q[8] * r * dA[:, 2]
        return np.stack(
            [
                mdot,
                q[3] * mdot + q[8] * dA[:, 0],
                q[4] * mdot + q[8] * dA[:, 1],
                q[5] * mdot + torque,
                q[6] * mdot + self.Omega * torque,
            ]
        )

    def averaged(self, cons):
        """What the fluxes average: rho*(Vx, Vr, Vt_rel/r), then Vx, Vr, r*Vt, ho,
        r and the pressure."""
        rho, r, P = cons[0], self.r, self.P(cons)
        W = rho * (cons[3] / rho / r**2 - self.Omega)
        pm = [cons[1] / rho, cons[2] / rho, cons[3] / rho, (cons[4] + P) / rho]
        return np.stack([cons[1], cons[2], W, *pm, r, P - self.P_offset])

    def scatter(self, out, i_node, values, sign=1.0):
        for m in range(5):
            np.add.at(out[m], i_node, sign * values[m])

    def from_cells(self, q):
        """Sum round each node of the residuals of the cells, from the flow through
        their faces."""
        qf = q[:, self.i_face].mean(axis=2)
        is_open = np.ones(self.dA.shape[0])
        is_open[self.march.i_wall] = 0.0
        flow = self.flux(qf, self.dA, self.r[self.i_face].mean(axis=1), is_open)
        cells = self.block.i_face_cell
        inside = cells[:, 1] >= 0
        resid = np.zeros((5, self.block.n_cell))
        self.scatter(resid, cells[:, 0], flow, -1.0)
        self.scatter(resid, cells[inside, 1], flow[:, inside])
        out = np.zeros((5, self.r.size))
        for corner in self.i_cell_node.T:
            self.scatter(out, corner, resid)
        return out

    def edges(self):
        """Ends and area of each edge of each tetrahedron, over all cells in turn."""
        faces = np.abs(self.block.i_cell_face) - 1
        # Area opposite each node, that face being the one without the node
        without = (
            self.i_face[faces][:, None] != self.i_cell_node[:, :, None, None]
        ).all(axis=-1)
        dA = np.einsum("cnf,cfx->cnx", without, self.dA_cell)
        for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            a, b = self.i_cell_node[:, i], self.i_cell_node[:, j]
            yield a, b, (dA[:, j] - dA[:, i]) / 3.0

    def from_edges(self, q):
        """The same on tetrahedra, from the edges of each cell in turn."""
        out = np.zeros((5, self.r.size))
        for a, b, dA in self.edges():
            mid = 0.5 * (q[:, a] + q[:, b])
            flow = self.flux(mid, dA, 0.5 * (self.r[a] + self.r[b]))
            self.scatter(out, a, flow)
            self.scatter(out, b, flow, -1.0)
        nodes, dA = self.i_face[self.boundary], self.dA[self.boundary]
        is_open = ~np.isin(self.boundary, self.march.i_wall)
        for k in range(3):
            weight = np.full(3, 0.125)
            weight[k] = 0.75
            flow = self.flux(
                q[:, nodes] @ weight, 4.0 / 3.0 * dA, self.r[nodes] @ weight, is_open
            )
            self.scatter(out, nodes[:, k], flow, -1.0)
        return out

    def residual(self, cons):
        q = self.averaged(cons)
        out = self.from_edges(q) if self.is_tet else self.from_cells(q)
        out[2] += self.K * (q[8] + cons[3] ** 2 / cons[0] / self.r**2)
        return out

    def timestep(self, cons):
        """Time step of each node over its number of cells."""
        a = self.fluid.get_a(*_rho_u(cons, self.r)).astype(float)
        V = np.stack([cons[1], cons[2], cons[3] / self.r]) / cons[0]
        V[2] -= self.Omega * self.r
        if self.is_tet:
            T = self.metric()
            trace = np.einsum("nxx->n", T)
            speed = np.sqrt(np.einsum("xn,nxy,yn->n", V, T, V))
            size = np.sqrt(np.linalg.eigvalsh(T).max(axis=1))
            return 1.0 / (np.sqrt(trace) * (speed + a * size))
        q = self.averaged(cons)[:, self.i_cell_node].mean(axis=2)
        a = a[self.i_cell_node].mean(axis=1)
        r = self.r[self.i_cell_node].mean(axis=1)
        faces = np.abs(self.block.i_cell_face) - 1
        dA = self.dA[faces].copy()
        size = np.linalg.norm(dA, axis=2)
        dA[..., 2] *= self.r[self.i_face].mean(axis=1)[faces]
        V = np.stack([q[3], q[4], q[5] / r**2 - self.Omega], -1)
        lam = np.abs(np.einsum("cfx,cx->cf", dA, V)) + a[:, None] * size
        dt_cell = 1.0 / lam.max(axis=1)
        dt_node = np.full(self.r.size, np.inf)
        np.minimum.at(dt_node, self.i_cell_node, dt_cell[:, None])
        return dt_node / self.n_cell_of

    def areas(self):
        """Node and area of each end of each edge, those of an edge being summed
        over cells, and of each corner of each boundary face."""
        a, b, dA = (np.concatenate(x) for x in zip(*self.edges()))
        turned = np.where(a < b, 1.0, -1.0)[:, None]
        pair, at = np.unique(
            np.minimum(a, b) * self.r.size + np.maximum(a, b), return_inverse=True
        )
        S = np.zeros((pair.size, 3))
        np.add.at(S, at, 0.5 * turned * dA)
        corner = np.tile(4.0 / 3.0 * self.dA[self.boundary], (3, 1))
        ends = [pair // self.r.size, pair % self.r.size]
        i_node = np.concatenate([*ends, self.i_face[self.boundary].T.ravel()])
        return i_node, np.concatenate([S, S, corner])

    def metric(self, corners=True):
        i_node, S = self.areas()
        if not corners:
            n_edge_end = i_node.size - 3 * self.boundary.size
            i_node, S = i_node[:n_edge_end], S[:n_edge_end]
        size = np.linalg.norm(S, axis=1)[:, None, None]
        T = np.zeros((self.r.size, 3, 3))
        np.add.at(T, i_node, S[:, :, None] * S[:, None, :] / np.maximum(size, 1e-30))
        return T

    def smooth_resid(self, resid, sf):
        """Two Jacobi sweeps of the implicit residual smoothing."""
        start, i_other = self.block.i_node_node
        x = resid
        for _ in range(2):
            mean = np.add.reduceat(x[:, i_other], start[:-1], axis=1) / np.diff(start)
            x = (resid + sf * mean) / (1.0 + sf)
        return x

    def L(self, x):
        out = np.zeros_like(x)
        np.add.at(out, self.row, x[self.col])
        return np.where(self.degree > 0, out / np.maximum(self.degree, 1.0) - x, 0.0)

    def smooth(self, cons, sf2, sf4, sf2_T=None, s2_max=0.25):
        """With `sf2_T` the factors are weights on the sensor."""
        if sf2_T is not None:
            nu = np.zeros(self.r.size)
            for weight, Q in ((sf2, self.march.P), (sf2_T, self.march.T)):
                dQ = self.d * self.L(Q.astype(float))
                nu = np.maximum(nu, weight * np.abs(dQ) / np.maximum(2 * Q + dQ, Q))
            nu = np.minimum(nu, s2_max)
            sf2 = nu.copy()
            np.maximum.at(sf2, self.off[0], nu[self.off[1]])
            sf4 = np.maximum(sf4 - sf2, 0.0)
        out = []
        for x in cons:
            D = self.d * self.L(x)
            off = np.zeros(self.r.size)
            i, j, k = self.off
            np.add.at(off, i, x[i] - 2.0 * x[j] + x[k])
            change = sf2 * D - sf4 / 1.5 * self.d * self.L(D)
            change -= (sf2 + sf4 / 6.0) * off
            out.append(x + self.rate() * change)
        return np.array(out)

    def rate(self):
        """Time step over that of the structured solver, from the areas of the edges."""
        if not self.is_tet:
            return 1.0
        T, T_edges = self.metric(), self.metric(corners=False)
        step = np.sqrt(np.einsum("nxx->n", T) * np.linalg.eigvalsh(T)[:, 2])
        Lambda = np.linalg.eigvalsh(T_edges)[:, 2]
        return Lambda**0.75 * np.einsum("nxx->n", T_edges) ** 0.25 / 1.5 / step

    def step(self, cons, cfl, sf2, sf4):
        """One Runge-Kutta step with no limiter."""
        march = self.march

        def apply(cons):
            i, r = march.i_wall_node, self.r
            wall = self.Omega * cons[0, i] * r[i]
            V = np.stack([cons[1, i], cons[2, i], cons[3, i] / r[i] - wall])
            V = np.einsum("xyn,yn->xn", march.proj.astype(float), V)
            cons[1, i], cons[2, i], cons[3, i] = V[0], V[1], (V[2] + wall) * r[i]
            for bcond in march.bconds:
                bcond.apply(cons)
            return cons

        cons0 = cons
        dt = self.timestep(cons)
        for alpha in (0.25, 1.0 / 3.0, 0.5, 1.0):
            cons = cons0 + alpha * cfl * dt * self.residual(cons)
            if alpha < 1.0:
                cons = apply(cons)
        cons = self.smooth(cons, sf2 * cfl, sf4 * cfl)
        for bcond in march.bconds:
            bcond.update(cons)
        return apply(cons)


def assert_close(a, b, rtol):
    """Each variable to within `rtol` of its largest value."""
    for m, (x, y) in enumerate(zip(np.atleast_2d(a), np.atleast_2d(b))):
        assert np.abs(x - y).max() < rtol * np.abs(y).max(), m


@pytest.fixture(scope="module", params=[True, False], ids=["tet", "hex"])
def noisy(request):
    """A march with every term at work, rotation included, and its reference."""
    tets = make_duct(jitter=0.3, swirl=0.4, split=request.param)
    tets.nodes.set_Omega(20.0)
    march = make_march(tets, noise=0.02)
    march.update_timestep()
    march.update_residual()
    return march, Reference(march)


def inner_nodes(block):
    """Nodes with no cell that has a face on the boundary."""
    inside = np.ones(block.n_node, dtype=bool)
    edge = block.i_face_cell[block.i_face_cell[:, 1] < 0, 0]
    inside[block.i_cell_node[edge]] = False
    return inside


def test_residual_matches_reference(noisy):
    march, ref = noisy
    assert_close(march.resid[:5], ref.residual(march.cons.astype(float)), 1e-4)
    assert (march.resid[5:] == 0.0).all()


def test_edges_match_cells():
    err = []
    for n in (1, 2, 4):
        march = make_march(make_duct((8 * n + 1, 4 * n + 1, 4 * n + 1), jitter=0.2))
        march.block.nodes.set_Omega(20.0)
        march = _March(march.block, march.conf)
        ref = Reference(march)
        x, r, t = march.block.nodes._xrt_nd.astype(float).T
        # A smooth flow, tangent to the walls and turning with them
        cons = march.cons * (1.0 + 0.05 * np.sin(2 * x + 3 * r + 8 * t))
        height = 1.0 - 0.15 * np.sin(np.pi * x / 3.0) ** 2
        slope = -0.05 * np.pi * np.sin(2.0 * np.pi * x / 3.0) * (r - 4.5) / height
        gap = (r - 4.5) * (4.5 + height - r)
        Vt = ref.Omega * r + 0.2 * (1.0 - (10.0 * t) ** 2) * np.sin(x + r)
        cons[2] = cons[1] * slope + cons[0] * gap * np.sin(x + r)
        cons[3] = cons[0] * r * Vt
        q = ref.averaged(cons)
        cells = ref.from_cells(q)
        diff = ref.from_edges(q) - cells
        inside = inner_nodes(march.block)
        err.append(
            [
                [rms(d[on]) / rms(c[on]) for d, c in zip(diff, cells)]
                for on in (inside, slice(None))
            ]
        )
    err = np.array(err)
    assert (err[2, 0] < 0.45 * err[1, 0]).all()
    assert (err[2, 1] < 0.65 * err[1, 1]).all()
    assert err[2].max() < 0.03


def test_residual_conserves(noisy):
    march, _ = noisy
    before = march.state.copy()
    total = [(march.resid[:5].astype(float).sum(axis=1), march.source.sum(dtype=float))]
    resid = march.resid[:5].copy()
    size = np.abs(resid).sum(axis=1)
    inside = inner_nodes(march.block)
    rng = np.random.default_rng(7)
    try:
        march.cons[:, inside] *= 1.0 + 0.05 * rng.standard_normal(inside.sum())
        march.update_pressure()
        march.update_residual()
        assert (np.abs(march.resid[:5] - resid).sum(axis=1) > 0.01 * size).all()
        total.append((march.resid[:5].astype(float).sum(axis=1), march.source.sum()))
    finally:
        march.state[:] = before
        march.update_pressure()
        march.update_residual()
    for resid, source in total:
        resid[2] -= source
    assert (np.abs(total[1][0] - total[0][0]) < 1e-5 * size).all()


@both_cells
def test_uniform_flow_has_no_residual(split):
    march = make_march(make_duct(bump=0.0, jitter=0.3, split=split))
    march.update_residual()
    # Over the flow through one cell
    size = march.q[4].max() * np.linalg.norm(march.block.dA_nd, axis=1).max()
    assert np.abs(march.resid).max() < 1e-5 * size


@both_cells
def test_residual_converges(split):
    # A smooth flow that satisfies nothing. Its mass residual per volume is
    # -div(rho V), with rho V = (sin x cos(r - 5), cos x, sin 5t)
    err = []
    for n in (2, 4):
        shape = (12 * n + 1, 4 * n + 1, 4 * n + 1)
        tets = make_duct(shape, bump=0.1, split=split)
        march = make_march(tets)
        x, r, t = tets.nodes._xrt_nd.astype(float).T
        rhoV = [np.sin(x) * np.cos(r - 5.0), np.cos(x), np.sin(5.0 * t)]
        march.cons[1:4] = np.stack([rhoV[0], rhoV[1], r * rhoV[2]])
        march.update_pressure()
        march.update_residual()
        start, i_cell = tets.i_node_cell
        vol = np.add.reduceat(tets.vol_nd[i_cell].astype(float), start[:-1])
        want = -(np.cos(x) * np.cos(r - 5.0) + np.cos(x) / r + 5 * np.cos(5 * t) / r)
        # Not where a cell has a face on a wall, which this flow goes through
        err.append(rms((march.resid[0] / vol - want)[inner_nodes(tets)]))
    assert err[1] < 0.35 * err[0]


@both_cells
def test_residual_theta_invariant(split):
    resid = []
    for turn in (0.0, 0.25):
        march = make_march(make_duct(turn=turn, swirl=0.4, split=split), noise=0.02)
        march.update_residual()
        resid.append(march.resid[:5].copy())
    # As closely as the turned coordinates resolve the cells
    assert_close(resid[1], resid[0], 1e-3)


def test_timestep_matches_reference(noisy):
    march, ref = noisy
    dt_node = ref.timestep(march.cons.astype(float))
    np.testing.assert_allclose(march.dt_node, dt_node, rtol=2e-5)


def test_timestep_of_cubes():
    tets = make_duct((9, 9, 9), bump=0.0, swirl=0.4)
    march = make_march(tets)
    march.update_timestep()
    ref = Reference(march)
    i_node, S = ref.areas()
    cons = march.cons.astype(float)
    V = np.stack([cons[1], cons[2], cons[3] / ref.r]) / cons[0]
    over_edges = np.abs(np.einsum("ex,xe->e", S, V[:, i_node]))
    over_edges += march.a[i_node] * np.linalg.norm(S, axis=1)
    ratio = march.dt_node * np.bincount(i_node, over_edges)
    # At most the slack of the bound, and no more than it
    assert (ratio > 0.95).all()
    assert (ratio < 1.8).all()


def test_timestep_held():
    march = make_march(make_duct((9, 5, 5)), noise=0.02, n_step_dt=3)
    kept = []
    for _ in range(4):
        march.advance()
        kept.append(march.dt_node.copy())
    np.testing.assert_array_equal(kept[2], kept[0])
    assert not np.array_equal(kept[3], kept[0])


def random_state(rng, n):
    x = np.asfortranarray(rng.standard_normal((8, n)), dtype="f4")
    x[5:] = 0.0
    return x


def test_march_limits():
    rng = np.random.default_rng(2)
    n = 50
    cons0, resid = random_state(rng, n), random_state(rng, n)
    dt = rng.uniform(1.0, 2.0, n).astype("f4")
    cons, rfac = np.zeros_like(cons0), np.zeros(8, dtype="f4")

    def march(scale, dampin=2.0):
        ember.fortran.us_march(cons, cons0, resid, dt, scale, dampin, rfac)
        return cons - cons0

    # Unlimited at first, then by the mean change of the last call, which the
    # scale of that call does not matter to
    np.testing.assert_allclose(march(0.5), 0.5 * dt * resid, atol=1e-5)
    for scale in (0.5, 2.0):
        change = scale * dt * resid
        mean = np.abs(change).mean(axis=1)[:5, None]
        limited = change / (1.0 + (np.abs(change[:5]) / (2.0 * mean)).max(axis=0))
        np.testing.assert_allclose(march(scale), limited, atol=1e-5)
    march(0.5, dampin=0.0)
    assert (rfac == 0.0).all()


def test_extrapolate():
    rng = np.random.default_rng(2)
    now, last = random_state(rng, 50), random_state(rng, 50)
    for lag in (0.0, 1.0):
        resid, rprev = now.copy(order="F"), last.copy(order="F")
        ember.fortran.us_extrapolate(resid, rprev, lag)
        np.testing.assert_allclose(resid, now + lag * (now - last), atol=1e-6)
        np.testing.assert_array_equal(rprev, now)


def test_smooth_resid_matches_reference(noisy):
    march, ref = noisy
    start, i_other = march.graph
    work, y = np.zeros_like(march.resid), np.zeros_like(march.resid)
    x = random_state(np.random.default_rng(8), ref.r.size)
    ember.fortran.us_smooth_resid(x, start, i_other, 4.0, work, y)
    np.testing.assert_allclose(y, ref.smooth_resid(x.astype(float), 4.0), atol=1e-6)
    x[:5] = 1.0
    ember.fortran.us_smooth_resid(x, start, i_other, 4.0, work, y)
    np.testing.assert_allclose(y, x, atol=1e-6)


@both_cells
@pytest.mark.parametrize("shuffle", [False, True])
def test_groups(split, shuffle):
    block = make_duct((17, 9, 9), split=split)
    if shuffle:
        order = np.random.default_rng(9).permutation(block.n_node)
        place = np.argsort(order)
        nodes = block.nodes.copy()
        nodes._data[:] = block.nodes._data[order]
        faces = {k: place[block.i_face[v]] for k, v in block.patch.items()}
        bconds = block.bconds
        # Those of the hexahedra ascend, which on this mesh is not their order
        turn = slice(None) if split else [0, 1, 3, 2, 4, 5, 7, 6]
        i_cell_node = place[block.i_cell_node[:, turn]]
        block = UnstructuredBlock.from_cells(nodes, i_cell_node, faces)
        block.bconds = bconds
    groups = make_march(block, n_levels=2).groups
    start, i_member = groups.lists["start"], groups.lists["i_member"]
    n1, n = groups.level[1], groups.level[2]
    # Everything is in one group of the next level
    np.testing.assert_array_equal(np.sort(i_member[: start[n1]]), range(block.n_node))
    np.testing.assert_array_equal(np.sort(i_member[start[n1] :]), range(n1))
    group = np.repeat(np.arange(n1), np.diff(start[: n1 + 1]))
    np.testing.assert_array_equal(groups.i_group[i_member[: start[n1]]], group)
    assert 5.0 < block.n_node / n1 < 9.0
    assert 3.0 < n1 / (n - n1) < 12.0
    # Nodes of a group are joined to one another, by edges or across a cell
    reach = np.arange(block.n_node)
    for _ in range(8):
        for corner in block.i_cell_node.T:
            for other in block.i_cell_node.T:
                same = groups.i_group[corner] == groups.i_group[other]
                np.minimum.at(reach, corner[same], reach[other[same]])
    assert np.unique(reach).size == n1


def test_coarse_correction_matches_reference(noisy):
    march, ref = noisy
    conf = UnstructuredSolver(n_levels=2, fac_mgrid=0.3, lag_mgrid=0.4, cfl=2.0)
    groups = _March(march.block, conf).groups
    n1 = groups.level[1]
    member, start = groups.lists["i_member"], groups.lists["start"]
    parent2 = np.empty(n1, dtype=int)
    parent2[member[start[n1] :]] = np.repeat(
        np.arange(groups.level[2] - n1), np.diff(start[n1:])
    )
    parents = [groups.i_group, parent2[groups.i_group]]
    rng = np.random.default_rng(10)
    dt = rng.uniform(0.5, 2.0, ref.r.size).astype("f4")
    groups.update_timestep(dt)

    def total(x, parent):
        out = np.zeros((8, parent.max() + 1))
        np.add.at(out.T, parent, x.T)
        return out

    lagged, corr, sums = 0.0, 0.0, None
    x0 = random_state(rng, dt.size)
    for i_step in range(3):
        resid, x = random_state(rng, dt.size), random_state(rng, dt.size)
        got = resid.copy(order="F")
        groups.correct(got, dt, 0, first=i_step == 0)
        now = total(resid.astype(float), parents[0])
        if i_step:
            lagged = 0.4 * (change - sums) + 0.6 * lagged  # noqa: F821
            q = (now + lagged) / np.bincount(parents[0])
            # Share the sum of each group out, to sum it again over each level
            corr = 0.0
            for level, parent in enumerate(parents):
                size = np.bincount(parent)
                gain = 0.3 * 0.5**level * size ** (1.0 / 3.0)
                step = gain / np.bincount(parent, 1.0 / dt)
                corr = corr + (step * total(q[:, parents[0]], parent))[:, parent]
        sums = now
        np.testing.assert_allclose(got, resid + corr / dt, atol=2e-5)
        x_new = x.copy(order="F")
        last = x0.copy(order="F")
        groups.record_change(x_new, last, dt)
        np.testing.assert_array_equal(last, x_new)
        change = total(((x.astype(float) - x0) / 2.0 - corr) / dt, parents[0])
        np.testing.assert_allclose(groups.change, change, atol=2e-5)
        x0 = x


def test_wall_projection():
    tets = make_duct(swirl=0.4)
    tets.nodes.set_Omega(20.0)
    march = make_march(tets, noise=0.05)
    before = march.cons.copy()
    march.bconds = []
    march.apply_bconds()
    # The walls turn, those that face theta included
    wall = march.Omega * march.cons[0] * march.r
    assert wall.min() > 0.01
    V = np.stack([march.cons[1], march.cons[2], march.cons[3] / march.r - wall])
    speed = np.abs(V[0]).max()
    for label in ("j0", "j1", "k0", "k1"):
        faces = tets.patch[label]
        dA = tets.dA_nd[faces].astype(float)
        i_node, at = np.unique(tets.i_face[faces], return_inverse=True)
        norm = np.zeros((i_node.size, 3))
        for corner in at.reshape(-1, 3).T:
            np.add.at(norm, corner, dA)
        norm /= np.linalg.norm(norm, axis=1)[:, None]
        assert np.abs(np.sum(norm.T * V[:, i_node], axis=0)).max() < 1e-5 * speed
    # Nothing else is touched
    inside = np.setdiff1d(np.arange(tets.n_node), march.i_wall_node)
    np.testing.assert_array_equal(march.cons[:, inside], before[:, inside])
    np.testing.assert_array_equal(march.cons[[0, 4]], before[[0, 4]])


def test_wall_patch_with_a_corner_refused():
    tets = make_duct()
    tris = {k: tets.i_face[v] for k, v in tets.patch.items()}
    tris["wall"] = np.concatenate([tris.pop(k) for k in ("j0", "j1", "k0", "k1")])
    other = UnstructuredBlock.from_cells(tets.nodes, tets.i_cell_node, tris)
    other.bconds = tets.bconds
    with pytest.raises(ValueError, match="sharp corner"):
        make_march(other)


def test_smoother_matches_reference(noisy):
    march, ref = noisy
    rng = np.random.default_rng(3)
    cons = np.asfortranarray(rng.standard_normal((8, ref.r.size)), dtype="f4")
    want = ref.smooth(cons[:5].astype(float), 0.05, 0.03)
    march._filter(cons, 0.05, 0.03)
    np.testing.assert_allclose(cons[:5], want, atol=3e-6)

    # With the sensor above the fourth-order factor at some nodes, and at its cap
    for sf2_P, sf2_T in ((3.0, 1.0), (1.0, 3.0), (30.0, 0.0)):
        cons = np.asfortranarray(rng.standard_normal((8, ref.r.size)), dtype="f4")
        want = ref.smooth(cons[:5].astype(float), sf2_P, 0.03, sf2_T=sf2_T)
        march._filter(cons, sf2_P, 0.03, adaptive=True, sf2_T=sf2_T)
        # The sensor is of small differences, so carries round-off times its weight
        np.testing.assert_allclose(cons[:5], want, atol=3e-6 * max(sf2_P, sf2_T))
        assert (cons[5:] == 0.0).all()


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("axis", [0, 1, 2])
@both_cells
def test_smoother_matches_structured(split, axis, adaptive):
    n = 9
    block = Block((n, n, n))
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
    block.set_fluid(fluid.change_datum(1e5, 300.0).change_ref(1.2, 340.0, 287.0))
    block.set_Nb(1)
    x, r, t = np.meshgrid(*3 * [np.linspace(0.0, 0.1, n)], indexing="ij")
    block.set_x(x)
    block.set_r(1.0 + r)
    block.set_t(t)
    wave = 1.0 + 0.1 * np.sin(1.1 * np.arange(n))
    wave = np.broadcast_to(wave.reshape(np.roll([n, 1, 1], axis)), (n, n, n))
    block.set_P_T(1e5 * wave, 300.0 * wave**0.5)
    block.set_Vxrt(np.stack([100.0 * wave, 0.0 * x, 0.0 * x], axis=-1))
    tets = UnstructuredBlock.from_structured(block, split=split)
    tets.bconds["i0"], tets.bconds["i1"] = Inlet(Po=2e5, To=TO), Outlet(P=1e5)
    march = make_march(tets)
    # The march imposes its boundary conditions when it is made
    march.cons[:] = tets.nodes.conserved_nd.T
    march.update_pressure()

    before = block.conserved_nd.astype(float)
    sf4, sf2 = 0.03, 0.8 if adaptive else 0.01
    march._filter(march.state, sf2, sf4, adaptive=adaptive)
    Grid([block]).smooth(sf4, sf2, adaptive=adaptive)
    want = (block.conserved_nd - before)[..., 0]
    got = march.cons[0].reshape((n, n, n), order="F") - before[..., 0]
    got /= march.kernels.rate_smooth.reshape((n, n, n), order="F")
    assert np.abs(want).max() > 1e-4
    assert_close(got.ravel(), want.ravel(), 3e-3)


@pytest.mark.parametrize(
    "sides", [(1, 1, 1), (1, 1, 0.02), (1, 0.02, 1), (1, 0.3, 0.03)]
)
def test_smoothing_rate_is_that_of_structured(sides):
    n = 7
    x, r, t = np.meshgrid(
        *(s * np.linspace(0.0, 0.01, n) for s in sides), indexing="ij"
    )
    block = Block((n, n, n))
    block.set_x(x)
    block.set_r(5.0 + r)
    block.set_t(t / 5.0)
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72))
    block.set_Nb(1)
    block.set_P_T(np.full(x.shape, 1e5), np.full(x.shape, 300.0))
    # Slow, as the rate is of the areas alone
    block.set_Vxrt(np.stack([0.0 * x + 1.0, 0.0 * x, 0.0 * x], axis=-1))
    dt = []
    for split in (True, False):
        tets = UnstructuredBlock.from_structured(block, split=split)
        tets.bconds["i0"], tets.bconds["i1"] = Inlet(Po=1.01e5, To=300.0), Outlet(P=1e5)
        march = make_march(tets)
        march.update_timestep()
        start, i_cell = tets.i_node_cell
        dt.append(march.dt_node * np.add.reduceat(tets.vol_nd[i_cell], start[:-1]))
        if split:
            rate = march.kernels.rate_smooth
    # Inside, and on each boundary away from the others
    index = np.indices((n, n, n)).reshape(3, -1, order="F")
    clear = ((index > 1) & (index < n - 2)).sum(axis=0)
    wall = ((index == 0) | (index == n - 1)).sum(axis=0)
    check = (clear == 3) | ((clear == 2) & (wall == 1))
    np.testing.assert_allclose(rate[check], (dt[0] / dt[1])[check], rtol=0.05)


def test_smoother_damps(noisy):
    march, ref = noisy
    const = np.ones_like(march.state)
    march._filter(const, 0.05, 0.03)
    np.testing.assert_allclose(const[:5], 1.0, atol=1e-6)

    rng = np.random.default_rng(4)
    x = np.asfortranarray(rng.standard_normal(march.state.shape), dtype="f4")
    size = [np.linalg.norm(x)]
    for _ in range(50):
        march._filter(x, 0.0, 1.9 / march.lambda_sf4)
        size.append(np.linalg.norm(x))
    assert (np.diff(size) <= 1e-6 * size[0]).all()

    # The diagonal of L^T d^2 L is what the term does to a spike at a node
    diagonal = ref.d**2 * (ref.degree > 0)
    weight = (ref.d**2 / np.maximum(ref.degree, 1.0) ** 2)[ref.row]
    np.add.at(diagonal := diagonal.astype(float), ref.col, weight)
    assert (diagonal[ref.d > 0] > 0.0).all()


def test_smoothing_limit_enforced():
    tets = make_duct((9, 5, 5))
    with pytest.raises(ValueError, match="amplify"):
        make_march(tets, sf2=1.0, adaptive_smoothing=False)
    with pytest.raises(ValueError, match="amplify"):
        make_march(tets, sf4=1.2, cfl=1.0)


@both_cells
def test_threads_do_not_matter(split):
    # Enough nodes for the kernels to thread
    grid = build_duct_grid(40_000, nj=33, nk=33)
    tets = UnstructuredBlock.from_structured(grid[0], split=split)
    tets.bconds["i0"] = Inlet(Po=PO, To=TO)
    tets.bconds["i1"] = Outlet(P=0.94e5)
    pool = ember.fortran.omp_pool
    n_thread = int(pool.pool_nthreads())
    out = []
    try:
        for n in (1, 3):
            pool.pool_set_nthreads(n)
            march = make_march(tets, dampin=0.0)
            for _ in range(2):
                march.advance()
            out.append(march.cons.copy())
    finally:
        pool.pool_set_nthreads(n_thread)
    np.testing.assert_allclose(out[1], out[0], atol=1e-5)


@both_cells
def test_no_walls(split):
    tets = make_duct((9, 5, 5), split=split)
    for label in ("j0", "j1", "k0", "k1"):
        tets.bconds[label] = Outlet(P=P_OUT)
    assert not UnstructuredSolver(n_step=2).run(tets).diverged


@both_cells
def test_one_group(split):
    tets = make_duct((9, 5, 5), split=split)
    solver = UnstructuredSolver(n_step=50, n_levels=20)
    assert _March(tets, solver).groups.level[-1] < tets.n_node / 3
    assert not solver.run(tets).diverged


@pytest.mark.parametrize("n_stage, cfl", [(4, 2.5), (0, 0.4)])
@pytest.mark.parametrize("smooth", [True, False])
@both_cells
def test_uniform_flow_stays(n_stage, cfl, smooth, split):
    tets = make_duct((9, 5, 5), bump=0.0, split=split)
    before = tets.nodes.conserved_nd.copy()
    sf = {} if smooth else {"sf2": 0.0, "sf4": 0.0}
    hist = UnstructuredSolver(n_step=1000, n_stage=n_stage, cfl=cfl, **sf).run(tets)
    assert not hist.diverged
    np.testing.assert_allclose(tets.nodes.conserved_nd, before, atol=1e-4)


@both_cells
def test_no_growing_modes(split):
    # Any mode that grows takes over from noise, so the growth late on is that
    # of the least stable mode
    march = make_march(make_duct((9, 5, 5), bump=0.0, split=split))
    ref = Reference(march)
    base = march.cons.astype(float)
    rng = np.random.default_rng(5)
    cons = base * (1.0 + 1e-4 * rng.standard_normal(base.shape[1]))
    size = []
    for _ in range(500):
        cons = ref.step(cons, 1.0, 0.002, 0.008)
        size.append(np.linalg.norm(cons - base))
    growth = (size[-1] / size[299]) ** (1.0 / 200.0) - 1.0
    assert growth < 0.0


def converge(march, n_step=None):
    """March to where round-off stops it, and return the pressure over the head."""
    for _ in range(n_step or int(3500 / march.conf.cfl)):
        march.advance()
    march.check()
    assert np.abs(march.cons - march.cons0).max() < 1e-5
    head = (PO - P_OUT) / march.fluid.P_ref
    return march.P.astype(float) / head


def rms(x):
    return np.sqrt(np.mean(x**2))


def test_converged_flow_does_not_depend_on_cfl():
    P = [
        converge(make_march(make_duct(SMALL), cfl=cfl, sf2=sf * 1.0, sf4=sf * 0.005))
        for cfl, sf in ((2.5, 1.0), (1.25, 1.0), (1.25, 2.0))
    ]
    assert rms(P[1] - P[0]) < 1e-3
    # Doubling the factors, to hold sf*cfl, moves it more
    assert rms(P[2] - P[0]) > 3.0 * rms(P[1] - P[0])


class PerturbedMarch(_March):
    """A march with the time step of each node cut by a factor, and the filter there
    with it."""

    factor = np.float32(1.0)

    def update_timestep(self):
        super().update_timestep()
        self.dt_node *= self.factor
        self.groups.update_timestep(self.dt_node)

    def _filter(self, x, *args, **kwargs):
        before = x.copy()
        super()._filter(x, *args, **kwargs)
        if x is self.state:
            x[:] = before + self.factor * (x - before)


def test_converged_flow_does_not_depend_on_node_timestep():
    P = []
    for perturb in (False, True):
        march = PerturbedMarch(make_duct(SMALL), UnstructuredSolver(cfl=1.5))
        if perturb:
            rng = np.random.default_rng(6)
            march.factor = rng.uniform(0.4, 1.0, march.block.n_node).astype("f4")
        P.append(converge(march))
    assert rms(P[1] - P[0]) < 1e-3


@pytest.mark.parametrize("split, sf_resid", [(True, 0.0), (True, 4.0), (False, 4.0)])
def test_converged_flow_does_not_depend_on_multigrid(split, sf_resid):
    # With no limiter, which weighs the changes that the walls undo
    conf = {"sf_resid": sf_resid, "dampin": 0.0, "cfl": 2.0}
    P = [
        converge(make_march(make_duct(SMALL, split=split), n_levels=n, **conf))
        for n in (0, 4)
    ]
    assert rms(P[1] - P[0]) < 3e-4


@both_cells
def test_residual_smoothing_error_falls_with_refinement(split):
    # It takes the place of some of the filter, so moves the converged flow a little
    shift = []
    for shape in (SMALL, (25, 9, 9)):
        P = [
            converge(make_march(make_duct(shape, split=split), **conf), n_step)
            for n_step, conf in ((5000, {"n_levels": 0, "sf_resid": 0.0}), (1000, {}))
        ]
        shift.append(rms(P[1] - P[0]))
    assert shift[0] < 2.5e-2
    assert shift[1] < 0.4 * shift[0]


@both_cells
def test_acceleration_converges_faster(split):
    change = []
    for conf in ({"n_levels": 0, "sf_resid": 0.0}, {}):
        march = make_march(make_duct((33, 9, 9), split=split), **conf)
        for _ in range(150):
            march.advance()
        change.append(march.get_convergence().residual[4])
    assert change[1] < 0.3 * change[0]


@pytest.mark.parametrize("jitter", [0.0, 0.3])
@both_cells
def test_loss_falls_with_refinement(jitter, split):
    loss, err_mdot = [], []
    for shape in ((9, 5, 5), (17, 9, 9)):
        tets = make_duct(shape, jitter=jitter, split=split)
        hist = UnstructuredSolver(n_step=1200, sf2=0.0).run(tets)
        assert not hist.diverged
        err_mdot.append(abs(hist.err_mdot[-1]))
        nodes = tets.nodes
        rho, u = nodes.fluid.set_P_T(PO / nodes.fluid.P_ref, TO / nodes.fluid.T_ref)
        loss.append(rms(np.asarray(nodes.s_nd) - nodes.fluid.get_s(rho, u)))
    assert loss[1] < 0.5 * loss[0]
    assert err_mdot[0] < 1e-2
    assert err_mdot[1] < 0.5 * err_mdot[0] + 1e-4


def test_hexahedra_match_structured():
    grid = build_duct_grid(4000, cluster=False, nj=9, nk=9)
    hexes = UnstructuredBlock.from_structured(grid[0], split=False)
    fluid = grid[0].fluid
    inlet = grid[0].patches["inlet"]
    rho, u = fluid.set_h_s(np.mean(inlet.ho_nd), np.mean(inlet.s_nd))
    hexes.bconds["i0"] = Inlet(
        Po=float(fluid.get_P(rho, u) * fluid.P_ref),
        To=float(fluid.get_T(rho, u) * fluid.T_ref),
    )
    P_out = float(np.mean(grid[0].patches["outlet"].P))
    hexes.bconds["i1"] = Outlet(P=P_out)
    conf = {"n_step": 1500, "cfl": 2.0}
    assert not UnstructuredSolver(**conf).run(hexes).diverged
    conf |= {"n_levels": 0, "sf_resid": 0.0}
    assert not Solver(inviscid=True, **conf).run(grid).diverged
    P = np.asarray(hexes.nodes.P).reshape(grid[0].shape, order="F")
    head = np.mean(np.asarray(grid[0].Po)) - P_out
    assert rms(P - np.asarray(grid[0].P)) < 5e-3 * head


def test_run_writes_back_and_records():
    tets = make_duct((9, 5, 5))
    before = tets.nodes.conserved_nd.copy()
    solver = UnstructuredSolver(n_step=60, n_step_log=20, n_step_avg=5)
    hist = solver.run(tets)
    assert hist.residual.shape == (3, 5)
    assert hist.n_node == tets.n_node
    assert np.isfinite(hist.err_mdot).all()
    assert (hist.mdot_nd > 0.0).all()
    after = tets.nodes.conserved_nd.copy()
    assert not np.allclose(after, before)
    # The average is near the last flow but is not it
    last = make_duct((9, 5, 5))
    UnstructuredSolver(n_step=60).run(last)
    np.testing.assert_allclose(after, last.nodes.conserved_nd, atol=0.02)
    assert not np.array_equal(after, last.nodes.conserved_nd)
    assert solver.soft(10).n_step == 10

    cons = tets.nodes.conserved_nd
    cons[7, 4] = -100.0
    tets.nodes.update_cached_conserved()
    hist = solver.run(tets)
    assert hist.diverged


def test_run_validates():
    tets = make_duct((9, 5, 5))
    with pytest.raises(TypeError, match="has cells"):
        UnstructuredSolver().run(tets.boundary("i0"))
    tets.bconds["nowhere"] = Outlet(P=P_OUT)
    with pytest.raises(ValueError, match="nowhere"):
        UnstructuredSolver().run(tets)
    del tets.bconds["nowhere"], tets.bconds["i1"]
    with pytest.raises(ValueError, match="Outlet"):
        UnstructuredSolver().run(tets)
    tets.bconds["i1"] = 1e5
    with pytest.raises(TypeError, match="i1"):
        UnstructuredSolver().run(tets)
    with pytest.raises(ValueError, match="n_step_avg"):
        UnstructuredSolver(n_step=1, n_step_avg=2)


def test_cons_round_trip():
    rho, u, V = np.array([1.2]), np.array([3.0]), np.array([[0.1], [0.2], [0.3]])
    r = np.array([2.0])
    got = _rho_u(_cons(rho, u, V, r), r)
    np.testing.assert_allclose(got, (rho, u))
