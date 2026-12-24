"""Tests for the tetrahedral solver (ember.tet_solver).

Module tested: ember.tet_solver, ember/_fortran/unstructured.f90

Each kernel is held to a plain numpy version of it here, in double precision.

Test cases:
- test_residual_matches_reference: cell residuals, and their nodal mean
- test_residual_telescopes: residuals sum to the flow through the boundary and sources
- test_uniform_flow_has_no_residual
- test_residual_converges: the nodal mean tends to the exact divergence
- test_residual_theta_invariant: turning the mesh changes nothing
- test_timestep_matches_reference: time steps and the polar source
- test_march_limits_and_lags: the update, its limiter and the scree lag
- test_wall_projection: no flow through walls or along the third at a corner
- test_wall_patch_with_a_corner_refused
- test_smoother_matches_reference: and so L^T is the adjoint of L
- test_smoother_damps: constants kept, noise never grown, every node but corners damped
- test_smoothing_limit_enforced
- test_threads_do_not_matter: kernels give the same answer on any number of threads
- test_uniform_flow_stays: over 1000 steps of either scheme
- test_no_growing_modes: noise dies away with the wall projection and grows without
- test_converged_flow_does_not_depend_on_cfl
- test_converged_flow_does_not_depend_on_cell_timestep: as it does weighted by cell
- test_loss_falls_with_refinement: on regular and irregular meshes
- test_run_writes_back_and_records: history, averaging and divergence
- test_run_validates
"""

import ember.fortran
import numpy as np
import pytest

from ember.block import Block
from ember.cases import build_duct_grid
from ember.fluid import PerfectFluid
from ember.tet_solver import Inlet, Outlet, TetSolver, _cons, _March, _rho_u
from ember.unstructured import UnstructuredBlock

PO, TO, P_OUT = 1e5, 300.0, 0.93e5
SMALL = (13, 5, 5)


def make_duct(shape=(17, 7, 7), bump=0.15, jitter=0.0, turn=0.0, swirl=0.0):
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
    tets = UnstructuredBlock.from_structured(block)
    tets.bconds["i0"] = Inlet(Po=PO, To=TO)
    tets.bconds["i1"] = Outlet(P=P_OUT)
    return tets


def make_march(tets, noise=0.0, **conf):
    march = _March(tets, TetSolver(**conf))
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
        self.vol = block.vol_nd.astype(float)
        self.i_face, self.i_cell_node = block.i_face, block.i_cell_node
        self.Omega, self.P_offset = float(march.Omega), float(march.P_offset)
        self.n_cell_of = np.bincount(self.i_cell_node.ravel()).astype(float)

        # L as a list of (row, column) pairs, from the definition
        on = np.zeros((block.n_node, len(block.patch)), dtype=bool)
        for i, faces in enumerate(block.patch.values()):
            on[self.i_face[faces].ravel(), i] = True
        self.d = np.maximum(3 - on.sum(axis=1), 0)
        ends = [[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]]
        a, b = (self.i_cell_node[:, e].ravel() for e in ends)
        pairs = np.unique(
            np.concatenate([a, b]) * block.n_node + np.concatenate([b, a])
        )
        row, col = pairs // block.n_node, pairs % block.n_node
        counts = (~on[row] | on[col]).all(axis=1) & (self.d[row] > 0)
        self.row, self.col = row[counts], col[counts]
        self.degree = np.bincount(self.row, minlength=block.n_node).astype(float)

    def P(self, cons):
        return self.fluid.get_P(*_rho_u(cons, self.r)).astype(float)

    def residual(self, cons, source, P=None):
        P = self.P(cons) if P is None else P
        rho, r = cons[0], self.r
        rVt = cons[3] / rho
        dP = P - self.P_offset

        def face(q):
            return q[self.i_face].mean(axis=1)

        dA = self.dA
        rhoV = (cons[1], cons[2], rho * (rVt / r - self.Omega * r))
        mdot = sum(face(q) * dA[:, i] for i, q in enumerate(rhoV))
        mdot[self.march.i_wall] = 0.0
        flow = np.stack(
            [
                mdot,
                face(cons[1] / rho) * mdot + face(dP) * dA[:, 0],
                face(cons[2] / rho) * mdot + face(dP) * dA[:, 1],
                face(rVt) * mdot + face(r * dP) * dA[:, 2],
                face((cons[4] + P) / rho) * mdot + self.Omega * face(r * dP) * dA[:, 2],
            ]
        )
        cells = self.block.i_face_cell
        inside = cells[:, 1] >= 0
        resid = np.zeros((5, self.vol.size))
        for m in range(5):
            np.subtract.at(resid[m], cells[:, 0], flow[m])
            np.add.at(resid[m], cells[inside, 1], flow[m, inside])
        resid[2] += source
        self.flow = flow
        return resid

    def node_mean(self, resid):
        rbar = np.zeros((5, self.r.size))
        for m in range(5):
            np.add.at(rbar[m], self.i_cell_node, resid[m][:, None])
        return rbar / self.n_cell_of

    def timestep(self, cons):
        """Time step of each cell and node, and the polar source."""
        c = cons[:, self.i_cell_node].mean(axis=2)
        r = self.r[self.i_cell_node].mean(axis=1)
        P = self.P(cons)[self.i_cell_node].mean(axis=1)
        a = self.fluid.get_a(*_rho_u(cons, self.r))[self.i_cell_node].mean(axis=1)
        V = np.stack([c[1] / c[0], c[2] / c[0], c[3] / c[0] / r - self.Omega * r], -1)
        dA = self.dA[np.abs(self.block.i_cell_face) - 1]
        lam = np.abs(np.einsum("cfx,cx->cf", dA, V))
        lam += a[:, None] * np.linalg.norm(dA, axis=2)
        dt_cell = 1.0 / lam.max(axis=1)
        dt_node = np.full(self.r.size, np.inf)
        np.minimum.at(dt_node, self.i_cell_node, dt_cell[:, None])
        Vt = c[3] / c[0] / r
        return dt_cell, dt_node, self.vol * ((P - self.P_offset) + c[0] * Vt**2) / r

    def L(self, x):
        out = np.zeros_like(x)
        np.add.at(out, self.row, x[self.col])
        return np.where(self.degree > 0, out / np.maximum(self.degree, 1.0) - x, 0.0)

    def LT(self, y):
        y = np.where(self.degree > 0, y, 0.0)
        out = np.zeros_like(y)
        np.add.at(out, self.col, (y / np.maximum(self.degree, 1.0))[self.row])
        return out - y

    def smooth(self, cons, sf2, sf4):
        out = []
        for x in cons:
            Lx = self.L(x)
            out.append(x + sf2 * self.d * Lx - sf4 / 1.5 * self.LT(self.d**2 * Lx))
        return np.array(out)

    def step(self, cons, cfl, sf2, sf4, project=True):
        """One Runge-Kutta step with no limiter."""
        march = self.march

        def apply(cons):
            if project:
                i, r = march.i_wall_node, self.r
                V = np.stack([cons[1, i], cons[2, i], cons[3, i] / r[i]])
                V = np.einsum("xyn,yn->xn", march.proj.astype(float), V)
                cons[1, i], cons[2, i], cons[3, i] = V[0], V[1], V[2] * r[i]
            for bcond in march.bconds:
                bcond.apply(cons)
            return cons

        cons0 = cons
        _, dt, source = self.timestep(cons)
        for alpha in (0.25, 1.0 / 3.0, 0.5, 1.0):
            rbar = self.node_mean(self.residual(cons, source))
            cons = cons0 + alpha * cfl * dt * rbar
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


@pytest.fixture(scope="module")
def noisy():
    """A march with every term at work, rotation included, and its reference."""
    tets = make_duct(jitter=0.3, swirl=0.4)
    tets.nodes.set_Omega(20.0)
    march = make_march(tets, noise=0.02)
    march.update_timestep()
    march.update_residual()
    return march, Reference(march)


def test_residual_matches_reference(noisy):
    march, ref = noisy
    resid = ref.residual(march.cons.astype(float), march.source.astype(float))
    assert_close(march.resid, resid, 1e-4)
    assert_close(march.rbar, ref.node_mean(resid), 1e-4)


def test_residual_telescopes(noisy):
    march, _ = noisy
    boundary = march.block.i_face_cell[:, 1] < 0
    total = -march.flow.astype(float)[:, boundary].sum(axis=1)
    total[2] += march.source.astype(float).sum()
    size = np.abs(march.resid).sum(axis=1)
    assert (np.abs(march.resid.astype(float).sum(axis=1) - total) < 1e-5 * size).all()


def test_uniform_flow_has_no_residual():
    march = make_march(make_duct(bump=0.0, jitter=0.3))
    march.update_timestep()
    march.update_residual()
    size = np.abs(march.flow).max(axis=1)
    assert (np.abs(march.resid).max(axis=1) <= 2e-6 * size.max()).all()


def test_residual_converges():
    # A smooth flow that satisfies nothing. Its mass residual per volume is
    # -div(rho V), with rho V = (sin x cos(r - 5), cos x, sin 5t)
    err = []
    for n in (2, 4):
        tets = make_duct((12 * n + 1, 4 * n + 1, 4 * n + 1), bump=0.1)
        march = make_march(tets)
        x, r, t = tets.nodes._xrt_nd.astype(float).T
        rhoV = [np.sin(x) * np.cos(r - 5.0), np.cos(x), np.sin(5.0 * t)]
        march.cons[1:4] = np.stack([rhoV[0], rhoV[1], r * rhoV[2]])
        march.update_residual()
        start, i_cell = tets.i_node_cell
        vol = np.add.reduceat(tets.vol_nd[i_cell].astype(float), start[:-1])
        got = march.rbar[0] * np.diff(start) / vol
        want = -(np.cos(x) * np.cos(r - 5.0) + np.cos(x) / r + 5 * np.cos(5 * t) / r)
        # Not where a cell has a face on a wall, which this flow goes through
        inside = np.ones(tets.n_node, dtype=bool)
        edge = tets.i_face_cell[tets.i_face_cell[:, 1] < 0, 0]
        inside[tets.i_cell_node[edge]] = False
        err.append(np.sqrt(np.mean((got - want)[inside] ** 2)))
    assert err[1] < 0.35 * err[0]


def test_residual_theta_invariant():
    resid = []
    for turn in (0.0, 0.25):
        march = make_march(make_duct(turn=turn, swirl=0.4), noise=0.02)
        march.update_timestep()
        march.update_residual()
        resid.append(march.resid.copy())
    # As closely as the turned coordinates resolve the cells
    assert_close(resid[1], resid[0], 1e-3)


def test_timestep_matches_reference(noisy):
    march, ref = noisy
    dt_cell, dt_node, source = ref.timestep(march.cons.astype(float))
    np.testing.assert_allclose(march.dt_cell, dt_cell, rtol=1e-5)
    np.testing.assert_allclose(march.dt_node, dt_node, rtol=1e-5)
    np.testing.assert_allclose(march.source, source, atol=1e-5 * np.abs(source).max())


def test_march_limits_and_lags():
    rng = np.random.default_rng(2)
    n = 50
    cons0, rbar, rprev = (
        np.asfortranarray(rng.standard_normal((5, n)), dtype="f4") for _ in range(3)
    )
    dt = rng.uniform(1.0, 2.0, n).astype("f4")
    cons, rfac = np.zeros_like(cons0), np.zeros(5, dtype="f4")

    def march(scale, lag, dampin=2.0):
        ember.fortran.tet_march(cons, cons0, rbar, rprev, dt, scale, lag, dampin, rfac)
        return cons - cons0

    # Unlimited at first, then by the mean change of the last call, which the
    # scale of that call does not matter to
    change = 0.5 * dt * rbar
    np.testing.assert_allclose(march(0.5, 0.0), change, atol=1e-5)
    for scale in (0.5, 2.0):
        change = scale * dt * rbar
        mean = np.abs(change).mean(axis=1)[:, None]
        limited = change / (1.0 + (np.abs(change) / (2.0 * mean)).max(axis=0))
        np.testing.assert_allclose(march(scale, 0.0), limited, atol=1e-5)
    rfac[:] = 0.0
    np.testing.assert_allclose(
        march(0.5, 1.0, dampin=0.0), 0.5 * dt * (2.0 * rbar - rprev), atol=1e-5
    )
    assert (rfac == 0.0).all()


def test_wall_projection():
    tets = make_duct(swirl=0.4)
    march = make_march(tets, noise=0.05)
    before = march.cons.copy()
    ember.fortran.tet_wall(march.cons, march.r, march.i_wall_node, march.proj)
    V = np.stack([march.cons[1], march.cons[2], march.cons[3] / march.r])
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
    other = UnstructuredBlock.from_tets(tets.nodes, tets.i_cell_node, tris)
    other.bconds = tets.bconds
    with pytest.raises(ValueError, match="sharp corner"):
        make_march(other)


def test_smoother_matches_reference(noisy):
    march, ref = noisy
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((2, ref.r.size))
    np.testing.assert_allclose(ref.L(x) @ y, x @ ref.LT(y), rtol=1e-12)
    cons = np.asfortranarray(rng.standard_normal((5, ref.r.size)), dtype="f4")
    want = ref.smooth(cons.astype(float), 0.05, 0.03)
    march._filter(cons, 0.05, 0.03)
    np.testing.assert_allclose(cons, want, atol=3e-6)


def test_smoother_damps(noisy):
    march, ref = noisy
    const = np.ones_like(march.cons)
    march._filter(const, 0.05, 0.03)
    np.testing.assert_allclose(const, 1.0, atol=1e-6)

    rng = np.random.default_rng(4)
    x = np.asfortranarray(rng.standard_normal(march.cons.shape), dtype="f4")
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
        make_march(tets, sf2=1.0)
    with pytest.raises(ValueError, match="amplify"):
        make_march(tets, sf4=0.2, cfl=1.0)


def test_threads_do_not_matter():
    # Enough nodes for the kernels to thread
    grid = build_duct_grid(40_000, nj=33, nk=33)
    tets = UnstructuredBlock.from_structured(grid[0])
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
    np.testing.assert_allclose(out[1], out[0], rtol=1e-6)


@pytest.mark.parametrize("n_stage, cfl", [(4, 2.5), (0, 0.4)])
@pytest.mark.parametrize("smooth", [True, False])
def test_uniform_flow_stays(n_stage, cfl, smooth):
    tets = make_duct((9, 5, 5), bump=0.0)
    before = tets.nodes.conserved_nd.copy()
    sf = {} if smooth else {"sf2": 0.0, "sf4": 0.0}
    hist = TetSolver(n_step=1000, n_stage=n_stage, cfl=cfl, **sf).run(tets)
    assert not hist.diverged
    np.testing.assert_allclose(tets.nodes.conserved_nd, before, atol=1e-4)


@pytest.mark.parametrize("project", [True, False])
def test_no_growing_modes(project):
    # Any mode that grows takes over from noise, so the growth late on is that
    # of the least stable mode
    march = make_march(make_duct((9, 5, 5), bump=0.0))
    ref = Reference(march)
    base = march.cons.astype(float)
    rng = np.random.default_rng(5)
    cons = base * (1.0 + 1e-4 * rng.standard_normal(base.shape[1]))
    size = []
    for _ in range(500):
        cons = ref.step(cons, 1.0, 0.002, 0.008, project)
        size.append(np.linalg.norm(cons - base))
    growth = (size[-1] / size[299]) ** (1.0 / 200.0) - 1.0
    if project:
        assert growth < 0.0
    else:
        assert growth > 5e-3


def converge(march):
    """March to where round-off stops it, and return the pressure over the head."""
    for _ in range(int(3500 / march.conf.cfl)):
        march.advance()
    march.check()
    assert np.abs(march.cons - march.cons0).max() < 1e-5
    head = (PO - P_OUT) / march.fluid.P_ref
    return march.P.astype(float) / head


def rms(x):
    return np.sqrt(np.mean(x**2))


def test_converged_flow_does_not_depend_on_cfl():
    P = [
        converge(make_march(make_duct(SMALL), cfl=cfl, sf2=sf * 0.002, sf4=sf * 0.008))
        for cfl, sf in ((2.5, 1.0), (1.25, 1.0), (1.25, 2.0))
    ]
    assert rms(P[1] - P[0]) < 1e-3
    # Doubling the factors, to hold sf*cfl, moves it more
    assert rms(P[2] - P[0]) > 3.0 * rms(P[1] - P[0])


class PerturbedMarch(_March):
    """A march with the time step of each cell cut by a random factor, and the
    filter at each node scaled by the change that makes to the time step there.
    With `by_cell` the residual of each cell takes its own time step, as in the
    structured scheme, rather than the least at each node."""

    factor, by_cell = 1.0, False

    def update_timestep(self):
        super().update_timestep()
        start, i_cell = self.start_cell, self.i_node_cell

        def at_nodes(dt):
            if self.by_cell:
                return np.add.reduceat(dt[i_cell], start[:-1]) / np.diff(start)
            return np.minimum.reduceat(dt[i_cell], start[:-1])

        dt = self.dt_cell * self.factor
        self.scale = at_nodes(dt) / at_nodes(self.dt_cell)
        self.weight = dt if self.by_cell else 1.0
        self.dt_node[:] = 1.0 if self.by_cell else at_nodes(dt)

    def update_residual(self):
        super().update_residual()
        if self.by_cell:
            self.resid *= self.weight
            ember.fortran.tet_node_mean(
                self.resid, self.start_cell, self.i_node_cell, self.rbar
            )

    def _filter(self, x, sf2, sf4):
        before = x.copy()
        super()._filter(x, sf2, sf4)
        if x is self.cons:
            x[:] = before + self.scale * (x - before)


def test_converged_flow_does_not_depend_on_cell_timestep():
    moved = {}
    for by_cell in (False, True):
        P = []
        for perturb in (False, True):
            march = PerturbedMarch(make_duct(SMALL), TetSolver(cfl=1.5))
            march.by_cell = by_cell
            if perturb:
                rng = np.random.default_rng(6)
                march.factor = rng.uniform(0.4, 1.0, march.block.n_cell).astype("f4")
            P.append(converge(march))
        moved[by_cell] = rms(P[1] - P[0])
    assert moved[False] < 1e-3
    assert moved[True] > 5.0 * moved[False]


@pytest.mark.parametrize("jitter", [0.0, 0.3])
def test_loss_falls_with_refinement(jitter):
    loss = []
    for shape in ((9, 5, 5), (17, 9, 9)):
        tets = make_duct(shape, jitter=jitter)
        hist = TetSolver(n_step=1200, sf2=0.0).run(tets)
        assert not hist.diverged
        assert abs(hist.err_mdot[-1]) < 5e-3
        nodes = tets.nodes
        rho, u = nodes.fluid.set_P_T(PO / nodes.fluid.P_ref, TO / nodes.fluid.T_ref)
        loss.append(rms(np.asarray(nodes.s_nd) - nodes.fluid.get_s(rho, u)))
    assert loss[1] < 0.5 * loss[0]


def test_run_writes_back_and_records():
    tets = make_duct((9, 5, 5))
    before = tets.nodes.conserved_nd.copy()
    solver = TetSolver(n_step=60, n_step_log=20, n_step_avg=5)
    hist = solver.run(tets)
    assert hist.residual.shape == (3, 5)
    assert hist.n_node == tets.n_node
    assert np.isfinite(hist.err_mdot).all()
    assert (hist.mdot_nd > 0.0).all()
    after = tets.nodes.conserved_nd.copy()
    assert not np.allclose(after, before)
    # The average is near the last flow but is not it
    last = make_duct((9, 5, 5))
    TetSolver(n_step=60).run(last)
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
        TetSolver().run(tets.boundary("i0"))
    tets.bconds["nowhere"] = Outlet(P=P_OUT)
    with pytest.raises(ValueError, match="nowhere"):
        TetSolver().run(tets)
    del tets.bconds["nowhere"], tets.bconds["i1"]
    with pytest.raises(ValueError, match="Outlet"):
        TetSolver().run(tets)
    tets.bconds["i1"] = 1e5
    with pytest.raises(TypeError, match="i1"):
        TetSolver().run(tets)
    with pytest.raises(ValueError, match="n_step_avg"):
        TetSolver(n_step=1, n_step_avg=2)


def test_cons_round_trip():
    rho, u, V = np.array([1.2]), np.array([3.0]), np.array([[0.1], [0.2], [0.3]])
    r = np.array([2.0])
    got = _rho_u(_cons(rho, u, V, r), r)
    np.testing.assert_allclose(got, (rho, u))
