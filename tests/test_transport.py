"""Tests for transport equations in the implicit solver.

Test cases:
- an exact solution of advection, diffusion and decay, to first order along either way across
- the matrix is that of an independent sum over the cells, with a cusp and joins too
- the same for a field held at a value on walls, which it has there and not on slip walls
- the same field on a block in two halves, and with the axes in another order or reversed
- the same field on any number of threads
- flow across the lines of the grid, at a long time step, without diffusion
- a uniform field stays so, and one that is carried stays in bounds
- several fields, each with terms of its own, or none
- the field of a march settles, starts on half the grid, and leaves the flow alone
- a march goes on until the mass average of its field at the exit has settled
- the turbulent viscosity of the cells is up to date as a solver marches
- values at an inlet: shapes, copies, files and other grids
- what is missing, wrong or not covered is refused
"""

import itertools
import pickle

import ember.fortran
import numpy as np
import pytest
from test_implicit import _cusped, _duct

import ember.block
import ember.fluid
import ember.grid
import ember.patch
from ember import _implicit, implicit
from ember.average import mass_average
from ember.cases import build_duct_grid
from ember.implicit import ImplicitSolver
from ember.transport import Transport

pytestmark = pytest.mark.skipif(
    not _implicit.available(), reason="kernels are not built for this machine"
)

SIDE, LENGTH, RADIUS = 1.0, 2.0, 100.0
STEADY = (20.0, 0.0, 0.0)  # Velocity


class Tracer(Transport):
    """One field, with a diffusivity and a rate of decay."""

    names = ("c",)

    def __init__(self, diffusivity=0.0, decay=0.0):
        self.mu, self.decay = diffusivity, decay

    def diffusivity(self, block):
        return {"c": self.mu}

    def source(self, block):
        c = block.cells
        sink = c.rho * self.decay
        return {"c": (-sink * c.fields["c"], sink)}


def _swirl(x, r, t):
    """A velocity that varies all ways, and turns back in places."""
    y, z = (r - RADIUS) / SIDE, t * RADIUS / SIDE
    u = 20 + 30 * np.cos(3 * y) * np.sin(4 * z + x)
    return u, 15 * np.sin(5 * x + 2 * z), 15 * np.cos(4 * x - 3 * y)


def _box(
    shape,
    velocity=lambda x, r, t: STEADY,
    axes=(0, 1, 2),
    flips=(),
    cut=None,
    patches=True,
):
    """A nearly square duct along x, whose axes come in any order, from one block or two."""
    lines = [np.linspace(0, n, m) for n, m in zip((LENGTH, SIDE, SIDE), shape)]
    Nb = round(2 * np.pi * RADIUS / SIDE)
    pitch = 2 * np.pi / Nb
    lines = [lines[0], RADIUS + lines[1], pitch * (lines[2] / SIDE - 0.5)]
    x, r, t = np.meshgrid(*lines, indexing="ij")
    arrays = [x, r, t, *np.broadcast_arrays(*velocity(x, r, t), x)[:3]]
    arrays = [np.flip(a.transpose(axes), flips) for a in arrays]
    along = axes.index(0)
    ends = [{"ijk"[along]: -e if along in flips else e - 1} for e in (1, 0)]
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=2e-5, Pr=0.72)
    parts = [slice(None)] if cut is None else [slice(cut + 1), slice(cut, None)]
    blocks = []
    for part in parts:
        some = [a[part] for a in arrays]
        block = ember.block.Block(shape=some[0].shape)
        block.set_xrt(np.stack(some[:3], -1))
        block.set_Nb(Nb)
        block.set_fluid(fluid)
        block.set_Omega(0.0)
        block.set_P_T(1e5, 300.0)
        for name, V in zip(("Vx", "Vr", "Vt"), some[3:]):
            getattr(block, f"set_{name}")(V)
        block.set_field("c", 0.0)
        blocks.append(block)
    if cut is not None:
        blocks[0].patches.append(ember.patch.PeriodicPatch(i=-1))
        blocks[1].patches.append(ember.patch.PeriodicPatch(i=0))
    if patches:
        inlet, outlet = (
            ember.patch.InletPatch(**ends[0]),
            ember.patch.OutletPatch(**ends[1]),
        )
        blocks[0].patches["inlet"] = inlet
        blocks[-1].patches["outlet"] = outlet
        inlet.set_Po_To(1.01e5, 300.0)
        inlet.set_Alpha(0.0)
        inlet.set_Beta(0.0)
        outlet.set_P(1e5)
    grid = ember.grid.Grid(blocks)
    grid.set_L_ref(SIDE)
    grid.calculate_wdist()
    return grid


def _march(grid, model):
    """A march that has the matrix of the flow as it is."""
    march = implicit._March(
        grid,
        ImplicitSolver(n_step=1, transport=model, wall_law=model.wall_law or "fit"),
    )
    grid.update_sources(False)
    grid.update_timestep(rf=1.0, add_sources=True)
    march.equations.update_timestep()
    return march


def _solve(grid, model, n_step=15):
    """Solve for the fields in the flow as it is."""
    transport = _march(grid, model).transport
    for i in range(n_step):
        transport.step(1e4, i == 0)
    return [np.array(block.fields["c"]) for block in grid]


@pytest.mark.parametrize("across", [1, 2])
def test_the_field_is_that_of_an_exact_solution(across):
    """A cosine over the duct that fades by diffusion and decay."""
    rho, U, decay = 1e5 / (287.142857 * 300), STEADY[0], 4.0
    mu = rho * U * SIDE / 20
    spread = mu * (np.pi / SIDE) ** 2 + rho * decay
    rate = (-rho * U + np.sqrt((rho * U) ** 2 + 4 * mu * spread)) / (2 * mu)
    fields = []
    for n in (9, 17, 33):
        shape = [2 * n - 1, 5, 5]
        shape[across] = n
        grid = _box(shape)
        block = grid[0]
        y = np.linspace(0, 1, n).reshape([-1 if d == across else 1 for d in range(3)])
        block.patches.inlet[0].set_field("c", np.cos(np.pi * y))
        found = _solve(grid, Tracer(mu, decay), 40)[0]
        skip = [(n - 1) // 8] * 3
        skip[3 - across] = 1
        fields.append(found[tuple(slice(None, None, k) for k in skip)])
    exact = np.cos(np.pi * y) * np.exp(-rate * np.asarray(block.x))
    # The outlet has no gradient, which reaches a little way up
    assert np.abs(found - exact)[: 3 * n // 2].max() < 0.01
    # The duct is not quite square, so the error has a part that no grid takes away
    one, two = (np.abs(b - a)[:13].max() for a, b in itertools.pairwise(fields))
    assert 1.8 < one / two < 2.5


def test_a_field_held_on_walls_is_that_of_an_exact_solution():
    """A sine from wall to wall that fades by diffusion to them, on slip walls across."""
    rho, U = 1e5 / (287.142857 * 300), STEADY[0]
    mu = rho * U * SIDE / 20
    spread = mu * (np.pi / SIDE) ** 2
    rate = (-rho * U + np.sqrt((rho * U) ** 2 + 4 * mu * spread)) / (2 * mu)
    fields = []
    for n in (9, 17, 33):
        grid = _box((2 * n - 1, 5, n))
        block = grid[0]
        block.patches.extend([ember.patch.InviscidPatch(j=j) for j in (0, -1)])
        y = np.linspace(0, 1, n)
        block.patches.inlet[0].set_field("c", 2 + np.sin(np.pi * y))
        model = Tracer(mu)
        model.at_wall = {"c": 2.0}
        found = _solve(grid, model, 40)[0]
        assert np.all(found[:, :, [0, -1]] == 2)
        skip = (n - 1) // 8
        fields.append(found[::skip, :, ::skip])
    exact = 2 + np.sin(np.pi * y) * np.exp(-rate * np.asarray(block.x))
    assert np.abs(found - exact)[: 3 * n // 2].max() < 0.01
    # As above, by the change from grid to grid
    one, two = (np.abs(b - a)[:13].max() for a, b in itertools.pairwise(fields))
    assert 1.8 < one / two < 2.5


def _rows(march):
    """Weights, diagonal and right-hand side, from a sum over the cells of each block."""
    transport, eq = march.transport, march.equations
    n = eq.n
    f = np.zeros(n)
    f[eq.ids] = transport.field[transport.to_place]
    flow, weight = (np.zeros((n, n)) for _ in "ab")
    diag, rhs = np.zeros(n), np.zeros(n)
    time = transport.rate[transport.to_place]
    rho = np.concatenate([b.rho_nd.ravel(order="F") for b in march.grid])
    np.add.at(diag, eq.ids, rho * time)
    corners = list(np.ndindex(2, 2, 2))
    for i, block in enumerate(march.grid):
        mu, S, D = transport._coefficients(block)["c"]
        vol = np.asarray(block.vol_nd, "f8")
        node = eq.ids[eq.node0[i] : eq.node0[i + 1]].reshape(block.shape, order="F")

        def at(a, z):
            return a[tuple(slice(k, n - 1 + k) for k, n in zip(z, a.shape))]

        def mean(a):
            return sum(at(np.asarray(a, "f8"), z) for z in corners) / 8

        U, r = block.conserved_nd, mean(block.r_nd)
        V = [mean(U[..., k]) for k in (1, 2, 3)]
        V[2] = V[2] / r - float(block.Omega_nd) * r * mean(U[..., 0])
        V = np.stack(V)
        area = []
        for d, dA in enumerate((block.dAi_nd, block.dAj_nd, block.dAk_nd)):
            dA = np.asarray(dA, "f8")
            low, high = (np.delete(dA, k, axis=d + 1) for k in (-1, 0))
            area.append(low + high)
        sink = vol * D
        source = vol * (S + D * mean(f[node]))
        for z in corners:
            one = at(node, z)
            np.add.at(diag, one, sink)
            np.add.at(rhs, one, source - sink * f[one])
            for d, a in enumerate(area):  # To the next along each axis
                y = [1 - k if e == d else k for e, k in enumerate(z)]
                two = at(node, y)
                np.add.at(flow, (one, two), 0.5 * (z[d] - y[d]) * (a * V).sum(0))
                np.add.at(weight, (one, two), mu * (a**2).sum(0) / (2 * vol))
    lane = transport.cusp_lane
    one = eq.sn[8 * eq.n_reg + lane]
    place = np.full(transport.n_place, -1)
    place[transport.to_place] = eq.ids
    np.add.at(flow, (one, place[transport.cusp_place[lane]]), transport.cusp_mass[lane])
    np.fill_diagonal(flow, 0)
    weight += np.abs(flow) + flow
    return weight, diag + weight.sum(1), rhs + weight @ f - weight.sum(1) * f, flow


@pytest.mark.parametrize("build", [_duct, _cusped, "periodic"])
def test_the_matrix_is_that_of_a_sum_over_cells(build):
    if build == "periodic":
        grid = build_duct_grid(25 * 17 * 13, nj=17, nk=13, periodic_k="full")
    else:
        grid = build()
    block = grid[0]
    rng = np.random.default_rng(0)
    for name in ("Vr", "Vt"):
        getattr(block, f"set_{name}")(10 * rng.normal(size=block.shape))
    block.set_field("c", rng.random(block.shape))
    block.patches.inlet[0].set_field("c", 1.0)
    march = _march(grid, Tracer(1e-3, 20.0))
    transport, eq = march.transport, march.equations
    coefs = [transport._coefficients(block)]
    transport._read("c")
    transport.rate[transport.to_place] = 1 / (1e3 * eq.dt[transport.lane])
    transport.rate[transport.to_place] /= transport.many
    transport._assemble("c", coefs, True)
    _, diag, rhs, flow = _rows(march)

    # What leaves a node by a link enters the other
    assert np.allclose(flow, -flow.T, atol=1e-6 * np.abs(flow).max())
    assert (transport.cusp_lane.size > 0) == (build is _cusped)
    here = transport.to_place
    assert np.allclose(transport.diag[here], diag[eq.ids], rtol=1e-5)
    assert np.allclose(transport.rhs[here], rhs[eq.ids], atol=1e-5 * np.abs(rhs).max())


def _profile(shape):
    """A field that varies both ways over an inlet."""
    y, z = (np.linspace(0, 1, n) for n in shape[1:])
    return (np.cos(7 * y)[:, None] * np.sin(5 * z + 1))[None]


@pytest.mark.parametrize("at_wall", [{}, {"c": 0.5}])
def test_a_block_in_two_has_the_same_field(at_wall):
    shape, model = (25, 13, 11), Tracer(0.1, 3.0)
    model.at_wall = at_wall
    whole, halves = _box(shape, _swirl), _box(shape, _swirl, cut=9)
    for grid in (whole, halves):
        grid[0].patches.inlet[0].set_field("c", _profile(shape))
    one = _solve(whole, model, 40)[0]
    two = _solve(halves, model, 40)
    assert np.ptp(one) > 0.5
    assert np.array_equal(two[0][-1], two[1][0])
    assert np.abs(np.concatenate((two[0], two[1][1:])) - one).max() < 1e-5


@pytest.mark.parametrize(
    "axes, flips",
    [((1, 2, 0), ()), ((2, 0, 1), ()), ((0, 1, 2), (0, 2)), ((2, 0, 1), (0, 1))],
)
def test_no_direction_of_the_grid_is_special(axes, flips):
    """In the field, or in the steps that it takes to find."""

    class Drawn(Transport):
        names = ("c",)

        def diffusivity(self, block):
            return {"c": 0.1}

        def source(self, block):
            c = block.cells
            sink = 30 * c.rho
            return {"c": (sink * (c.fields["goal"] - c.fields["c"]), sink)}

    shape = (25, 13, 11)
    fields = []
    for turn in (((0, 1, 2), ()), (axes, flips)):
        grid = _box(shape, _swirl, *turn, patches=False)
        block = grid[0]
        y = (np.asarray(block.r) - RADIUS) / SIDE
        z = np.asarray(block.t) * RADIUS / SIDE
        goal = np.cos(3 * np.asarray(block.x) + 2 * y) * np.sin(5 * z + y)
        block.set_field("goal", goal)
        transport = _march(grid, Drawn()).transport
        steps = []
        for i in range(40):
            transport.step(1e4, i == 0)
            c = np.flip(np.array(block.fields["c"]), turn[1])
            steps.append(c.transpose(np.argsort(turn[0])))
        fields.append(steps)
    one, two = fields
    assert np.ptp(one[-1]) > 0.5
    assert np.abs(one[-1] - two[-1]).max() < 1e-5
    for steps in fields:
        assert np.abs(steps[9] - steps[-1]).max() < 1e-3


@pytest.mark.parametrize("velocity", [(20, 0, 10), (20, 0, 20), (20, 20, 20), _swirl])
def test_flow_across_the_grid_does_not_grow(velocity):
    """Of a matrix that has other links than the balance, it does."""
    steady = not callable(velocity)
    shape = (33, 17, 33)
    grid = _box(shape, (lambda x, r, t: velocity) if steady else velocity)
    block = grid[0]
    edge = np.linspace(0, 1, shape[2]) > 0.25
    block.patches.inlet[0].set_field("c", np.broadcast_to(edge, (1, *shape[1:])) * 1.0)
    transport = _march(grid, Tracer()).transport
    for i in range(60):
        before = np.array(block.fields["c"])
        transport.step(1e4, i == 0)
    c = np.array(block.fields["c"])
    assert -1e-4 < c.min() and c.max() < 1 + 1e-4
    if steady:
        assert np.abs(c - before).max() < 1e-5


def test_threads_do_not_change_the_field():
    pool = ember.fortran.omp_pool
    before = int(pool.pool_nthreads())
    fields = []
    try:
        for n in (1, 3):
            pool.pool_set_nthreads(n)
            grid = _cusped()
            grid[0].set_field("c", 0.0)
            grid[0].patches.inlet[0].set_field("c", 1.0)
            fields.append(_solve(grid, Tracer(1e-3, 5.0), 4)[0])
    finally:
        pool.pool_set_nthreads(before)
    assert np.array_equal(*fields)


@pytest.mark.parametrize("build", [_duct, _cusped])
def test_a_uniform_field_stays_so(build):
    grid = build()
    grid[0].set_field("c", 0.3)
    grid[0].patches.inlet[0].set_field("c", 0.3)
    ImplicitSolver(n_step=20, n_levels=0, transport=Tracer(1e-4)).run(grid)
    assert np.ptp(grid[0].fields["c"]) < 1e-6


def _step_profile(block):
    """One half of the inlet at one, and the other at zero."""
    return np.arange(block.nj) >= block.nj // 2


def test_a_march_keeps_its_field_in_bounds(monkeypatch):
    """From a start on half the grid, which the field takes part in."""
    shapes = []
    step = _implicit.TransportEquations.step

    def spy(self, *args):
        shapes.append(self.blocks[0].shape)
        step(self, *args)

    monkeypatch.setattr(_implicit.TransportEquations, "step", spy)
    grid, alone = _duct(), _duct()
    block = grid[0]
    for name in ("c", "other"):
        block.set_field(name, np.random.default_rng(0).random(block.shape))
    other = np.array(block.fields["other"])
    block.patches.inlet[0].set_field("c", _step_profile(block))
    solver = ImplicitSolver(n_step=2000, transport=Tracer(1e-4))
    history = solver.run(grid)
    plain = ImplicitSolver(n_step=2000).run(alone)
    assert not history.diverged
    c = np.array(block.fields["c"])
    assert -1e-5 < c.min() < 0.01 and 0.99 < c.max() < 1 + 1e-5
    assert shapes[0] == (13, 9, 9) and shapes[-1] == block.shape
    assert np.array_equal(block.fields["other"], other)

    # More steps make little difference
    solver.restart().run(grid)
    assert np.abs(block.fields["c"] - c).max() < 0.02

    # As long a march of the flow alone gives the same flow
    assert history.i_step[-1] >= plain.i_step[-1]
    runs = []
    for model in (None, Tracer(1e-4)):
        grid = _duct()
        grid[0].set_field("c", 0.0)
        grid[0].patches.inlet[0].set_field("c", 1.0)
        ImplicitSolver(n_step=30, n_levels=0, transport=model).run(grid)
        runs.append(np.array(grid[0].conserved_nd))
    assert np.array_equal(*runs)


def test_a_march_waits_for_its_field_at_the_exit():
    """A slow sink in a flow that has settled, where only the field has any way to go."""
    grid = _duct()
    ImplicitSolver(n_step=2000).run(grid)
    grid[0].set_field("c", 0.0)
    grid[0].patches.inlet[0].set_field("c", 1.0)
    runs = []
    for transport in (None, Tracer(1e-4)):
        conf = ImplicitSolver(n_step=2000, cfl=3.0, transport=transport).restart()
        runs.append(conf.run(grid).i_step[-1])
    assert runs[0] < runs[1] < 1900
    block = grid[0].patches.outlet[0].block_view.squeeze()
    mean = mass_average(block.fields["c"], block)
    found, size = implicit._at_exit(grid, ("c",))
    assert np.allclose([found[0], size[0]], mean, rtol=0.02) and mean > 0.97


def test_a_field_of_zeros_settles():
    grid = _duct()
    grid[0].set_field("c", 0.0)
    grid[0].patches.inlet[0].set_field("c", 0.0)
    history = ImplicitSolver(n_step=2000, transport=Tracer(1e-4)).run(grid)
    assert history.i_step[-1] < 1900
    assert not np.any(grid[0].fields["c"])


def test_each_field_has_terms_of_its_own():
    class Two(Transport):
        names = ("fades", "stays")

        def source(self, block):
            sink = 50 * block.cells.rho
            return {"fades": (-sink * block.cells.fields["fades"], sink)}

    def solve(model):
        grid = _box((17, 7, 7))
        for name in Two.names:
            grid[0].set_field(name, 0.0)
            grid[0].patches.inlet[0].set_field(name, 1.0)
        transport = _march(grid, model).transport
        for i in range(10):
            transport.step(1e4, i == 0)
        return {k: np.array(v) for k, v in grid[0].fields.items()}

    both = solve(Two())
    assert np.allclose(both["stays"], 1, atol=1e-5)
    one = Two()
    one.names = ("fades",)
    one = solve(one)
    assert np.array_equal(one["fades"], both["fades"])
    assert one["fades"].min() < 0.1
    assert not one["stays"].any()  # It was not asked for


def test_the_eddy_viscosity_of_the_cells_is_up_to_date_in_a_march():
    seen = []

    class Look(Tracer):
        def diffusivity(self, block):
            nd = np.array(block._mu_turb_cell_nd)
            seen.append((np.array(block.cells.mu_turb), nd * block._mu_ref))
            return {"c": block.cells.mu_turb}

    grid = _duct()
    grid[0].set_field("c", 0.0)
    grid[0].patches.inlet[0].set_field("c", 1.0)
    ImplicitSolver(n_step=8, n_levels=0, transport=Look()).run(grid)
    for given, kept in seen:
        assert np.allclose(given, kept, rtol=1e-6)
    assert not np.allclose(seen[0][0], seen[-1][0], rtol=1e-3)


def test_an_inlet_takes_a_number_a_profile_or_a_face():
    block = _duct()[0]
    inlet = block.patches.inlet[0]
    shape = inlet.shape
    assert dict(inlet.fields) == {}
    span = np.linspace(0, 1, block.nj)
    face = np.random.default_rng(0).random(shape)
    for value, whole in ((2.0, 2.0), (span, span[:, None]), (face, face)):
        inlet.set_field("c", value)
        assert inlet.fields["c"].shape == shape
        assert np.allclose(inlet.fields["c"], whole)
    with pytest.raises(TypeError):
        inlet.fields["c"] = 1.0
    with pytest.raises(ValueError, match="does not fit"):
        inlet.set_field("c", np.ones(4))
    with pytest.raises(ValueError, match="finite"):
        inlet.set_field("c", np.nan)
    with pytest.raises(TypeError, match="string"):
        inlet.set_field(3, 1.0)


def test_the_values_of_an_inlet_go_with_it():
    grid = _duct()
    block = grid[0]
    y, z = np.linspace(0, 1, block.nj), np.linspace(0, 1, block.nk)
    inlet = block.patches.inlet[0]
    inlet.set_field("c", y[:, None] + 2 * z)
    inlet.set_field("one", 1.0)
    copy, loaded = block.copy(), pickle.loads(pickle.dumps(block))
    inlet.set_field("c", 0.0)
    for other in (copy, loaded):
        fields = other.patches.inlet[0].fields
        assert np.allclose(fields["c"], y[:, None] + 2 * z)
        assert np.all(fields["one"] == 1)

    fine = ember.grid.Grid([copy]).resample(2.0)[0].patches.inlet[0]
    c = fine.fields["c"]
    assert c.shape == fine.shape and fine.shape[1] > block.nj
    expect = fine.spf[:, None] + 2 * np.linspace(0, 1, fine.shape[2])
    # The stations of the old grid are not even, and its span is by distance
    assert np.abs(c[0, [0, -1]] - expect[[0, -1]]).max() < 1e-6
    assert np.all(np.diff(c[0], axis=0) > 0) and np.all(np.diff(c[0], axis=1) > 0)


def _ready(**fields):
    grid = _duct()
    for name, value in (fields or {"c": 0.0}).items():
        grid[0].set_field(name, value)
        grid[0].patches.inlet[0].set_field(name, 1.0)
    return grid


def test_fields_that_are_not_set_are_refused():
    grid = _duct()
    solver = ImplicitSolver(n_step=1, transport=Tracer())
    with pytest.raises(ValueError, match="Block 0 has no field 'c'"):
        solver.run(grid)
    grid[0].set_field("c", 0.0)
    with pytest.raises(ValueError, match="no value for the field 'c'"):
        solver.run(grid)


def test_a_mixing_plane_is_refused():
    grid = _ready()
    grid[0].patches.append(ember.patch.MixingPatch(i=-1))
    with pytest.raises(NotImplementedError, match="mixing"):
        implicit._validate_transport(grid, Tracer())


@pytest.mark.parametrize(
    "terms, match",
    [
        ({"diffusivity": 1.0}, "a dict by name"),
        ({"diffusivity": {"d": 1.0}}, "a dict by name"),
        ({"diffusivity": {"c": -1.0}}, "not below zero"),
        ({"diffusivity": {"c": np.nan}}, "finite"),
        ({"diffusivity": {"c": np.ones(3)}}, "has shape"),
        ({"source": {"c": (np.inf, 0.0)}}, "finite"),
        ({"source": {"c": (0.0, -1.0)}}, "not below zero"),
    ],
)
def test_terms_that_make_no_sense_are_refused(terms, match):
    model = Transport()
    model.names = ("c",)
    for name, value in terms.items():
        setattr(model, name, lambda block, value=value: value)
    with pytest.raises(ValueError, match=match):
        ImplicitSolver(n_step=1, n_levels=0, transport=model).run(_ready())


def test_a_model_is_checked():
    with pytest.raises(TypeError, match="instance of Transport"):
        ImplicitSolver(n_step=1, transport=Tracer)
    model = Tracer()
    model.names = "c"
    with pytest.raises(TypeError, match="tuple"):
        ImplicitSolver(n_step=1, transport=model).run(_ready())


def test_a_wall_value_of_no_field_is_refused():
    model = Tracer()
    model.at_wall = {"d": 0.0}
    with pytest.raises(ValueError, match="at_wall"):
        ImplicitSolver(n_step=1, n_levels=0, transport=model).run(_ready())


def test_a_field_that_is_not_finite_stops_the_march(monkeypatch):
    def fail(self, name, coefs, *args):
        assemble(self, name, coefs, *args)
        self.rhs[:] = np.nan

    assemble = _implicit.TransportEquations._assemble
    monkeypatch.setattr(_implicit.TransportEquations, "_assemble", fail)
    history = ImplicitSolver(n_step=5, n_levels=0, transport=Tracer()).run(_ready())
    assert history.diverged
