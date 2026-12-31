"""Tests for the implicit solver.

Test cases:
- on a duct, the same converged flow as the explicit solver, in far fewer steps
- damping of slow swings, off by default, that leaves a settled flow as it is
- the right-hand side is the residual and the smoothing of the package's own kernels
- the same flow on any number of threads
- a real gas: the pressure derivatives of the matrix, and the explicit solver's flow
- cusps: links between the two sides that conserve, and a jump that is kept
- momentum of wall nodes through the wall: solved for if asked, and seen by no other node
- a start on half the grid, and a march that stops once the flow has settled
- a throttle that finds the exit pressure for its mass flow
- boundary conditions altered by a function as it marches
- settings, histories and restarts as the explicit solver has them
- groups of nodes for its multigrid: each node in one, and joined within it
- what it does not cover is refused, and a flow that is not valid stops it
"""

import dataclasses
from types import SimpleNamespace

import ember.fortran
import numpy as np
import pytest

import ember.average
import ember.block
import ember.fluid
import ember.grid
import ember.patch
import ember.solver
from ember import _implicit, implicit
from ember.cases import build_duct_grid
from ember.implicit import ImplicitSolver

needs_kernels = pytest.mark.skipif(
    not _implicit.available(), reason="kernels are not built for this machine"
)


def _duct(**kwargs):
    return build_duct_grid(25 * 17 * 13, nj=17, nk=13, ER=1.2, **kwargs)


def _length(ni):
    """The first `ni` stations of the duct, with walls all round if not all of them."""
    grid = _duct()
    if ni == grid[0].ni:
        return grid
    old = grid[0][:ni]
    block = ember.block.Block(shape=old.shape)
    block.set_xrt(np.stack((old.x, old.r, old.t), axis=-1))
    block.set_Nb(grid[0].Nb)
    block.set_fluid(old.fluid)
    block.set_Omega(0.0)
    block.set_rho_u(old.rho, old.u)
    for name in ("Vx", "Vr", "Vt"):
        getattr(block, f"set_{name}")(np.asarray(getattr(old, name)))
    grid = ember.grid.Grid([block])
    grid.set_L_ref(0.1)
    grid.calculate_wdist()
    return grid


def _cusped(slip=0.0):
    """The duct cut in pitch by a thin plate that ends in a cusp.

    `slip` is a jump in axial velocity across the pitch, as a fraction.
    """
    old = _duct()[0]
    ni = old.ni
    block = ember.block.Block(shape=old.shape)
    block.set_xrt(np.stack((old.x, old.r, old.t), axis=-1))
    block.set_Nb(old.Nb)
    block.set_fluid(old.fluid)
    block.set_Omega(0.0)
    block.set_rho_u(old.rho, old.u)
    ramp = np.linspace(1 + slip / 2, 1 - slip / 2, old.nk, dtype="f4")
    block.set_Vx(np.asarray(old.Vx) * ramp)
    block.set_Vr(np.asarray(old.Vr))
    block.set_Vt(np.zeros(old.shape, "f4"))

    inlet, outlet = ember.patch.InletPatch(i=0), ember.patch.OutletPatch(i=-1)
    block.patches["inlet"], block.patches["outlet"] = inlet, outlet
    inlet.set_Po_To(float(old.Po[0].mean()), float(old.To[0].mean()))
    inlet.set_Alpha(0.0)
    inlet.set_Beta(0.0)
    outlet.set_P(float(old.P[-1].mean()))
    lims = [(0, 8), (ni - 9, -1)]
    for k in (0, -1):
        for lim in lims:
            block.patches.append(ember.patch.PeriodicPatch(k=k, i=lim))
        block.patches.append(ember.patch.CuspPatch(k=k, i=(12, ni - 9)))
    grid = ember.grid.Grid([block])
    grid.set_L_ref(0.1)
    grid.calculate_wdist()
    return grid


def _real_gas_duct():
    """The duct full of a dense gas, whose gamma - 1 is not dP/du over density."""
    from conftest import VanDerWaals, fit_real_fluid

    model = VanDerWaals()
    fluid = fit_real_fluid(model, (20.0, 120.0), (3.0e5, 5.0e5))
    Po, To = 1.0e6, 300.0
    fluid = fluid.change_datum(Po, To)
    rho_o, u_o = (float(v) for v in fluid.set_P_T(Po, To))
    fluid = fluid.change_ref(rho_o, 40.0, model.Rgas)
    old = _duct()[0]
    block = ember.block.Block(shape=old.shape)
    block.set_xrt(np.stack((old.x, old.r, old.t), axis=-1))
    block.set_Nb(old.Nb)
    block.set_fluid(fluid)
    block.set_Omega(0.0)
    V = 40.0
    block.set_h_s(u_o + Po / rho_o - 0.5 * V**2, 0.0)
    block.set_Vx(V)
    block.set_Vr(0.0)
    block.set_Vt(0.0)
    inlet, outlet = ember.patch.InletPatch(i=0), ember.patch.OutletPatch(i=-1)
    block.patches["inlet"], block.patches["outlet"] = inlet, outlet
    inlet.set_Po_To(Po, To)
    inlet.set_Alpha(0.0)
    inlet.set_Beta(0.0)
    outlet.set_P(float(block.P.mean()))
    grid = ember.grid.Grid([block])
    grid.set_L_ref(0.1)
    grid.calculate_wdist()
    return grid


def _flow(grid):
    return np.array(grid[0].conserved_nd)


def _off(one, two):
    """Largest difference of each variable, over the largest of momentum or itself."""
    scale = np.abs(two).max(axis=(0, 1, 2))
    scale[1:4] = scale[1:4].max()
    return np.abs(one - two).max(axis=(0, 1, 2)) / scale


@needs_kernels
def test_the_flow_is_that_of_the_explicit_solver():
    explicit, implicit = _duct(), _duct()
    ember.solver.Solver(n_step=3000, n_step_log=3000).run(explicit)
    history = ImplicitSolver(n_step=120).run(implicit)
    assert not history.diverged
    assert abs(history.err_mdot[-1]) < 1e-3
    mdot = [
        float(ember.grid.Grid.get_convergence(g).mdot[0]) for g in (explicit, implicit)
    ]
    assert mdot[1] == pytest.approx(mdot[0], rel=5e-3)
    rms = np.sqrt(((explicit[0].Vx - implicit[0].Vx) ** 2).mean())
    assert rms < 0.02 * float(explicit[0].Vx.mean())


@needs_kernels
def test_the_flow_of_a_real_gas_is_that_of_the_explicit_solver():
    explicit, implicit = _real_gas_duct(), _real_gas_duct()
    ember.solver.Solver(n_step=500, n_step_log=500).run(explicit)
    history = ImplicitSolver(n_step=150).run(implicit)
    assert not history.diverged
    assert abs(history.err_mdot[-1]) < 1e-3
    mdot = [float(g.get_convergence().mdot[0]) for g in (explicit, implicit)]
    assert mdot[1] == pytest.approx(mdot[0], rel=5e-3)
    rms = np.sqrt(((explicit[0].Vx - implicit[0].Vx) ** 2).mean())
    assert rms < 0.02 * float(explicit[0].Vx.mean())


@needs_kernels
@pytest.mark.parametrize("build", [_duct, _real_gas_duct])
def test_the_pressure_derivatives_are_those_of_the_gas(build):
    """Against differences of the pressure, at states that differ from node to node."""
    grid = build()
    block = grid[0]
    fluid = block.fluid
    rng = np.random.default_rng(0)
    block.set_rho_u(
        np.asarray(block.rho) * rng.uniform(0.9, 1.1, block.shape),
        np.asarray(block.u) + 0.1 * block.a**2 * rng.uniform(-1, 1, block.shape),
    )
    for name in ("Vx", "Vr", "Vt"):
        getattr(block, f"set_{name}")(block.a * rng.uniform(0.1, 0.5, block.shape))
    grid.update_cached_conserved()
    equations = _implicit.Equations(grid, inviscid=True, sf4=0.005, sf2=1.0, dampin=0)
    equations.update_matrix(1000.0)
    state = equations.state.reshape(11, -1)[:, : block.size].astype("f8")
    Vx, Vr, W, dP_drhoe, dP_drho = state[[0, 1, 2, 6, 10]]
    r = np.asarray(block.r_nd).ravel(order="F").astype("f8")

    def pressure(cons):
        rho, rhoVx, rhoVr, rhorVt, rhoe = cons
        kinetic = 0.5 * (rhoVx**2 + rhoVr**2 + (rhorVt / r) ** 2) / rho**2
        return np.asarray(fluid.get_P(rho, rhoe / rho - kinetic), dtype="f8")

    cons = np.asarray(block.conserved_nd).reshape(-1, 5, order="F").T.astype("f8")
    ours = (dP_drho, -dP_drhoe * Vx, -dP_drhoe * Vr, -dP_drhoe * W, dP_drhoe)
    for i, derivative in enumerate(ours):
        change = np.zeros((5, 1))
        change[i] = 1e-3 * np.abs(cons[i]).max()
        differences = pressure(cons + change) - pressure(cons - change)
        differences /= 2 * change[i]
        scale = np.abs(differences).max()
        np.testing.assert_allclose(derivative, differences, atol=2e-3 * scale)


@needs_kernels
def test_the_change_per_step_falls_away():
    """The march settles, so what it settles on solves the equations."""
    change = []
    for n_step in (40, 200):
        flows = []
        for more in (0, 1):
            grid = _duct()
            ImplicitSolver(n_step=n_step + more).run(grid)
            flows.append(_flow(grid))
        change.append(_off(*flows).max())
    assert change[1] < 0.1 * change[0]
    assert change[1] < 3e-4


@needs_kernels
def test_damping_alters_a_march_but_not_a_settled_flow():
    """Not that two marches end the same, as a damped one drifts there slowly."""
    conf = ImplicitSolver(n_step=60, n_levels=0, tol_settle=0.0)
    assert conf.gain_filt == 0
    damped = dataclasses.replace(conf, gain_filt=0.0125)
    grids = _duct(), _duct()
    for grid, each in zip(grids, (conf, damped)):
        assert not each.run(grid).diverged
    assert _off(*map(_flow, grids)).max() > 1e-4

    settled = grids[0]
    dataclasses.replace(conf, n_step=400).restart().run(settled)
    before = _flow(settled)
    dataclasses.replace(damped, n_step=100).restart().run(settled)
    assert _off(_flow(settled), before).max() < 1e-3


@needs_kernels
def test_no_neighbour_is_read_from_outside_the_arrays():
    """Those a node does not have have no weight, but not a number is one at any.

    A chunk at the start of the first block reads places before it.
    """
    eq = implicit._March(_duct(), ImplicitSolver(n_step=1)).equations
    chunks = eq.chunks[: eq.n_reg]
    n_index = 2 + sum(chunks[k] for k in ("la", "lb", "ua", "ub"))
    lists = zip(chunks["pl"], chunks["off"], n_index)
    places = np.concatenate([pl + eq.off[at : at + n] for pl, at, n in lists])
    first = places.min()
    assert first < 0, "nothing is tested"
    for array in (eq.state, eq.x):
        owner = array.base  # As bytes
        start = _implicit._address(array) - _implicit._address(owner)
        assert start >= -4 * first
        assert np.isfinite(owner[start + 4 * first : start].view("f4")).all()
        end = start + array.nbytes
        last = places.max() + 8 - eq.n_stride
        assert owner.size - end >= 4 * last


@needs_kernels
@pytest.mark.parametrize("ni", [5, 7, 8, 9, 10, 12, 25])  # Rows go by eights
def test_the_right_hand_side_is_the_residual_and_the_smoothing(ni):
    grid, conf = _length(ni), ImplicitSolver(n_step=1, sf4=0.01, sf2=1.0)
    march = implicit._March(grid, conf)
    march.update_bconds(0)
    march.update_residual(0, True)
    eq, block = march.equations, grid[0]
    got = eq.b.reshape(5, -1)[:, eq.lane].T.reshape(*block.shape, 5, order="F")
    weight = eq.weight[eq.lane].reshape(block.shape, order="F")

    want = np.zeros((*block.shape, 5))
    for i in (slice(None, -1), slice(1, None)):
        for j in (slice(None, -1), slice(1, None)):
            for k in (slice(None, -1), slice(1, None)):
                want[i, j, k] += block.residual_nd
    before = _flow(grid).astype("f8")
    grid.smooth(0.01, 1.0, adaptive=True)
    want += weight[..., None] * (_flow(grid) - before)
    scale = np.abs(want).max(axis=(0, 1, 2))
    # The change of the flow is a small difference of large numbers here
    assert (np.abs(got - want).max(axis=(0, 1, 2)) < 2e-2 * scale).all()


@needs_kernels
@pytest.mark.parametrize("ni", [5, 9, 25])
def test_the_time_step_of_a_node_is_the_least_round_it(ni):
    grid = _length(ni)
    march = implicit._March(grid, ImplicitSolver(n_step=1))
    march.update_bconds(0)
    march.update_residual(0, True)
    eq, block = march.equations, grid[0]
    dt = np.pad(block.dt_vol_nd, 1, constant_values=np.inf)
    corners = [dt[i:, j:, k:] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    ni, nj, nk = block.shape
    least = np.min([c[:ni, :nj, :nk] for c in corners], axis=0).ravel(order="F")
    want = np.full(eq.n, np.inf)
    np.minimum.at(want, eq.ids, least)  # Over all places of a node on a join
    got = eq.dt[eq.lane] * eq.n_cell_round
    np.testing.assert_allclose(got, want, rtol=1e-6)


@needs_kernels
@pytest.mark.parametrize("n_step_both", [0, 50])
@pytest.mark.parametrize("build", [_duct, _cusped])
def test_threads_do_not_change_the_flow(build, n_step_both):
    pool = ember.fortran.omp_pool
    before = int(pool.pool_nthreads())
    flows = []
    try:
        for n in (1, 3):
            pool.pool_set_nthreads(n)
            grid = build()
            conf = ImplicitSolver(n_step=8, n_levels=0, n_step_both=n_step_both)
            conf.run(grid)
            flows.append(_flow(grid))
    finally:
        pool.pool_set_nthreads(before)
    assert _off(*flows).max() < 1e-4


def _solve(grid, sweep, before=0.0):
    """The change by one cycle from the first residual; `before` is in its place."""
    march = implicit._March(grid, ImplicitSolver(n_step=1))
    march.update_bconds(0)
    march.update_residual(0, True)
    march.equations.update_matrix(10.0)
    march.equations.x[:] = before
    march.equations.solve(sweep)
    return np.array(march.equations.b).reshape(5, -1)


@needs_kernels
@pytest.mark.parametrize("build", [_duct, _cusped])
def test_a_sweep_one_way_is_near_the_whole_cycle(build):
    """At a low CFL number, as all solve the same equations."""
    both = _solve(build(), "both")
    size = np.linalg.norm(both, axis=1)
    for sweep in ("forward", "backward"):
        off = np.linalg.norm(_solve(build(), sweep) - both, axis=1)
        assert (0 < off).any()
        assert off.max() < 0.3 * size.max()


@needs_kernels
@pytest.mark.parametrize("sweep", ["both", "forward", "backward"])
def test_no_solve_depends_on_the_change_before(sweep):
    flows = [_solve(_cusped(), sweep, before) for before in (0.0, 1e3)]
    assert np.array_equal(*flows)


@needs_kernels
def test_sweeps_alternate_after_the_first_steps(monkeypatch):
    sweeps = []
    solve = _implicit.Equations.solve

    def spy(self, sweep="both"):
        sweeps.append(sweep)
        return solve(self, sweep)

    monkeypatch.setattr(_implicit.Equations, "solve", spy)
    conf = ImplicitSolver(n_step=6, n_levels=0, n_step_both=2)
    conf.run(_duct())
    turn = ["forward", "backward"]
    assert sweeps == ["both"] * 2 + turn * 2
    sweeps.clear()
    conf.restart().run(_duct())
    assert sweeps == turn * 3


def _through_walls(equations, rows):
    """The part through the wall of rows of the equations, at wall nodes that change."""
    wall = (equations.wall_lane >= 0) & (equations.hidden_lane == 0)
    r = equations.r_lane[wall]
    mom = np.stack((rows[1][wall], rows[2][wall], rows[3][wall] / r), axis=1)
    along = np.einsum("nij,nj->ni", equations.proj[equations.wall_lane[wall]], mom)
    return wall, mom, mom - along


@needs_kernels
@pytest.mark.parametrize("sweep", ["both", "forward", "backward"])
@pytest.mark.parametrize("build", [_duct, _cusped])
def test_the_momentum_through_walls_alters_no_other_change(build, sweep):
    """Only wall nodes get any, and it is all through the wall."""
    changes = []
    for wall_momentum in (False, True):
        grid = build()
        # Takes the flow through walls off, for both to be of the same flow
        implicit._March(grid, ImplicitSolver(n_step=1))
        conf = ImplicitSolver(n_step=1, dampin=0.0, wall_momentum=wall_momentum)
        march = implicit._March(grid, conf)
        march.update_bconds(0)
        march.update_residual(0, True)
        march.equations.update_matrix(1000.0)
        march.equations.solve(sweep)
        changes.append(np.array(march.equations.b).reshape(5, -1))
    more = changes[1] - changes[0]
    wall, mom, through = _through_walls(march.equations, more)
    assert np.abs(mom).max() > 0
    assert not more[:, ~wall].any()
    assert not more[[0, 4]].any()
    assert np.abs(mom - through).max() < 1e-4 * np.abs(mom).max()


@needs_kernels
def test_wall_nodes_meet_the_momentum_equation_through_the_wall():
    """Which is left unmet where the flow is held along walls."""
    left = []
    for wall_momentum in (False, True):
        conf = ImplicitSolver(n_step=1000, tol_settle=0.0, wall_momentum=wall_momentum)
        grid = _duct()
        assert not conf.run(grid).diverged
        march = implicit._March(grid, dataclasses.replace(conf, wall_momentum=True))
        march.update_bconds(0)
        march.update_residual(0, True)
        rows = np.array(march.equations.b).reshape(5, -1)
        left.append(np.linalg.norm(_through_walls(march.equations, rows)[2]))
    assert left[1] < 0.2 * left[0]


@needs_kernels
def test_threads_do_not_change_the_momentum_through_walls():
    pool = ember.fortran.omp_pool
    before = int(pool.pool_nthreads())
    flows = []
    try:
        for n in (1, 3):
            pool.pool_set_nthreads(n)
            grid = _cusped()
            ImplicitSolver(n_step=8, n_levels=0, wall_momentum=True).run(grid)
            flows.append(_flow(grid))
    finally:
        pool.pool_set_nthreads(before)
    assert _off(*flows).max() < 1e-4


@needs_kernels
def test_coarse_grids_and_soft_starts_hold_the_flow_along_walls(monkeypatch):
    solved = []
    run_level = ImplicitSolver._run_level

    def spy(self, *args, **kwargs):
        solved.append(self.wall_momentum)
        return run_level(self, *args, **kwargs)

    monkeypatch.setattr(ImplicitSolver, "_run_level", spy)
    assert not ImplicitSolver(n_step=5).wall_momentum
    conf = ImplicitSolver(n_step=5, wall_momentum=True)
    conf.run(_duct())
    assert solved == [False, True]
    assert conf.restart().wall_momentum
    assert not conf.soft().wall_momentum


def test_links_across_a_cusp_conserve():
    """What enters one side through the cusp's faces leaves the other."""
    grid = _cusped()
    block = grid[0]
    if not _implicit.available():
        pytest.skip("numbering the nodes needs the kernels")
    ids, *_ = _implicit.merge_nodes(grid)
    n = ids.max() + 1
    twin, area = _implicit.cusp_links(grid, ids, n)

    (i0, i1), (j0, j1) = block.i_cusp, block.j_cusp
    place = np.arange(block.size).reshape(block.shape, order="F")
    lo, hi = (ids[place[i0 - 1 : i1, j0 - 1 : j1, k]] for k in (0, -1))
    # The last station is one node, as the mesh is periodic from there on
    assert (lo[-1] == hi[-1]).all() and (lo[:-1] != hi[:-1]).all()
    assert (ids[twin[lo]] == hi).all() and (ids[twin[hi]] == lo).all()
    np.testing.assert_allclose(area[lo[:-1]], -area[hi[:-1]])
    np.testing.assert_allclose(area[lo[-1]], 0, atol=1e-7)
    assert (twin[np.setdiff1d(np.arange(n), np.r_[lo.ravel(), hi.ravel()])] == -1).all()

    # Half the faces' area away from the ends in i, that of the next cell more
    face = block.dAk_nd[:, i0 - 1 : i1 - 1, j0 - 1 : j1 - 1, 0].sum(axis=2)
    want = 0.5 * (face[:, 1:] + face[:, :-1])
    np.testing.assert_allclose(area[lo[1:-1]].sum(axis=1).T, want, rtol=1e-3, atol=1e-7)


@needs_kernels
def test_a_cusp_keeps_the_jump_across_it():
    grid = _cusped(slip=0.2)
    block = grid[0]
    history = ImplicitSolver(n_step=30, cfl=100.0).run(grid)
    assert not history.diverged
    (i0, i1), j = block.i_cusp, block.nj // 2
    Vx = np.asarray(block.Vx)
    jump = Vx[i0 : i1 - 1, j, 0] - Vx[i0 : i1 - 1, j, -1]
    assert np.abs(jump).max() > 0.01 * Vx.mean()
    # Pressure has no such jump, as the flow through the cusp is shared
    P = np.asarray(block.P)
    head = float(block.Po.mean() - P.mean())
    assert np.abs(P[i0 : i1 - 1, j, 0] - P[i0 : i1 - 1, j, -1]).max() < 0.1 * head


@needs_kernels
def test_the_history_has_a_record_a_log_step():
    history = ImplicitSolver(n_step=25, n_step_log=10).run(_duct())
    assert history.i_step.tolist() == [0, 10, 20]
    assert np.isfinite(history.residual).all()


@needs_kernels
def test_the_flow_returned_is_that_of_the_last_step():
    conf = ImplicitSolver(n_step=1, n_levels=0, tol_settle=0.0)
    flows = []
    for n_step in (4, 9):
        grid = _duct()
        implicit._apply_bcond_relaxation(grid, conf)
        march = implicit._March(grid, conf)
        for i_step in range(n_step):
            march.update_bconds(i_step)
            cfl, new_matrix = conf._get_cfl(i_step)
            march.update_residual(i_step, new_matrix)
            march.step(i_step, cfl, new_matrix)
        flows.append(_flow(grid))
    grid = _duct()
    dataclasses.replace(conf, n_step=9).run(grid)
    assert _off(*flows).max() > 1e-3
    assert _off(_flow(grid), flows[1]).max() < 1e-5
    # As are the properties that are worked out from it
    P = np.array(grid[0].P)
    grid.update_cached_conserved()
    np.testing.assert_allclose(P, grid[0].P, rtol=1e-6)


@needs_kernels
@pytest.mark.parametrize("chunk", [25, 40])
def test_a_settled_march_stops(chunk):
    conf = ImplicitSolver(n_step=2000, n_step_log=1, n_step_settle=chunk)
    history = conf.run(_duct())
    n_step = int(history.i_step[-1]) + 1
    assert 6 * chunk <= n_step < 2000 and n_step % chunk == 0
    # And not if told to go on
    conf = ImplicitSolver(n_step=n_step + 50, n_step_log=1, tol_settle=0.0)
    assert conf.run(_duct()).i_step[-1] == n_step + 49


def _chunks(settling, rises):
    """Close a chunk for each entropy rise, and give what each says."""
    out = []
    for rise in rises:
        for s in (0.9 * rise, 1.1 * rise):
            settling.add(SimpleNamespace(mdot=[1.0, 1.0], ho=[5.0, 5.0], s=_s(s)))
        out.append(settling.end_chunk())
    return out


def _s(rise):
    return np.array([7.0, 7.0 + rise])


def test_a_slope_over_four_chunks_tells_if_it_has_settled():
    """Neither a slow drift nor the turn of a swing passes, as from chunk to chunk."""
    grid = [SimpleNamespace(Omega=0.0)]

    def settles(rises, coarse=False):
        return _chunks(implicit._Settling(grid, 0.005, coarse), rises)

    assert settles([1.0] * 7) == [False] * 5 + [True] * 2
    drift = 1 + 0.002 * np.arange(12)
    assert not any(settles(drift)) and any(settles(drift, coarse=True))
    assert all(settles(1 + 0.001 * np.arange(12))[5:])
    turn = 1 - 0.001 * (np.arange(-6.0, 2.0)) ** 2
    assert not any(settles(turn)) and any(settles(turn, coarse=True))
    assert not any(settles([1.0] * 4 + [1.02] * 3))
    never = _chunks(implicit._Settling(grid, 0.0), [1.0] * 8)
    assert never == [False] * 8


def test_one_quiet_chunk_of_a_coarse_grid_is_not_settled():
    """A swing is flat where it turns, so it takes two in a row."""
    grid = [SimpleNamespace(Omega=0.0)]
    swing = [1.0, 1.1, 1.101, 1.05, 1.0, 1.001, 1.0, 1.0]
    said = _chunks(implicit._Settling(grid, 0.005, True), swing)
    assert said == [False] * 6 + [True] * 2
    never = _chunks(implicit._Settling(grid, 0.0, True), [1.0] * 5)
    assert never == [False] * 5


@needs_kernels
def test_a_first_march_starts_on_half_the_grid(monkeypatch):
    shapes = []
    run_level = ImplicitSolver._run_level

    def spy(self, grid, adjust=None, coarse=False):
        conf = (self.n_step, self.tol_settle, self.n_step_ramp, self.n_step_both)
        shapes.append((grid[0].shape, *conf))
        return run_level(self, grid, adjust, coarse)

    monkeypatch.setattr(ImplicitSolver, "_run_level", spy)
    conf = ImplicitSolver(n_step=5, tol_settle=0.01)
    ni, nj, nk = _duct()[0].shape
    # In fours, so 12 cells go to 8 and not 6
    half = tuple(4 * -(-(n - 1) // 8) + 1 for n in (ni, nj, nk))
    conf.run(_duct())
    assert shapes == [(half, 1000, 0.01, 40, 1000), ((ni, nj, nk), 5, 0.01, 0, 0)]
    shapes.clear()
    # With no test for settling it is as close as 200 steps bring it
    dataclasses.replace(conf, tol_settle=0.0).run(_duct())
    assert shapes[0] == (half, 200, 0.0, 40, 200)
    shapes.clear()
    conf.restart().run(_duct())
    assert shapes == [((ni, nj, nk), 5, 0.01, 0, 0)]


@needs_kernels
def test_boundary_conditions_can_be_altered_as_it_marches():
    """On the coarse grid too, and neither is settled until they are."""
    calls = []

    def adjust(grid):
        calls.append(grid[0].shape)
        (patch,) = grid.patches.inlet
        patch.set_Po_To(Po, 1.02 * To)
        return calls.count(grid[0].shape) > 45

    grid = _duct()
    fine = grid[0].shape
    (patch,) = grid.patches.inlet
    Po, To = float(patch.Po.mean()), float(patch.To.mean())
    ImplicitSolver(n_step=1000, tol_settle=0.5).run(grid, adjust=adjust)
    n_fine = calls.count(fine)
    n_coarse = len(calls) - n_fine
    assert calls[n_coarse:] == [fine] * n_fine
    # Settled from the first two chunks otherwise
    assert 45 < n_fine <= 45 + 5
    assert 45 < n_coarse <= 45 + 5
    To_exit = np.mean(grid[0].To[-1, 4:-4, 4:-4])
    assert To_exit == pytest.approx(1.02 * To, rel=2e-3)


class _Exit:
    """An outlet whose mass flow follows its pressure at once, along a line."""

    mdot_target = 2.0

    def __init__(self, slope):
        self.block_view = SimpleNamespace(rho=np.ones(3), V=np.full(3, 100.0))
        self.slope = slope  # Pressure over relative mass flow, of the estimate
        self.held = 0.0

    def hold_throttle(self, dP):
        self.held = dP

    def get_throttle_stats(self):
        error = -0.02 - self.held / (self.slope * 1e4)
        return {
            "mdot_target": 2.0,
            "mdot_throttle": 2.0 * (1.0 + error),
            "dP_throttle": self.held,
        }


@pytest.mark.parametrize("slope", [0.5, 1.0, 5.0])
def test_the_throttle_finds_the_pressure_of_its_target(slope):
    outlet = _Exit(slope)
    grid = SimpleNamespace(patches=SimpleNamespace(outlet=[outlet]))
    throttle = implicit._Throttle(grid, 1e-3)
    on_target = []
    for i_step in range(400):
        throttle.step(i_step)
        if (i_step + 1) % 50 == 0:
            on_target.append(throttle.on_target())
    assert on_target[0] is False and on_target[-1] is True
    assert outlet.held == pytest.approx(-0.02 * slope * 1e4, rel=0.05)


def test_no_throttle_is_always_on_target():
    grid = SimpleNamespace(patches=SimpleNamespace(outlet=[]))
    throttle = implicit._Throttle(grid, 1e-3)
    throttle.step(0)
    assert throttle.on_target()


@needs_kernels
def test_a_throttled_march_ends_on_target_from_half_the_grid(monkeypatch):
    """And the full grid begins from the pressure that the half one found."""
    grid = _duct()
    outlet = grid.patches.outlet[0]
    mdot = float(ember.average.flow_mass(outlet.block_view.squeeze()))
    outlet.set_throttle(0.97 * mdot)
    held = []
    run_level = ImplicitSolver._run_level

    def spy(self, level, adjust=None, coarse=False):
        patch = level.patches.outlet[0]
        held.append(patch.get_throttle_stats()["dP_I"])
        history = run_level(self, level, adjust, coarse)
        held.append(patch.get_throttle_stats()["dP_I"])
        return history

    monkeypatch.setattr(ImplicitSolver, "_run_level", spy)
    history = ImplicitSolver(n_step=1000).run(grid)
    assert not history.diverged and history.i_step[-1] < 900
    target, mdot, _ = np.asarray(history.throttle)[-1]
    assert mdot == pytest.approx(target, rel=2e-3)
    assert held[0] == 0.0 and held[1] != 0.0
    assert held[2] == pytest.approx(held[1], rel=1e-5)


@needs_kernels
@pytest.mark.parametrize("nk", [5, 7])
def test_a_grid_too_thin_to_halve_starts_on_a_coarser_one(monkeypatch, nk):
    """One that keeps the four cells that the smoothing takes."""
    shapes = []
    run_level = ImplicitSolver._run_level

    def spy(self, grid, adjust=None, coarse=False):
        shapes.append(grid[0].shape)
        return run_level(self, grid, adjust, coarse)

    monkeypatch.setattr(ImplicitSolver, "_run_level", spy)
    grid = build_duct_grid(25 * 17 * nk, nj=17, nk=nk, ER=1.2)
    fine = grid[0].shape
    assert not ImplicitSolver(n_step=5, tol_settle=0.0).run(grid).diverged
    assert len(shapes) == 2 and shapes[1] == fine
    assert shapes[0][2] == 5 and shapes[0][1] == 9


@needs_kernels
@pytest.mark.parametrize("var, value", [(0, np.nan), (4, -100.0)])
def test_a_flow_that_is_not_valid_stops_the_march(var, value):
    grid = _duct()
    grid[0].conserved_nd[12, 8, 6, var] = value
    history = ImplicitSolver(n_step=5).run(grid)
    assert history.diverged
    assert not (grid[0].P_nd > 0).all()


@needs_kernels
def test_the_boundary_state_is_not_worked_out_twice():
    one, two = _duct(), _duct()
    for grid, advanced in ((one, True), (two, False)):
        march = implicit._March(grid, ImplicitSolver(n_step=1))
        march.update_bconds(0)
        for patch in (*grid.patches.inlet, *grid.patches.outlet):
            patch.advance()
        grid.apply_bconds(advanced=advanced)
    assert _off(_flow(one), _flow(two)).max() < 1e-5


def test_monitors_can_leave_out_the_residual():
    grid = _duct()
    grid.update_residual(sf=0.0)
    whole, part = grid.get_convergence(), grid.get_convergence(residual=False)
    assert np.isfinite(whole.residual).all() and np.isnan(part.residual).all()
    for name in ("mdot", "ho", "s"):
        np.testing.assert_array_equal(getattr(whole, name), getattr(part, name))


@needs_kernels
@pytest.mark.parametrize("name", ["CoolingPatch", "NonMatchPatch"])
def test_patches_it_does_not_cover_are_refused(name):
    grid = _duct()
    patch = getattr(ember.patch, name)(k=0, i=(4, 8), j=(4, 8))
    grid[0].patches.append(patch)
    with pytest.raises(NotImplementedError, match=name):
        implicit._validate(grid)


@needs_kernels
def test_a_thin_block_is_refused():
    grid = ember.grid.Grid([_duct()[0][:, :, :4]])
    with pytest.raises(ValueError, match="at least 5"):
        implicit._validate(grid)


def test_without_the_kernels_a_run_says_so(monkeypatch):
    monkeypatch.setattr(_implicit, "_lib", None)
    with pytest.raises(NotImplementedError, match="not built for this machine"):
        ImplicitSolver(n_step=1).run(None)


@pytest.mark.parametrize(
    "bad",
    [
        {"n_levels": -1},
        {"tol_settle": -0.1},
        {"n_step_settle": 0},
        {"n_step_settle": 12},
        {"n_step_log": 0},
        {"n_step_visc": 0},
        {"n_step_ramp": -1},
        {"n_step_both": -1},
        {"cfl": 0.0},
        {"wall_law": "none"},
    ],
    ids=lambda bad: next(iter(bad)),
)
def test_settings_that_cannot_be_honoured_are_refused(bad):
    with pytest.raises(ValueError):
        ImplicitSolver(n_step=10, **bad)


def test_the_cfl_number_rises_and_then_holds():
    conf = ImplicitSolver(n_step=100)
    cfl = [conf._get_cfl(i)[0] for i in range(60)]
    assert cfl[0] == pytest.approx(conf.cfl_start)
    assert (np.diff(cfl[:41]) > 0).all()
    assert cfl[40:] == pytest.approx([conf.cfl] * 20)
    again = conf.restart()
    assert again._get_cfl(0) == (conf.cfl, True)
    assert (
        dataclasses.replace(again, n_step_ramp=40, n_step_both=50, n_levels=1) == conf
    )


def test_a_soft_start_is_gentler_and_as_long_as_asked():
    conf = ImplicitSolver(n_step=100, inviscid=True)
    soft = conf.soft(n_step=30)
    assert soft.n_step == 30 and soft.cfl < conf.cfl
    assert soft.tol_settle == 0 and soft.n_levels == 0
    assert soft.inviscid
    assert soft.n_step_both == 30
    assert conf.soft().n_step == conf.soft().n_step_both == 100


@pytest.mark.parametrize("shuffle", [False, True])
def test_groups_are_of_neighbours(shuffle):
    """Every node is in one group, whose nodes are joined through one another."""
    shape = (17, 9, 9)
    n = int(np.prod(shape))
    name = np.random.default_rng(9).permutation(n) if shuffle else np.arange(n)
    node = name.reshape(shape)
    pairs = [
        np.stack((np.delete(node, -1, axis), np.delete(node, 0, axis)), -1)
        for axis in range(3)
    ]
    pairs = np.concatenate([p.reshape(-1, 2) for p in pairs])
    pairs = np.concatenate((pairs, pairs[:, ::-1]))
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    start = np.append(0, np.cumsum(np.bincount(pairs[:, 0]))).astype("i4")

    group = np.empty(n, "i4")
    n_group = ember.fortran.us_group(start, pairs[:, 1].astype("i4"), group)

    np.testing.assert_array_equal(np.unique(group), np.arange(n_group))
    assert 4.0 < n / n_group < 9.0
    # Pass the least node of each group along the links inside it
    reach = np.arange(n)
    a, b = pairs[group[pairs[:, 0]] == group[pairs[:, 1]]].T
    for _ in range(n):
        before = reach.copy()
        np.minimum.at(reach, a, reach[b])
        if (reach == before).all():
            break
    assert np.unique(reach).size == n_group
