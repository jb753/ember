"""Tests for the turbulent viscosity at the nodes, and the solver's own in the cells.

Modules tested: ember.block (mu_turb, _mu_turb_cell_nd, _store_mu_turb), ember.solver,
ember.implicit

Test cases:
- Cells to nodes: uniform stays so but on viscous walls, linear comes back, and each node
  is the mean of the cells that touch it
- The cells are the mean of the nodes until the solver writes them, and again once set
- After a run of either solver all nodes are written, on any view of the block
- A run without friction leaves the nodes, and a settled one begun again stays so
"""

import numpy as np
import pytest

from ember import implicit
from ember.block import Block
from ember.cases import build_duct_grid
from ember.fluid import PerfectFluid
from ember.implicit import ImplicitSolver
from ember.patch import InletPatch, InviscidPatch, OutletPatch
from ember.solver import Solver
from ember.util import linmesh3

SHAPE = (6, 5, 7)


def make_block():
    """Walls on both sides of j and the far side of k, a slip wall on the near one."""
    block = Block(SHAPE)
    block.set_L_ref(0.1)
    block.set_xrt(linmesh3((0.0, 0.1), (0.4, 0.5), (0.0, 2 * np.pi / 30), SHAPE))
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72))
    block.set_P_T(1e5, 300.0)
    block.set_Nb(30)
    block.patches.extend([InletPatch(i=0), OutletPatch(i=-1), InviscidPatch(k=0)])
    return block


def write_cells(block, value):
    cells = block._mu_turb_cell_nd
    cells.flags.writeable = True
    cells[...] = value
    cells.flags.writeable = False
    return cells.copy()


def on_wall():
    wall = np.zeros(SHAPE, bool)
    wall[:, [0, -1], :] = wall[:, :, -1] = True
    return wall


def test_uniform_is_zero_on_viscous_walls_alone():
    block = make_block()
    write_cells(block, 3.0)
    block._store_mu_turb()
    want = np.where(on_wall(), 0.0, 3.0 * block._mu_ref)
    np.testing.assert_allclose(block.mu_turb, want, rtol=1e-6)


def test_node_is_the_mean_of_the_cells_round_it():
    block = make_block()
    cells = write_cells(block, np.random.default_rng(1).random(block.shape_cell))
    block._store_mu_turb()
    wall = on_wall()
    for at in np.ndindex(SHAPE):
        near = tuple(slice(max(n - 1, 0), n + 1) for n in at)
        want = 0.0 if wall[at] else cells[near].mean() * block._mu_ref
        np.testing.assert_allclose(block.mu_turb[at], want, rtol=1e-5)


def test_linear_comes_back():
    block = make_block()
    i, j, k = np.indices(block.shape_cell)
    cells = write_cells(block, 1.0 + i + 0.5 * j + 0.25 * k)
    block._store_mu_turb()
    inner = (slice(1, -1),) * 3
    np.testing.assert_allclose(block._mu_turb_cell_nd[inner], cells[inner], rtol=1e-6)


def test_cells_follow_the_nodes_when_set():
    """What the solver wrote is dropped for what the user then sets."""
    block = make_block()
    assert np.all(block._mu_turb_cell_nd == 0.0)
    write_cells(block, 3.0)
    assert np.all(block._mu_turb_cell_nd == 3.0)
    nodes = np.random.default_rng(1).random(SHAPE)
    block.set_mu_turb(nodes)
    want = sum(
        nodes[a : SHAPE[0] - 1 + a, b : SHAPE[1] - 1 + b, c : SHAPE[2] - 1 + c]
        for a, b, c in np.ndindex(2, 2, 2)
    )
    got = block._mu_turb_cell_nd * block._mu_ref
    np.testing.assert_allclose(got, want / 8, rtol=1e-5)
    with pytest.raises(ValueError, match="read-only"):
        block._mu_turb_cell_nd[...] = 0.0


def solvers(**kwargs):
    yield Solver(n_step=30, n_levels=0, **kwargs)
    if implicit._implicit.available():
        yield ImplicitSolver(n_step=30, n_levels=0, tol_settle=0.0, **kwargs)


def make_grid():
    return build_duct_grid(ncell=6000, nj=13, nk=13)


@pytest.mark.parametrize("solver", list(solvers()), ids=lambda s: type(s).__name__)
def test_a_run_writes_every_node(solver):
    grid = make_grid()
    for block in grid:
        block._set_data_by_keys(("mu_turb",), np.nan, store_init=False)
        block._mu_turb_cell_nd.flags.writeable = True
        block._mu_turb_cell_nd[...] = 0.0
        block._mu_turb_cell_nd.flags.writeable = False
    assert not solver.run(grid).diverged
    for block in grid:
        mu_turb = block.mu_turb
        assert np.all(np.isfinite(mu_turb)) and mu_turb.max() > block.mu.max()
        # On all the nodes of the last planes along the duct
        assert mu_turb[-1].max() > block.mu.max()
        for axis in range(3):
            flipped = block.flip(axis).mu_turb
            np.testing.assert_array_equal(flipped, np.flip(mu_turb, axis))


@pytest.mark.parametrize(
    "solver", list(solvers(inviscid=True)), ids=lambda s: type(s).__name__
)
def test_a_run_without_friction_leaves_the_nodes(solver):
    grid = make_grid()
    values = [1e-4 * (1 + np.random.default_rng(1).random(b.shape)) for b in grid]
    for block, value in zip(grid, values):
        block.set_mu_turb(value)
    solver.run(grid)
    for block, value in zip(grid, values):
        np.testing.assert_allclose(block.mu_turb, value, rtol=1e-6)


@pytest.mark.skipif(not implicit._implicit.available(), reason="not built here")
def test_a_settled_flow_stays_so_when_begun_again():
    """A restart takes smoothed values in its first step alone, so its flow stays."""
    grid = make_grid()
    solver = ImplicitSolver(n_step=1000, n_levels=0, tol_settle=1e-5)
    solver.run(grid)
    before = [b.conserved.copy() for b in grid]
    solver.restart().run(grid)
    for block, was in zip(grid, before):
        scale = np.abs(was).max(axis=(0, 1, 2))
        change = np.abs(block.conserved - was).max(axis=(0, 1, 2)) / scale
        assert np.all(change[[0, 1, 4]] < 1e-3)
