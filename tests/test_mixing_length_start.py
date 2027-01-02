"""Tests for the start of a turbulence model from a coarse march with the mixing length.

Modules tested: ember.implicit, ember.transport, ember.util, ember.grid

Test cases:
- the mean at a node of the cells that touch it
- the fields of each model give back the viscosity that they are made from, but for
  what comes in being the least
- coarser grids have the mixing length and a cap on the wall distance, and the grid given neither
- the first guess on the blocks has no part, and the flow is that of a march without
- it is not for a restart, if turned off, for a model with no guess, or with no viscosity
- a model of one's own, that guesses some of its fields
- what makes no sense is refused
"""

import dataclasses

import numpy as np
import pytest
from test_implicit import _duct

from ember import _implicit, util
from ember.implicit import ImplicitSolver
from ember.transport import MenterSST, SpalartAllmaras, Transport

pytestmark = pytest.mark.skipif(
    not _implicit.available(), reason="kernels are not built for this machine"
)

MODELS = [SpalartAllmaras(), MenterSST()]
by_model = pytest.mark.parametrize("model", MODELS, ids=["sa", "sst"])


def _ready(model, guess=1.0):
    """A duct with what comes in, and that times `guess` on the blocks."""
    grid = _duct()
    (block,) = grid
    nu = float((block.mu / block.rho).mean())
    tke = 1.5 * (0.02 * float(np.asarray(block.V).max())) ** 2
    values = {"nu_sa": 3 * nu, "tke": tke, "omega_inv": 10 * nu / tke, "c": 1.0}
    for name in model.names:
        block.set_field(name, guess * values.get(name, 1.0))
        block.patches.inlet[0].set_field(name, values.get(name, 1.0))
    return grid


def _solver(model, **kwargs):
    law = model.wall_law or "fit"
    return ImplicitSolver(
        **{"n_step": 2000, "transport": model, "wall_law": law} | kwargs
    )


@pytest.fixture
def levels(monkeypatch):
    """What each grid of a march was marched with, in order."""
    seen = []
    run = ImplicitSolver._run_level

    def spy(self, grid, *args, **kwargs):
        wdist = max(float(block.wdist.max()) for block in grid)
        fields = {k: np.array(v) for k, v in grid[0].fields.items()}
        seen.append((grid[0].shape, self.transport, wdist, fields))
        return run(self, grid, *args, **kwargs)

    monkeypatch.setattr(ImplicitSolver, "_run_level", spy)
    return seen


def test_a_node_has_the_mean_of_the_cells_that_touch_it():
    cells = np.random.default_rng(0).random((4, 3, 5))
    nodes = util.cell_to_node(cells)
    assert nodes.shape == (5, 4, 6)
    for i, j, k in np.ndindex(nodes.shape):
        touch = (slice(max(n - 1, 0), n + 1) for n in (i, j, k))
        assert np.isclose(nodes[i, j, k], cells[tuple(touch)].mean())


def _viscous(ratio, model):
    """A block with a viscosity at its nodes, and the guess of a model from that."""
    grid = _ready(model)
    (block,) = grid
    block.set_Vx(block.Vx * np.linspace(0.5, 1.0, block.nj)[:, None])
    block.set_mu_turb(ratio * np.asarray(block.mu))
    inlet = {k: float(v.mean()) for k, v in block.patches.inlet[0].fields.items()}
    return block, inlet, model.from_mu_turb(block, inlet)


def test_the_field_of_spalart_and_allmaras_gives_back_the_viscosity():
    shape = _duct()[0].shape
    ratio = 10 ** np.random.default_rng(0).uniform(-6, 5, shape)
    ratio[0] = 0.0
    block, inlet, guess = _viscous(ratio, SpalartAllmaras())
    chi = guess["nu_sa"] * np.asarray(block.rho / block.mu)
    found = chi**4 / (chi**3 + 7.1**3)
    least = guess["nu_sa"] <= inlet["nu_sa"]
    assert np.allclose(found[~least], ratio[~least], rtol=1e-5)
    assert np.all(found[least] >= ratio[least] * (1 - 1e-5))
    assert least[0].all() and not least.all()
    assert np.all(guess["nu_sa"] >= inlet["nu_sa"])


def test_the_fields_of_the_sst_model_give_back_the_viscosity():
    shape = _duct()[0].shape
    ratio = 10 ** np.random.default_rng(0).uniform(-3, 4, shape)
    ratio[0] = 0.0
    block, inlet, guess = _viscous(ratio, MenterSST())
    tke, omega_inv = guess["tke"], guess["omega_inv"]
    nu_turb = ratio * np.asarray(block.mu / block.rho)
    least = inlet["tke"] * inlet["omega_inv"]
    assert np.allclose(tke * omega_inv, np.maximum(nu_turb, least), rtol=1e-4)
    # The energy by which the stress is a fixed part of it, where that is more than comes in
    more = tke > 1.001 * inlet["tke"]
    stress = nu_turb * util.cell_to_node(block.strain_rate)
    assert more.any() and not more.all()
    assert np.allclose(0.31 * tke[more], stress[more], rtol=1e-4)
    assert np.all(tke >= 0.999 * inlet["tke"]) and np.all(omega_inv > 0)


@by_model
@pytest.mark.parametrize("n_levels", [1, 2])
def test_coarser_grids_have_the_mixing_length(levels, model, n_levels):
    grid = _ready(model)
    grid.calculate_wdist()
    before = np.array(grid[0].wdist)
    _solver(model, n_levels=n_levels, n_step=30, tol_settle=0.0).run(grid)
    assert len(levels) == n_levels + 1
    *coarse, fine = levels
    pitch = 2 * np.pi * (grid[0].r.min() + grid[0].r.max()) / 2 / grid[0].Nb
    for _, transport, wdist, _ in coarse:
        assert transport is None and wdist <= 0.1001 * pitch
    assert fine[1] is model and fine[2] > 0.2 * pitch
    assert np.array_equal(grid[0].wdist, before)
    # What it starts from has the viscosity of a boundary layer, and not that set before
    first = np.prod([fine[3][name] for name in model.names], axis=0)
    assert first.max() > 2 * first.min()


@by_model
def test_the_first_guess_has_no_part(model):
    """From ones that are far apart, one of which the model itself might fail from."""
    runs = []
    for guess in (1e-3, 1.0, 300.0):
        grid = _ready(model, guess)
        history = _solver(model).run(grid)
        assert not history.diverged and history.i_step[-1] < 1900
        runs.append(np.array(grid[0].conserved))
    assert np.array_equal(runs[0], runs[1]) and np.array_equal(runs[1], runs[2])


@by_model
def test_the_flow_is_that_of_a_march_without(model):
    """At the end of long marches, as the two are not as far from it where they settle."""
    flows, viscous = [], []
    for start in (True, False):
        grid = _ready(model)
        conf = {"n_step": 1000, "tol_settle": 0.0, "mixing_length_start": start}
        assert not _solver(model, **conf).run(grid).diverged
        flows.append(np.array(grid[0].Vx))
        viscous.append(np.array(grid[0].mu_turb))
    assert np.abs(flows[0] - flows[1]).max() < 5e-3 * flows[0].max()
    assert np.abs(viscous[0] - viscous[1]).max() < 2e-2 * viscous[0].max()


class Tracer(Transport):
    names = ("c",)


class Own(Transport):
    """A field from the viscosity, and one that is left as it was set."""

    names = ("a", "b")

    def from_mu_turb(self, block, inlet):
        return {"a": inlet["a"] + block.mu_turb / block.mu}


@pytest.mark.parametrize("case", ["off", "restart", "tracer", "inviscid"])
def test_the_model_is_marched_on_coarser_grids_if_not(levels, case):
    model = {"tracer": Tracer(), "inviscid": Own()}.get(case, SpalartAllmaras())
    grid = _ready(model)
    grid[0].set_mu_turb(0.0)  # A march with no viscous terms does not
    short = {"n_step": 10, "tol_settle": 0.0}
    solver = _solver(model, **short, inviscid=case == "inviscid")
    if case == "off":
        solver = dataclasses.replace(solver, mixing_length_start=False)
    if case == "restart":
        solver = dataclasses.replace(solver.restart(), n_levels=1)
    solver.run(grid)
    assert [transport for _, transport, _, _ in levels] == [model, model]


def test_a_restart_goes_on_from_the_fields_it_is_given(levels):
    model = SpalartAllmaras()
    grid = _ready(model, 7.0)
    _solver(model, n_step=5, tol_settle=0.0).restart().run(grid)
    ((shape, transport, _, fields),) = levels
    assert shape == grid[0].shape and transport is model
    nu_sa = 7.0 * grid[0].patches.inlet[0].fields["nu_sa"].mean()
    assert np.allclose(fields["nu_sa"], nu_sa)


def test_a_model_may_guess_some_of_its_fields(levels):
    grid = _ready(Own())
    values = np.random.default_rng(0).random(grid[0].shape).astype("f4")
    grid[0].set_field("b", values)
    _solver(Own(), n_step=5).run(grid)
    fields = levels[-1][3]
    assert np.allclose(fields["a"].min(), 1.0) and fields["a"].max() > 2
    assert np.array_equal(fields["b"], values)


def test_a_guess_of_no_field_is_refused():
    class Wrong(Own):
        def from_mu_turb(self, block, inlet):
            return {"d": 1.0}

    with pytest.raises(ValueError, match="from_mu_turb"):
        _solver(Wrong(), n_step=5).run(_ready(Wrong()))
