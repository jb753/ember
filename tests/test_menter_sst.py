"""Tests for the SST model of Menter.

Test cases:
- its wall function, and the state it has in cells on walls, are those of a layer of constant
  stress, solved for here in one dimension and double precision
- its terms are those of the same in numpy, in a flow with no symmetry and walls that meet
- a developed channel is that of a solution in one dimension, on a mesh that resolves the walls
  and with a wall function
- a solver with a wall function other than that of the model is an error
- laminar regions make nothing and have no turbulent viscosity
- fields that are below zero, or zero, give terms that are finite
- the terms are the same on any number of threads
- a march of a duct settles to the same flow from two first guesses, and not that of the
  mixing length
"""

import ember.fortran
import numpy as np
import pytest
from test_implicit import _duct
from test_spalart_allmaras import _between_walls
from test_transport import _march

from ember import _cells, _implicit, _visc, transport
from ember.block_util import wall_yplus
from ember.implicit import ImplicitSolver
from ember.transport import MenterSST

pytestmark = pytest.mark.skipif(
    not _implicit.available(), reason="kernels are not built for this machine"
)

BETA_STAR, A1, KAPPA = 0.09, 0.31, 0.41
# Of the inner part of a layer and of the outer, which F1 blends
SIGMA_K, SIGMA_W = (0.85, 1.0), (0.5, 0.856)
BETA, GAMMA = (0.075, 0.0828), (5 / 9, 0.44)


def _blend(F1, pair):
    return F1 * pair[0] + (1 - F1) * pair[1]


def _nut(k, w, y, stress):
    """Turbulent viscosity in a layer with this stress, and the gradient of velocity.

    In wall units. Each is from the other where the stress is limited, so go round until
    they agree.
    """
    F2 = np.tanh(
        np.maximum(2 * np.sqrt(k) / (BETA_STAR * w * y), 500 / (y**2 * w)) ** 2
    )
    nut = k / w
    for _ in range(60):
        nut = 0.5 * nut + 0.5 * A1 * k / np.maximum(A1 * w, stress / (1 + nut) * F2)
    return nut, stress / (1 + nut)


def _solve(top, channel, n=500):
    """k, omega and velocity from y+ of 0.05 to `top`, in wall units, by Newton steps.

    A channel has its middle at the top. Otherwise the stress is the same throughout, with
    the inner constants, and omega falls as 1/y at the top as it does in the log layer.
    """
    t = np.linspace(np.log(0.05), np.log(top), n)
    y, h, mid = np.exp(t), t[1] - t[0], np.exp(0.5 * (t[1:] + t[:-1]))
    stress = 1 - y / top if channel else np.ones(n)
    power = 0.5 + np.sqrt(0.25 + BETA_STAR * 6 / BETA[0])  # Of k with y in the sublayer

    def balance(x):
        k, W = np.exp(x[:n]), x[n:]
        w = np.exp(W)
        nut, S = _nut(k, w, y, stress)
        F1 = np.ones(n)
        cross = np.gradient(k, t) * np.gradient(W, t) / y**2 * 2 * SIGMA_W[1]
        if channel:
            inner = np.maximum(np.sqrt(k) / (BETA_STAR * w * y), 500 / (y**2 * w))
            outer = 4 * SIGMA_W[1] * k / (np.maximum(cross, 1e-20) * y**2)
            F1 = np.tanh(np.minimum(np.minimum(inner, outer), 10) ** 4)
        most = 10 * BETA_STAR * k * w
        make = np.minimum(nut * S**2, most)
        both = []
        for x_now, size, sigma, net in (
            (x[:n], k, SIGMA_K, make - BETA_STAR * k * w),
            (
                W,
                w,
                SIGMA_W,
                _blend(F1, GAMMA) * np.minimum(S**2, most / nut)
                - _blend(F1, BETA) * w**2
                + (1 - F1) * cross,
            ),
        ):
            per = 1 + _blend(F1, sigma) * nut
            flux = 0.5 * (per[1:] + per[:-1]) * np.sqrt(size[1:] * size[:-1]) / mid
            flux = flux * np.diff(x_now) / h
            out = y * net
            out[1:-1] += np.diff(flux) / h
            out[-1] = y[-1] * net[-1] - 2 * flux[-1] / h
            if not channel and size is w:
                out[-1] = (W[-1] - W[-2]) / h + 1
                out[-1] *= w[-1] * per[-1] / y[-1]
            both.append(out * y / size / per)
        both[0][0] = (x[1] - x[0]) / h - power
        both[1][0] = np.log(6 / BETA[0] / y[0] ** 2) - W[0]
        return np.concatenate(both)

    k = 1 / 0.3 / (1 + (8 / y) ** power)
    w = np.hypot(6 / BETA[0] / y**2, 1 / (0.3 * KAPPA * y))
    x, dt = np.log(np.r_[k, w]), 0.1
    free = np.ones(2 * n)
    free[[0, n]] = 0
    for _ in range(200):
        now = balance(x)
        matrix = np.diag(free / dt)
        for start in range(5):
            # Every fifth at once, as each row has no more than two each side
            for half in (0, n):
                e = np.zeros(2 * n)
                e[half + start : half + n : 5] = 1e-6
                slope = (balance(x + e) - balance(x - e)) / 2e-6
                for j in range(start, n, 5):
                    near = np.arange(max(j - 2, 0), min(j + 3, n))
                    for rows in (near, n + near):
                        matrix[rows, half + j] -= slope[rows]
        change = np.linalg.solve(matrix, now)
        change *= min(1, 0.5 / np.abs(change).max())
        x, dt = x + change, min(2 * dt, 1e10)
        if np.abs(change).max() < 1e-8:
            break
    else:
        raise AssertionError("The reference has not converged.")
    k, w = np.exp(x[:n]), np.exp(x[n:])
    S = _nut(k, w, y, stress)[1]
    return (
        y,
        k,
        w,
        np.r_[y[0], y[0] + np.cumsum(0.5 * (S[1:] * y[1:] + S[:-1] * y[:-1]) * h)],
    )


@pytest.fixture(scope="module")
def layer():
    """A layer of constant stress, as functions of y+: k+, omega+ times y+^2, and u+."""
    y, k, w, u = _solve(3e5, False, 800)
    return [
        lambda at, x=x: np.exp(np.interp(np.log(at), np.log(y), np.log(x)))
        for x in (k, w * y**2, u)
    ]


def test_the_wall_function_is_the_profile_of_the_model(layer):
    Re = np.geomspace(0.1, 1e6, 300)
    found = np.sqrt(2.0 / _visc.friction(Re, 3).astype(np.float64))
    np.testing.assert_allclose(found, layer[2](Re / found), rtol=5e-4)


@pytest.mark.parametrize("yplus", [0.5, 3.0, 10.0, 30.0, 300.0])
def test_cells_on_walls_are_held_to_the_layer(layer, yplus):
    """The source is none where k and omega are those of the layer at the first node."""
    Re = 20_000
    grid, d = _between_walls(Re, yplus, 41)
    block = grid[0]
    block.set_Vx(layer[2](yplus) * (d > 0))
    found = float(wall_yplus(block, wall_law="sst")["yplus_k1"].mean())
    assert np.isclose(found, yplus, rtol=2e-3)
    tke, tau = layer[0](yplus), yplus**2 / layer[1](yplus) / Re
    for k in (0.9, 1.0):
        block.set_field("tke", k * tke)
        block.set_field("omega_inv", k * tau)
        both = MenterSST().source(block)
        for name, value in (("tke", tke), ("omega_inv", tau)):
            source, sink = (np.asarray(x)[:, :, 0] for x in both[name])
            np.testing.assert_allclose(source / sink / value, 1 - k, atol=0.01)


def _in_numpy(block):
    """The terms of the model, written apart from the compiled ones."""
    c = block.cells
    k, tau = (np.asarray(c.fields[n], "f8") for n in ("tke", "omega_inv"))
    rho, mu, d = (np.asarray(x, "f8") for x in (c.rho, c.mu, c.wdist))
    on, S = 1 - np.asarray(c.fac_lam, "f8"), np.asarray(block.strain_rate, "f8")
    w, nu = 1 / tau, mu / rho
    near = np.maximum(np.sqrt(k) / (BETA_STAR * w * d), 500 * nu / (d**2 * w))
    F2 = np.tanh(
        np.maximum(2 * np.sqrt(k) / (BETA_STAR * w * d), 500 * nu / (d**2 * w)) ** 2
    )
    nu_turb = A1 * k / np.maximum(A1 * w, S * F2)
    mu_turb = on * rho * nu_turb
    dk, dtau, root = (
        np.asarray(block.grad(x), "f8")
        for x in (
            block.fields["tke"],
            block.fields["omega_inv"],
            np.sqrt(block.fields["omega_inv"]),
        )
    )
    dw = -dtau / tau[..., None] ** 2
    cross = 2 * rho * SIGMA_W[1] / w * (dk * dw).sum(-1)
    far = 4 * rho * SIGMA_W[1] * k / (np.maximum(cross, 1e-20) * d**2)
    F1 = np.tanh(np.minimum(near, far) ** 4)
    make = np.minimum(mu_turb * S**2, 10 * BETA_STAR * rho * w * k)
    diff_k = mu + _blend(F1, SIGMA_K) * mu_turb
    diff_t = mu + _blend(F1, SIGMA_W) * mu_turb
    # The equation of omega times -tau^2, and what that leaves of its diffusion
    source_w = _blend(F1, GAMMA) * make / nu_turb - _blend(F1, BETA) * rho * w**2
    source_w += (1 - F1) * cross
    fall = 8 * diff_t * (root**2).sum(-1)
    return F1, {
        "diff_k": diff_k,
        "diff_t": diff_t,
        "mu_turb": mu_turb,
        "source_k": make - BETA_STAR * rho * w * k,
        "sink_k": BETA_STAR * rho * w,
        "source_t": -(tau**2) * source_w - fall,
    }


def test_the_terms_are_those_of_the_same_in_numpy():
    """Off the walls, where both blends and both limits are at work in parts of the flow."""
    block = _duct()[0]
    rng = np.random.default_rng(1)
    block.set_Vx(block.Vx * rng.uniform(0.7, 1.0, block.shape))
    block.set_Vr(5 * rng.normal(size=block.shape))
    block.set_fac_lam(0.3)
    V = float(np.asarray(block.Vx).max())
    size = 10 ** rng.uniform(-6, -1, (1, 1, block.nk)) * np.ones(block.shape)
    block.set_field("tke", size * V**2 * rng.uniform(0.7, 1, block.shape))
    time = 10 ** rng.uniform(-6, -2, (1, block.nj, 1)) * np.ones(block.shape)
    block.set_field("omega_inv", time * rng.uniform(0.7, 1, block.shape))
    F1, want = _in_numpy(block)
    inside = (slice(None), slice(1, -1), slice(1, -1))
    assert (F1[inside] < 0.1).any() and (F1[inside] > 0.9).any()
    yplus = transport._yplus(block, "sst")
    fields = [block.fields[n] for n in MenterSST.names]
    for name, found in zip(want, _cells.sst(block, fields, yplus, list(want))):
        error = np.abs(found - want[name])[inside]
        assert np.quantile(error / np.abs(want[name][inside]), 0.98) < 2e-3, name
        assert error.max() < 2e-3 * np.abs(want[name]).max(), name


@pytest.mark.parametrize("Re, yplus, nk", [(1000, 1.0, 65), (5000, 30.0, 97)])
def test_a_channel_is_that_of_a_solution_in_one_dimension(Re, yplus, nk):
    """The fields alone, in the flow of the solution."""
    grid, d = _between_walls(Re, yplus, nk)
    block = grid[0]
    y, k, w, u = _solve(Re, True, 400)

    def at(x):
        return np.interp(d * Re, y, x)

    V = at(u) * (d > 0)
    if yplus > 5:  # The flow slips where there is a wall function
        V[[0, -1]] = 0.78 * V[1]
    block.set_Vx(V * np.ones(block.shape))
    for name, value in (("tke", 1.0), ("omega_inv", 0.05)):
        block.set_field(name, value)
        block.patches.inlet[0].set_field(name, value)
    solver = _march(grid, MenterSST()).transport
    for i in range(400):
        cfl = 10 * 100 ** min(i / 40, 1)
        solver.step(cfl, i <= 40 or i % 20 == 0)
    tke, omega_inv = (np.array(block.fields[n])[-2, 2] for n in MenterSST.names)
    assert not omega_inv[0] and not omega_inv[-1]
    assert np.abs(tke - at(k))[2:-2].max() < 0.08 * k.max()
    error = omega_inv / np.maximum(at(1 / w / Re), 1e-9) - 1
    assert np.abs(error[2:-2]).max() < 0.09


@pytest.mark.parametrize("law", [{}, {"wall_law": "spalart"}])
def test_another_wall_function_is_an_error(law):
    with pytest.raises(ValueError, match="MenterSST needs wall_law='sst'"):
        ImplicitSolver(n_step=1, transport=MenterSST(), **law)


def _ready(ratio=10.0, intensity=0.02):
    grid = _duct()
    block = grid[0]
    nu, V = float((block.mu / block.rho).mean()), float(np.asarray(block.V).max())
    tke = 1.5 * (0.02 * V) ** 2
    block.patches.inlet[0].set_field("tke", tke)
    block.patches.inlet[0].set_field("omega_inv", 10.0 * nu / tke)
    tke = 1.5 * (intensity * V) ** 2
    block.set_field("tke", tke)
    block.set_field("omega_inv", ratio * nu / tke)
    return grid


def test_a_laminar_region_makes_no_turbulence():
    block = _ready()[0]
    block.set_Vx(block.Vx * np.random.default_rng(0).uniform(0.5, 1, block.shape))
    model, inside = MenterSST(), (slice(None), slice(1, -1), slice(1, -1))
    assert np.all(model.mu_turb(block) > 0)
    make = np.array(model.source(block)["tke"][0])
    block.set_fac_lam(1.0)
    assert not np.any(model.mu_turb(block))
    source, sink = model.source(block)["tke"]
    assert np.all(source[inside] < make[inside])
    decay = -sink * np.asarray(block.cells.fields["tke"])
    assert np.allclose(source[inside], decay[inside], rtol=1e-4)


@pytest.mark.parametrize("value", [0.0, -1e-3])
def test_fields_that_are_not_above_zero_give_finite_terms(value):
    block, model = _ready()[0], MenterSST()
    for name in model.names:
        block.set_field(name, value)
    terms = [model.mu_turb(block), *model.diffusivity(block).values()]
    for both in model.source(block).values():
        terms.extend(both)
    assert all(np.isfinite(x).all() for x in terms)
    assert not np.any(terms[0][:, 1:-1, 1:-1] > 1e-6 * block.mu.max())


def test_threads_do_not_change_the_terms():
    pool = ember.fortran.omp_pool
    before = int(pool.pool_nthreads())
    block = _between_walls(5000, 30.0, 97, shape=(67, 5))[0][0]
    rng = np.random.default_rng(0)
    block.set_Vx(50 * rng.random(block.shape))
    block.set_field("tke", rng.random(block.shape))
    block.set_field("omega_inv", rng.random(block.shape))
    found = []
    try:
        for n in (1, 3):
            pool.pool_set_nthreads(n)
            model = MenterSST()
            terms = [model.mu_turb(block), *model.diffusivity(block).values()]
            for both in model.source(block).values():
                terms.extend(both)
            found.append(np.array(terms))
    finally:
        pool.pool_set_nthreads(before)
    assert np.array_equal(*found)


def test_a_march_settles_to_the_same_flow_from_two_first_guesses():
    flows = []
    for guess in ((10.0, 0.02), (300.0, 0.1)):
        grid = _ready(*guess)
        solver = ImplicitSolver(
            n_step=3000,
            tol_settle=1e-3,
            transport=MenterSST(),
            wall_law="sst",
            mixing_length_start=False,  # Which would have no use for the guess
        )
        history = solver.run(grid)
        assert not history.diverged and history.i_step[-1] < 2900
        flows.append(np.array(grid[0].Vx))
        grid.update_sources(False, wall_law="sst", model=MenterSST())
        mu_turb = MenterSST().mu_turb(grid[0])
        assert np.allclose(grid[0].cells.mu_turb, mu_turb)
    assert np.abs(flows[0] - flows[1]).max() < 0.01 * flows[0].max()
    plain = _duct()
    ImplicitSolver(n_step=3000).run(plain)
    assert np.abs(flows[0] - plain[0].Vx).max() > 0.02 * flows[0].max()
