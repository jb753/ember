"""Tests for the model of Spalart and Allmaras.

Test cases:
- its terms cancel in a layer of constant stress, whose solution is known, down to the wall
- the sink rate is how fast the source falls as the field rises
- the density in the diffusivity is allowed for
- a developed channel is that of a solution in one dimension, in double precision and
  written apart from ember, on a mesh that resolves the walls and with a wall function
- the field grows from next to nothing to that at a long time step, which is made only once
- the stress of cells on walls is that on the wall, whatever the flow slips by there
- a solver with a wall function other than that of the model is an error
- laminar regions make nothing and have no turbulent viscosity
- the source is the same on any number of threads
- the viscous force takes a turbulent viscosity that it is given, and the flow that of the model
- a march of a duct settles with the field in bounds, to the same flow from two first guesses
- a flow that is not finite is a march that has diverged, and not an error of the model
"""

import ember.fortran
import numpy as np
import pytest
from test_implicit import _cusped, _duct
from test_transport import _march

import ember.block
import ember.fluid
import ember.grid
import ember.patch
from ember import _cells, _implicit
from ember.block_util import wall_yplus
from ember.cases import build_duct_grid
from ember.implicit import ImplicitSolver
from ember.transport import SpalartAllmaras, Transport

pytestmark = pytest.mark.skipif(
    not _implicit.available(), reason="kernels are not built for this machine"
)

KAPPA, SIGMA, CB1, CB2, CV1 = 0.41, 2 / 3, 0.1355, 0.622, 7.1
CW1 = CB1 / KAPPA**2 + (1 + CB2) / SIGMA
RHO = 1e5 / (1005 * 0.4 / 1.4 * 300)


def _net_source(N, y, nu):
    """Production less destruction in a channel, and the gradient of velocity there.

    Lengths are over the half height and velocities over that of friction, so the stress
    falls from one to nothing at the middle.
    """
    x = N / nu
    fv1 = x**3 / (x**3 + CV1**3)
    S = (1 - y) / (nu + N * fv1)
    found = S + N / (KAPPA * y) ** 2 * (1 - x / (1 + x * fv1))
    found = np.maximum(found, 0.3 * S)
    r = np.minimum(N / (found * (KAPPA * y) ** 2), 10)
    g = r + 0.3 * (r**6 - r)
    fw = g * (65 / (g**6 + 64)) ** (1 / 6)
    return CB1 * found * N - CW1 * fw * (N / y) ** 2, S


def _channel(Re, n=201):
    """Distance from the wall, field and velocity of a channel, by Newton steps."""
    nu, stretch = 1 / Re, np.arcsinh(Re / 2)
    y = np.sinh(stretch * np.linspace(0, 1, n)) / np.sinh(stretch)
    h, N, dt = np.diff(y), KAPPA * y * (1 - y / 2), 1e-3
    width = np.r_[0, 0.5 * (y[2:] - y[:-2]), 0.5 * h[-1]]

    def balance(N):
        step = np.diff(N)
        across = (0.5 * (N[1:] + N[:-1]) + nu) * step / h / SIGMA
        other = CB2 / SIGMA * step**2 / h / 2
        out = np.zeros(n)
        out[1:] = width[1:] * _net_source(N[1:], y[1:], nu)[0] + other - across
        out[1:-1] += across[1:] + other[1:]
        return out

    for _ in range(100):
        matrix = np.diag(np.r_[1, width[1:] / dt])
        for j in range(1, n):
            e = np.zeros(n)
            e[j] = 1e-7 * (N[j] + nu)
            matrix[:, j] -= (balance(N + e) - balance(N - e)) / (2 * e[j])
        change = np.linalg.solve(matrix, balance(N))
        change *= min(1, 0.3 / np.max(np.abs(change[1:]) / (N[1:] + nu)))
        N = np.maximum(N + change, 0)
        dt = min(1.5 * dt, 1e8)
        if np.abs(change).max() < 1e-10:
            break
    else:
        raise AssertionError("The reference has not converged.")
    S = np.r_[1 / nu, _net_source(N[1:], y[1:], nu)[1]]
    return y, N, np.r_[0, np.cumsum(0.5 * (S[1:] + S[:-1]) * h)]


def _between_walls(Re, yplus, nk, length=2000.0, shape=(17, 5)):
    """A channel between walls at both ends of k, with no flow in it yet."""
    half = (nk - 1) // 2
    low, high = 1 + 1e-7, 3.0
    for _ in range(100):
        ratio = 0.5 * (low + high)
        full = yplus / Re * (ratio**half - 1) / (ratio - 1)
        low, high = (ratio, high) if full < 1 else (low, ratio)
    w = ratio ** np.arange(half + 1) - 1
    w = w / w[-1]
    z = np.r_[w - 1, (1 - w)[-2::-1]]
    Nb, radius = 6283, 6283 / np.pi
    lines = (
        np.linspace(0, length, shape[0]),
        radius + np.linspace(-0.5, 0.5, shape[1]),
    )
    xrt = np.stack(np.meshgrid(*lines, z / radius, indexing="ij"), -1)
    block = ember.block.Block(shape=xrt.shape[:-1])
    block.set_xrt(xrt)
    block.set_Nb(Nb)
    block.set_fluid(
        ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=RHO / Re, Pr=0.72)
    )
    block.set_Omega(0.0)
    block.set_P_T(1e5, 300.0)
    for name in ("Vx", "Vr", "Vt"):
        getattr(block, f"set_{name}")(0.0)
    inlet, outlet = ember.patch.InletPatch(i=0), ember.patch.OutletPatch(i=-1)
    block.patches.extend([inlet, outlet])
    block.patches.extend([ember.patch.InviscidPatch(j=j) for j in (0, -1)])
    inlet.set_Po_To(1.01e5, 300.0)
    inlet.set_Alpha(0.0)
    inlet.set_Beta(0.0)
    outlet.set_P(1e5)
    block.set_field("nu_sa", 3 / Re)
    inlet.set_field("nu_sa", 3 / Re)
    grid = ember.grid.Grid([block])
    grid.set_L_ref(1.0)
    grid.calculate_wdist(ignore_inviscid=True)
    return grid, 1 - np.abs(z)


def test_the_terms_cancel_in_a_layer_of_constant_stress():
    """There the field is that of a log layer all the way down, and diffusion is uniform."""
    Re = 1000
    grid, d = _between_walls(Re, 0.5, 257, length=10.0)
    block = grid[0]
    y = np.linspace(0, 1, 200_001)
    x = KAPPA * y * Re
    S = Re / (1 + x**4 / (x**3 + CV1**3))
    u = np.r_[0, np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(y))]
    block.set_Vx(np.interp(d, y, u) * np.ones(block.shape))
    block.set_field("nu_sa", KAPPA * d * np.ones(block.shape))
    source = SpalartAllmaras().source(block)["nu_sa"][0]
    diffusion = block.cells.rho * KAPPA**2 / SIGMA
    # But not in the middle, where the two layers meet
    error = (source / diffusion + 1)[:, :, :120]
    assert np.abs(error).max() < 0.03


def test_the_sink_rate_is_that_of_the_source():
    """By the change as the whole field grows, when the gradient term goes as its square."""
    Re = 1000
    grid, d = _between_walls(Re, 1.0, 65)
    block, model = grid[0], SpalartAllmaras()
    y, N, u = _channel(Re)
    block.set_Vx(np.interp(d, y, u) * np.ones(block.shape))
    field = 0.6 * np.interp(d, y, N) * np.ones(block.shape)
    step, both = 0.01, []
    for k in (1 - step, 1 + step, 1):
        block.set_field("nu_sa", k * field)
        source, sink = model.source(block)["nu_sa"]
        both.append(np.array(source, "f8"))
    grad = np.asarray(block.grad(block.fields["nu_sa"]), "f8")
    spread = CB2 / SIGMA * np.asarray(block.cells.rho) * (grad**2).sum(-1)
    falls = -(both[1] - both[0]) / (2 * step) + 2 * spread
    rate = falls / np.asarray(block.cells.fields["nu_sa"])
    assert np.allclose(sink, np.maximum(rate, 0), atol=0.02 * 10, rtol=0.02)
    assert (rate > 1).sum() > rate.size / 2


def test_the_density_in_the_diffusivity_is_allowed_for():
    """Fields that rise and fall along x, and are the same in the cells of the middle."""
    grid, _ = _between_walls(1000, 30.0, 17, length=1.0, shape=(18, 5))
    block = grid[0]
    x = np.asarray(block.x)
    block.set_P_T(1e5, 300 / (1 + 0.5 * (x - 0.5)))
    sources = []
    for slope in (0.01, -0.01):
        block.set_field("nu_sa", 0.02 + slope * (x - 0.5))
        sources.append(np.array(SpalartAllmaras().source(block)["nu_sa"][0])[8])
    nu = np.asarray(block.cells.mu / block.cells.rho)[8]
    expected = -2 * (nu + 0.02) / SIGMA * 0.01 * 0.5 * RHO
    found = sources[0] - sources[1]
    assert np.allclose(found, expected, rtol=0.02)


@pytest.mark.parametrize("Re, yplus, nk", [(1000, 1.0, 65), (5000, 30.0, 97)])
def test_a_channel_is_that_of_a_solution_in_one_dimension(Re, yplus, nk):
    grid, d = _between_walls(Re, yplus, nk)
    block = grid[0]
    y, N, u = _channel(Re)
    V = np.interp(d, y, u)
    if yplus > 5:  # The flow slips where there is a wall function
        V[[0, -1]] = 0.78 * V[1]
    block.set_Vx(V * np.ones(block.shape))
    transport = _march(grid, SpalartAllmaras()).transport
    for i in range(400):
        cfl = 10 * 100 ** min(i / 40, 1)
        transport.step(cfl, i <= 40 or i % 20 == 0)
    field = np.array(block.fields["nu_sa"])[-2, 2]
    exact = np.interp(d, y, N)
    assert not field[0] and not field[-1]
    error = np.abs(field - exact)
    assert error[2:-2].max() < 0.08 * exact.max()
    # Nearer the wall it is the slope that counts
    near = slice(2, nk // 4)
    assert (error / np.maximum(exact, 1e-9))[near].max() < 0.03
    assert error[1] < 0.16 * exact[1]


def test_the_field_grows_from_a_low_guess_at_a_long_time_step():
    """By a hundredfold in tens of steps, which the coarse levels have to keep up with."""
    Re = 1000
    grid, d = _between_walls(Re, 1.0, 65)
    block = grid[0]
    y, N, u = _channel(Re)
    block.set_Vx(np.interp(d, y, u) * np.ones(block.shape))
    transport = _march(grid, SpalartAllmaras()).transport
    for i in range(80):
        transport.step(1e4, i == 0)
        field = block.fields["nu_sa"]
        assert field.min() > -0.01 * N.max() and field.max() < 1.5 * N.max()
    assert np.abs(field[-2, 2] - np.interp(d, y, N)).max() < 0.08 * N.max()


@pytest.mark.parametrize("yplus, slip", [(1.0, 0.4), (30.0, 0.8), (100.0, 0.9)])
def test_the_stress_of_cells_on_walls_is_that_of_the_wall(yplus, slip):
    """Only there is the viscosity not that of the field."""
    Re = 5000
    grid, d = _between_walls(Re, yplus, 65)
    block = grid[0]
    y, N, u = _channel(Re)
    V = np.interp(d, y, u)
    V[[0, -1]] = slip * V[1]
    block.set_Vx(V * np.ones(block.shape))
    block.set_field("nu_sa", np.interp(d, y, N) * np.ones(block.shape))
    found = SpalartAllmaras().mu_turb(block)
    plain = _cells.spalart_visc(block, block.fields["nu_sa"])
    assert np.array_equal(found[:, :, 1:-1], plain[:, :, 1:-1])
    both = wall_yplus(block, wall_law="spalart")
    for k, name in ((0, "yplus_k1"), (-1, "yplus_nk")):
        u_tau = both[name].squeeze() / Re / d[1]
        rate = np.asarray(block.strain_rate)[:, :, k]
        stress = (np.asarray(block.cells.mu)[:, :, k] + found[:, :, k]) * rate
        wall = np.asarray(block.cells.rho)[:, :, k] * u_tau**2
        assert np.allclose(stress, wall, rtol=2e-3)


def test_every_wall_of_a_duct_sets_the_viscosity_of_its_cells():
    """Against the same in numpy, in a flow with no symmetry. A corner takes the greater stress."""
    grid = _duct()
    block = grid[0]
    rng = np.random.default_rng(0)
    block.set_Vx(block.Vx * rng.uniform(0.5, 1.0, block.shape))
    block.set_field("nu_sa", 1e-3)
    block.set_fac_lam(0.3)
    found = SpalartAllmaras().mu_turb(block)
    both = wall_yplus(block, wall_law="spalart")
    cells, per = block.cells, np.zeros(found.shape)
    for axis, ends in ((1, ("j1", "nj")), (2, ("k1", "nk"))):
        area = np.linalg.norm(getattr(block, f"dA{'ijk'[axis]}"), axis=0)
        for end, name in enumerate(ends):
            at = [slice(None)] * 3
            at[axis] = -end
            at = tuple(at)
            y = both[f"yplus_{name}"].reshape(per[at].shape)
            assert (y > 0).all()
            per[at] = np.maximum(per[at], y * area[at] / np.asarray(block.vol)[at])
    rho, mu = np.asarray(cells.rho), np.asarray(cells.mu)
    u_tau = per * mu / rho
    want = rho * u_tau**2 / np.asarray(block.strain_rate) - mu
    most = 10 * (mu + KAPPA * rho * u_tau * 2 * np.asarray(cells.wdist))
    on = per > 0
    assert np.allclose(found[on], 0.7 * np.clip(want, 0, most)[on], rtol=1e-3)


def test_the_viscosity_of_cells_on_walls_is_limited():
    """Where the flow slips so far that there is no strain to give the stress of the wall."""
    grid, _ = _between_walls(5000, 30.0, 65)
    block = grid[0]
    block.set_Vx(10.0)
    block.set_field("nu_sa", 0.0)
    found = np.asarray(SpalartAllmaras().mu_turb(block) / block.cells.mu)[:, :, 0]
    both = wall_yplus(block, wall_law="spalart")["yplus_k1"].squeeze()
    assert np.allclose(found, 10 * (1 + KAPPA * both), rtol=0.01)


@pytest.mark.parametrize("law", [{}, {"wall_law": "reichardt"}])
def test_another_wall_function_is_an_error(law):
    with pytest.raises(ValueError, match="SpalartAllmaras needs wall_law='spalart'"):
        ImplicitSolver(n_step=1, transport=SpalartAllmaras(), **law)
    ImplicitSolver(n_step=1, transport=Transport(), **law)


def test_a_laminar_region_makes_no_turbulence():
    block = _duct()[0]
    block.set_field("nu_sa", 1e-3)
    model = SpalartAllmaras()
    assert np.all(model.mu_turb(block) > 0)
    make = np.array(model.source(block)["nu_sa"][0])
    block.set_fac_lam(1.0)
    assert not np.any(model.mu_turb(block))
    assert np.all(model.source(block)["nu_sa"][0] < make)


def test_threads_do_not_change_the_source():
    pool = ember.fortran.omp_pool
    before = int(pool.pool_nthreads())
    block = _between_walls(5000, 30.0, 97, shape=(67, 5))[0][0]
    block.set_Vx(50 * np.random.default_rng(0).random(block.shape))
    found = []
    try:
        for n in (1, 3):
            pool.pool_set_nthreads(n)
            model = SpalartAllmaras()
            terms = *model.source(block)["nu_sa"], model.mu_turb(block)
            found.append(np.array(terms))
    finally:
        pool.pool_set_nthreads(before)
    assert np.array_equal(*found)


class _Given(Transport):
    """A turbulent viscosity that is given, and no fields."""

    def __init__(self, mu_turb):
        self.given = mu_turb

    def mu_turb(self, block):
        return self.given


@pytest.mark.parametrize("build", [_duct, _cusped, "periodic"])
def test_the_force_takes_the_viscosity_it_is_given(build):
    """That of the mixing length, which changes nothing, and then twice that."""
    if build == "periodic":
        grid = build_duct_grid(25 * 17 * 13, nj=17, nk=13, periodic_k="full")
    else:
        grid = build()
    block = grid[0]
    block.set_Vr(10 * np.random.default_rng(0).normal(size=block.shape))
    grid.update_sources(False)
    force = np.array(block.F_body_nd)
    mixing = np.array(block.cells.mu_turb)
    for model in (Transport(), _Given(mixing), _Given(2 * mixing)):
        grid.update_sources(False, model=model)
        error = np.abs(block.F_body_nd - force).max() / np.abs(force).max()
        if model.mu_turb(block) is None or model.given is mixing:
            assert error < 1e-6
            assert np.allclose(block.cells.mu_turb, mixing)
    assert error > 0.1
    assert np.allclose(block.cells.mu_turb, 2 * mixing)


def _ready(guess):
    grid = _duct()
    block = grid[0]
    nu = float((block.mu / block.rho).mean())
    block.set_field("nu_sa", guess * nu)
    block.patches.inlet[0].set_field("nu_sa", 3 * nu)
    return grid


def test_a_march_settles_to_a_flow_with_the_viscosity_of_the_model():
    runs = []
    for guess in (3, 100):
        grid = _ready(guess)
        block = grid[0]
        solver = ImplicitSolver(
            n_step=3000,
            tol_settle=1e-3,
            transport=SpalartAllmaras(),
            wall_law="spalart",
            mixing_length_start=False,  # Which would have no use for the guess
        )
        history = solver.run(grid)
        assert not history.diverged and history.i_step[-1] < 2900
        field = np.array(block.fields["nu_sa"])
        assert field.min() > -0.01 * field.max()
        runs.append((np.array(block.Vx), field))
        grid.update_sources(False, model=SpalartAllmaras())
        model = SpalartAllmaras().mu_turb(block)
        assert np.allclose(block.cells.mu_turb, model)
    (V, field), (V_other, other) = runs
    assert np.abs(V - V_other).max() < 0.01 * V.max()
    assert np.abs(field - other).max() < 0.02 * field.max()
    plain = _ready(3)
    ImplicitSolver(n_step=3000).run(plain)
    assert np.abs(V - plain[0].Vx).max() > 0.02 * V.max()


def test_a_flow_that_is_not_finite_is_one_that_diverged(monkeypatch):
    grid = _ready(3)
    transport = _march(grid, SpalartAllmaras()).transport
    flow = np.array(grid[0].conserved_nd)
    flow[3, 3, 3] = np.nan
    monkeypatch.setattr(type(grid[0]), "conserved_nd", flow)
    with pytest.raises(ember.grid.DivergenceError):
        transport.step(1e3, True)
