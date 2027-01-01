"""Tests for the values and gradients at the cells of a block.

Modules tested: ember.block (cells, grad, vorticity, vorticity_rel, strain_rate),
ember._cells

Test cases, of `cells`:
- Coordinates, density and momenta are the mean of the corners, and so is the pressure of a
  perfect gas, in a flow with shear across a cell
- They give the polar source of the solver
- It is up to date after each setter, and forms again only what has changed
- It cannot be written to, and a copy can, without effect on the block
- Every public property is at cells, or raises, on a slice and a copy too
Of the gradients, on a mesh that is skewed, twisted and stretched:
- A uniform field gives exactly zero, and any other is second order
- x and r give unit vectors, and a slice gives the part of the whole
- Flows with known vorticity, strain rate and divergence
- What is not one number for each node raises
"""

import inspect

import numpy as np
import pytest

from ember import _cells, util
from ember.block import Block, _CellBlock
from ember.block_util import concatenate
from ember.fluid import PerfectFluid
from ember.grid import Grid

L_REF = 0.3
V_REF = 120.0


def make_coords(n):
    """Nodes of a twisted, skewed and stretched passage."""
    ni, nj, nk = (n, n, n) if np.isscalar(n) else n
    a, b, c = np.meshgrid(
        *(np.linspace(0.0, 1.0, m) for m in (ni, nj, nk)), indexing="ij"
    )
    x = 0.1 * (a + 0.15 * np.sin(2.0 * b + c) + 0.1 * a**2)
    r = 0.4 + 0.1 * (b + 0.2 * b**2 + 0.15 * np.sin(2.0 * a + c))
    t = 0.2 * (c + 0.3 * a + 0.2 * np.sin(2.0 * b))
    return np.stack([x, r, t], axis=-1)


def make_block(n=(9, 8, 10), flow=True):
    block = Block((n, n, n) if np.isscalar(n) else n)
    block.set_L_ref(L_REF)
    block.set_xrt(make_coords(n))
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
    block.set_fluid(fluid.change_ref(rho_ref=0.7, V_ref=V_REF, Rgas_ref=287.0))
    block.set_Nb(31)
    if flow:
        rng = np.random.default_rng(3)
        block.set_P_T(1e5 * rng.uniform(0.9, 1.1, block.shape), 300.0)
        block.set_Vxrt(rng.uniform(0.0, 300.0, (*block.shape, 3)))
        block.set_Omega(200.0)
    return block


def mean(x):
    """Mean of the corners of each cell, in double precision."""
    x = np.asarray(x, np.float64)
    for axis in range(3):
        n = x.shape[axis]
        x = 0.5 * (x.take(range(n - 1), axis) + x.take(range(1, n), axis))
    return x


# ---- cells


def test_mean_of_corners():
    block = make_block()
    block.set_wdist(0.01 * block.x)
    block.set_mu_turb(1e-3 * block.r)
    block.set_fac_lam(block.r)
    cells = block.cells
    assert cells.shape == block.shape_cell
    for name in ("x", "r", "t", "rho", "rhoVx", "rhoVr", "rhorVt"):
        np.testing.assert_allclose(
            getattr(cells, name), mean(getattr(block, name)), rtol=2e-6, err_msg=name
        )
    for name in ("wdist", "mu_turb", "fac_lam"):
        np.testing.assert_allclose(
            getattr(cells, name), mean(getattr(block, name)), rtol=2e-6, err_msg=name
        )


def test_shear_does_not_heat_a_cell():
    """Pressure is the mean of the corners, and would not be if the energy were."""
    block = make_block()
    np.testing.assert_allclose(block.cells.P, mean(block.P), rtol=1e-6)
    assert np.max(block.cells.rhoe / mean(block.rhoe)) < 0.995

    block.set_P_T(1e5, 300.0)
    for set_ in (block.set_Vx, block.set_Vr, block.set_Vt):
        set_(np.where(np.indices(block.shape)[1] % 2, 300.0, 0.0))
    np.testing.assert_allclose(block.cells.P, 1e5, rtol=1e-6)
    np.testing.assert_allclose(block.cells.T, 300.0, rtol=1e-6)


def test_gives_the_polar_source_of_the_solver():
    block = make_block()
    Grid([block]).update_sources(inviscid=True)
    Grid([block]).add_polar_source()
    fluid = block.fluid
    c = block.cells
    P_offset = float(block.P_offset_nd) * fluid.P_ref
    source = ((c.P - P_offset) + c.rho * c.Vt**2) / c.r * block.vol
    want = block.F_body_nd[..., 2] * fluid.P_ref * L_REF**2
    np.testing.assert_allclose(source, want, rtol=1e-4, atol=1e-5 * np.abs(want).max())


SETTERS = {
    "set_x": lambda b: b.set_x(2.0 * b.x),
    "set_r": lambda b: b.set_r(1.5 * b.r),
    "set_xrt": lambda b: b.set_xrt(b.xrt * np.float32(1.1)),
    "set_P_T": lambda b: b.set_P_T(1.2 * b.P, 350.0),
    "set_Vx": lambda b: b.set_Vx(0.5 * b.Vx),
    "set_Vt": lambda b: b.set_Vt(0.5 * b.Vt),
    "set_wdist": lambda b: b.set_wdist(1.0),
    "set_Omega": lambda b: b.set_Omega(17.0),
    "set_Nb": lambda b: b.set_Nb(5),
    "set_L_ref": lambda b: b.set_L_ref(1.0),
    "set_fluid": lambda b: b.set_fluid(PerfectFluid(1005.0, 1.4, 1.8e-5, 0.72)),
    "masked": lambda b: b.masked(b.x > 0.05).set_P_T(5e4, 400.0),
    "view": lambda b: b[2:4].set_P_T(5e4, 400.0),
    "conserved_nd": lambda b: (
        np.multiply(b.conserved_nd, 1.5, out=b.conserved_nd),
        b.update_cached_conserved(),
    ),
}


@pytest.mark.parametrize("name", SETTERS)
def test_is_up_to_date(name):
    block = make_block()
    block.set_wdist(0.5)
    names = ("x", "r", "t", "wdist", "rho", "P", "T", "Vt", "U", "Ma_rel", "Po")
    _ = [getattr(block.cells, x) for x in names]
    SETTERS[name](block)
    fresh = block.copy().cells
    for x in names:
        want = getattr(fresh, x)
        np.testing.assert_allclose(
            getattr(block.cells, x), want, rtol=1e-5, atol=1e-6, err_msg=x
        )
    assert block.cells.Omega == block.Omega and block.cells.pitch == block.pitch


def test_only_what_changed_is_formed_again(monkeypatch):
    block = make_block()
    block.set_wdist(0.5)
    done = []
    flow, average = _cells.flow, _cells.average
    monkeypatch.setattr(_cells, "flow", lambda *a: (done.append("flow"), flow(*a)))
    monkeypatch.setattr(_cells, "average", lambda *a: (done.append("x"), average(*a)))

    def count(change=lambda: None):
        done.clear()
        change()
        _ = block.cells
        return sorted(done)

    assert count() == ["flow"] + ["x"] * 4  # x, r, t and wdist. The rest are not set
    assert count() == []
    assert count(lambda: block.set_wdist(1.0)) == ["x"]
    assert count(lambda: block.set_Vx(1.0)) == ["flow"]
    assert count(lambda: block.set_Omega(1.0)) == []
    cells = block.cells
    P = cells.P_nd
    block.set_wdist(0.1)
    assert block.cells is cells and cells.P_nd is P


def test_unset_raises_and_coordinates_do_not():
    block = make_block(flow=False)
    np.testing.assert_allclose(block.cells.x, mean(block.x), rtol=1e-6)
    for name in ("P", "Vx", "wdist", "mu_turb"):
        with pytest.raises(ValueError, match="not been initialised"):
            getattr(block.cells, name)


def test_read_only_but_for_a_copy():
    block = make_block()
    cells = block.cells
    for change in (
        lambda: cells.set_Vx(1.0),
        lambda: cells.set_Omega(1.0),
        lambda: cells[0].set_P_T(1e5, 300.0),
        lambda: cells.conserved_nd.fill(0.0),
    ):
        with pytest.raises(ValueError, match=r"frozen|read-only"):
            change()
    copy = cells.copy()
    copy.set_Vx(1.0)
    copy.set_Omega(1.0)
    np.testing.assert_allclose(copy.Vx, 1.0, rtol=1e-6)
    assert block.cells.Vx.max() > 1.0 and block.Vx.max() > 1.0 and block.Omega == 200.0


def test_needs_cells():
    block = make_block()
    for bad in (block[0], block[:1], Block((4,)), Block()):
        with pytest.raises(ValueError, match="Only a 3D block"):
            _ = bad.cells
    for bad in (block[0], Block((4,))):
        with pytest.raises(ValueError, match="three-dimensional"):
            bad.grad(np.zeros(bad.shape))
        for name in ("vorticity", "vorticity_rel", "strain_rate"):
            with pytest.raises(ValueError, match="three-dimensional"):
                getattr(bad, name)


# Of the whole block, and not at a point
WHOLE = ["L_ref", "Nb", "Omega", "Omega_nd", "P_offset_nd", "flat", "fluid", "frozen"]
WHOLE += ["label", "ndim", "ni", "nj", "nk", "nvar", "patches", "pitch", "r_mid_nd"]
WHOLE += ["rpm", "shape", "size", "fields"]
# Those with components
VECTORS = {"conserved": 5, "conserved_nd": 5, "xr": 2, "xrrt": 3, "xrt": 3, "xrt_nd": 3}
VECTORS |= {"Vxrt": 3, "Vxrt_nd": 3, "Vxrt_rel": 3}


@pytest.mark.parametrize("part", ["whole", "slice", "copy"])
def test_every_property_is_at_cells_or_raises(part):
    """One added later fails here until it is put on one side or the other."""
    block = make_block()
    block.set_wdist(1.0)
    block.set_mu_turb(1.0)
    block.set_rpm(100.0)
    cells = {
        "whole": lambda c: c,
        "slice": lambda c: c[:, :, 1:4],
        "copy": lambda c: c.copy(),
    }[part](block.cells)
    names = [
        n
        for n, v in inspect.getmembers(_CellBlock)
        if isinstance(v, property) and not n.startswith("_")
    ]
    n_raise = 0
    for name in names:
        try:
            value = getattr(cells, name)
        except AttributeError as err:
            assert f"block.{name}" in str(err) or name == "cells"
            n_raise += 1
            continue
        if name not in WHOLE:
            shape = (*cells.shape, VECTORS[name]) if name in VECTORS else cells.shape
            assert np.shape(value) == shape, name
    assert n_raise == 38 and len(names) > 100


def test_does_not_concatenate():
    cells = make_block().cells
    with pytest.raises(TypeError, match="cells"):
        concatenate(cells, cells)


# ---- gradients


def field(xrt):
    x, r, t = np.moveaxis(np.asarray(xrt, np.float64), -1, 0)
    return np.sin(20.0 * x) * r**2 * np.cos(3.0 * t)


def field_grad(xrt):
    x, r, t = np.moveaxis(np.asarray(xrt, np.float64), -1, 0)
    sx, cx, st, ct = np.sin(20 * x), np.cos(20 * x), np.sin(3 * t), np.cos(3 * t)
    return np.stack([20 * cx * r**2 * ct, 2 * sx * r * ct, -3 * sx * r * st], axis=-1)


def rel_error(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


@pytest.mark.parametrize("value", [1.0, 1e5, -287.1, 1.0 / 3.0])
def test_uniform_has_no_gradient(value):
    block = make_block(17)
    assert np.all(block.grad(np.full(block.shape, value)) == 0.0)


def test_gradient_is_second_order():
    errors = []
    for n in (9, 17, 33):
        block = make_block(n, flow=False)
        want = field_grad(block.cells.xrt)
        got = block.grad(field(make_coords(n)))
        assert got.shape == (n - 1, n - 1, n - 1, 3) and not got.flags.writeable
        errors.append([rel_error(got[..., m], want[..., m]) for m in range(3)])
    errors = np.array(errors)
    assert np.all(errors[0] < 0.05)
    assert np.all(errors[:-1] / errors[1:] > 3.3)


def test_gradient_of_coordinates():
    block = make_block(17)
    for name, want in (("x", (1, 0, 0)), ("r", (0, 1, 0))):
        np.testing.assert_allclose(
            block.grad(getattr(block, name)) - want, 0.0, atol=2e-3
        )


def test_gradients_of_a_slice_are_part_of_the_whole():
    block = make_block()
    part = (slice(2, 7), slice(1, 6), slice(0, 5))
    cells = (slice(2, 6), slice(1, 5), slice(0, 4))
    got = block[part].grad(block.P[part])
    whole = block.grad(block.P)
    tol = 1e-4 * np.abs(whole).max()
    np.testing.assert_allclose(got, whole[cells], atol=tol)
    for name in ("vorticity", "vorticity_rel", "strain_rate"):
        whole = getattr(block, name)
        tol = 1e-4 * np.abs(whole).max()
        np.testing.assert_allclose(getattr(block[part], name), whole[cells], atol=tol)


def test_gradients_do_not_depend_on_direction():
    """A block turned round in any index has the same gradients, turned round."""
    block = make_block()
    want = block.grad(block.P), block.vorticity, block.strain_rate, block.cells.P
    for axis in range(3):
        flip = block.flip(axis)
        got = flip.grad(flip.P), flip.vorticity, flip.strain_rate, flip.cells.P
        for g, w in zip(got, want):
            tol = 1e-4 * np.abs(w).max()
            np.testing.assert_allclose(g, np.flip(w, axis), atol=tol)


@pytest.mark.parametrize("bad", ["vol", "Vxrt", "P", 1.0])
def test_grad_refuses_what_is_not_one_number_a_node(bad):
    block = make_block()
    value = getattr(block, bad) if bad in ("vol", "Vxrt") else bad
    with pytest.raises(ValueError, match="one number for each node"):
        block.grad(value)


def flow_block(n, Vxrt, Omega=0.0):
    """A block with velocity from a function of the coordinates, and not uniform density."""
    block = make_block(n, flow=False)
    xrt = make_coords(n)
    block.set_Omega(Omega)
    block.set_P_T(1e5, 300.0 + 200.0 * xrt[..., 0])
    block.set_Vxrt(np.stack(np.broadcast_arrays(*Vxrt(*np.moveaxis(xrt, -1, 0))), -1))
    return block


def divergence(block):
    c = block.cells
    return (
        block.grad(block.Vx)[..., 0]
        + block.grad(block.Vr)[..., 1]
        + block.grad(block.Vt)[..., 2]
        + c.Vr / c.r
    )


def test_solid_body_rotation():
    A = 150.0
    block = flow_block(17, lambda x, r, t: (0.0, 0.0, A * r), Omega=A)
    np.testing.assert_allclose(block.vorticity / (2 * A) - [1, 0, 0], 0.0, atol=3e-3)
    np.testing.assert_allclose(block.vorticity_rel / (2 * A), 0.0, atol=3e-3)
    np.testing.assert_allclose(block.strain_rate / (2 * A), 0.0, atol=3e-3)
    np.testing.assert_allclose(divergence(block) / (2 * A), 0.0, atol=3e-3)


def test_free_vortex():
    A = 50.0
    errors = []
    for n in (9, 17, 33):
        block = flow_block(n, lambda x, r, t: (0.0, 0.0, A / r))
        want = 2.0 * A / block.cells.r**2
        curl = np.abs(block.vorticity).max() / want.max()
        errors.append((curl, rel_error(block.strain_rate, want)))
    errors = np.array(errors)
    assert np.all(errors[-1] < 1e-3)
    assert np.all(errors[0] / errors[1] > 3.3)


def test_uniform_cartesian_flow():
    """One direction in space, for which the velocity along r and theta varies."""

    def V(x, r, t):
        return 30.0, 100.0 * np.cos(t + 0.4), -100.0 * np.sin(t + 0.4)

    scale = 100.0 / 0.4
    for n, tol in ((9, 8e-3), (17, 2e-3), (33, 1e-3)):
        block = flow_block(n, V)
        for value in (block.vorticity, block.strain_rate, divergence(block)):
            assert np.abs(value).max() / scale < tol


def test_axial_shear():
    block = flow_block(33, lambda x, r, t: (4000.0 * (r - 0.4) ** 2, 0.0, 0.0))
    want = 8000.0 * (block.cells.r - 0.4)
    tol = 2e-3 * np.abs(want).max()
    np.testing.assert_allclose(block.strain_rate, np.abs(want), atol=tol)
    np.testing.assert_allclose(block.vorticity[..., 2], -want, atol=tol)
    np.testing.assert_allclose(block.vorticity[..., :2], 0.0, atol=tol)


def test_strain_rate_of_each_component():
    """Against the definition, from the gradients of the velocity one by one."""
    block = make_block()
    gx, gr, gt = (block.grad(v).astype("f8") for v in (block.Vx, block.Vr, block.Vt))
    turn, spread = (mean(v) / mean(block.r) for v in (block.Vt, block.Vr))
    S = np.zeros((*block.shape_cell, 3, 3))
    S[..., 0, :], S[..., 1, :], S[..., 2, :] = gx, gr, gt
    S[..., 1, 2] -= turn
    S[..., 2, 2] += spread
    curl = np.stack(
        [
            S[..., 2, 1] - S[..., 1, 2],
            S[..., 0, 2] - S[..., 2, 0],
            S[..., 1, 0] - S[..., 0, 1],
        ],
        axis=-1,
    )
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    want = np.sqrt(2.0 * (S**2).sum(axis=(-1, -2)))
    np.testing.assert_allclose(block.strain_rate, want, rtol=1e-4)
    tol = 1e-4 * np.abs(curl).max()
    np.testing.assert_allclose(block.vorticity, curl, atol=tol)


def test_mixing_length_uses_the_relative_vorticity():
    block = make_block()
    block.set_wdist(1e-4)
    Grid([block]).update_sources(inviscid=False)
    mu_turb = block._mu_turb_cell_nd * block._mu_ref
    size = np.sqrt((block.vorticity_rel.astype("f8") ** 2).sum(axis=-1))
    want = block.cells.rho * (0.41 * block.cells.wdist) ** 2 * size
    assert want.max() < 3000.0 * 1.8e-5
    np.testing.assert_allclose(mu_turb, want, rtol=1e-3)


def test_shapes_of_runs():
    """Rows longer than the run of the kernel, and blocks of one cell."""
    for shape in ((2, 2, 2), (65, 3, 2), (66, 2, 3), (131, 4, 3)):
        block = make_block(shape)
        gx = block.grad(block.Vx)
        np.testing.assert_allclose(
            block.vorticity[..., 1],
            gx[..., 2] - block.grad(block.Vt)[..., 0],
            atol=1e-3 * np.abs(block.vorticity).max(),
        )


def test_kernels_want_the_right_arrays():
    x = util.empty((4, 4, 4))
    with pytest.raises(ValueError, match="shape"):
        _cells.average(x, util.empty((4, 4, 4)))
    with pytest.raises(TypeError, match="single precision"):
        _cells.average(x, np.empty((3, 3, 3), order="F"))
