"""Tests for transported fields at mixing planes.

Test cases:
- the mean that leaves a face is that of an independent sum, whichever way the face is laid out
- nodes where the flow comes back, and stations with no flow or no weight
- both sides have one value, with a span that is flipped and pitches that differ
- a station where the flow is reversed gives its mean the other way
- near no flow at all, only one side is entered
- equations hold the side that is entered and no other, and follow a change of direction
- a field that varies over the pitch goes on as its mean, and its flux is conserved
- so it is where some of the flow comes back over part of the pitch
- a plane alters nothing in a field that is the same over the pitch
- the product with a weight is conserved, and that of the SST model is its viscosity
- a value on walls comes before that of a plane, and every place of a node has the same one
- marches, with a start on half the grid: a uniform field, and both turbulence models
- weights that make no sense are refused
"""

import numpy as np
import pytest
from nonreflecting_util import LEN_M
from test_mixing import by_layout, make_chain, make_pair
from test_transport import Tracer, _march

import ember.block
import ember.grid
from ember import _implicit
from ember.average import mass_average
from ember.cases import build_duct_grid
from ember.implicit import ImplicitSolver
from ember.patch import InletPatch, MixingPatch, OutletPatch, PeriodicPatch
from ember.transport import MenterSST, SpalartAllmaras, Transport

pytestmark = pytest.mark.skipif(
    not _implicit.available(), reason="kernels are not built for this machine"
)


class Pair(Transport):
    """Two fields, the second weighted by the first at a mixing plane."""

    names = ("a", "b")
    mix_weights = {"b": "a"}  # noqa: RUF012


def _by_span(patch, array):
    """Values on a patch by span and pitch."""
    array = np.broadcast_to(array, patch.shape)
    return np.moveaxis(array, (patch.span_dim, patch.pitch_dim), (0, 1))[..., 0]


def _flux_out(patch):
    """Mass flow per area out of the block at each node, and the share of pitch it is for."""
    b = patch.block_view
    x, r, t = (np.asarray(_by_span(patch, a), "f8") for a in (b.x, b.r, b.t))
    dx, dr = (np.gradient(a.mean(1)) for a in (x, r))
    other = patch.block_view_offset_1
    way = [_by_span(patch, a).mean(1) for a in (b.x - other.x, b.r - other.r)]
    normal = np.stack((dr, -dx)) / np.hypot(dx, dr)
    normal = normal * np.sign((normal * way).sum(0))
    rhoV = [_by_span(patch, b.rho * V) for V in (b.Vx, b.Vr)]
    dt = np.abs(np.diff(t, axis=1))
    share = np.zeros(t.shape)
    share[:, 1:] += dt / 2
    share[:, :-1] += dt / 2
    share /= share.sum(1, keepdims=True)
    return normal[0][:, None] * rhoV[0] + normal[1][:, None] * rhoV[1], share


def _mean(patch, name, by=None):
    """The mean over the pitch by the mass flow that goes out, and by a field too."""
    flux, share = _flux_out(patch)
    weight = share * np.maximum(flux, 0)
    if by:
        weight = weight * _by_span(patch, patch.block_view.fields[by])
    field = _by_span(patch, patch.block_view.fields[name])
    with np.errstate(invalid="ignore"):  # Stations with no flow out have none
        return (weight * field).sum(1) / weight.sum(1)


def _vary(grid, seed=0, swing=20.0):
    """Give each block a flow and two fields that vary at every node."""
    rng = np.random.default_rng(seed)
    for block in grid:
        for name in ("Vx", "Vr", "Vt"):
            V = np.asarray(getattr(block, name))
            getattr(block, f"set_{name}")(V + swing * rng.uniform(-1, 1, block.shape))
        for name in ("a", "b"):
            block.set_field(name, rng.uniform(0.1, 1.0, block.shape))
    return grid


def _exchange(grid, names=("a", "b"), weights=None):
    """What goes over the planes of a grid, by patch."""
    grid.connectivity.mixing.exchange_step()
    sides = grid.connectivity.mixing.exchange_fields(names, weights or {})
    return {grid[i].patches[j].label: side for (i, j), side in sides.items()}


def _uneven(flip):
    """Two sides with a different number of nodes over the pitch, and the span of one flipped."""
    grid, up, dn = make_pair(npitch_up=9, npitch_dn=14)
    if flip:
        old = grid[1]
        block = ember.block.Block(shape=old.shape)
        for name in ("fluid", "Nb"):
            getattr(block, f"set_{name}")(getattr(old, name))
        for name in ("x", "r", "t", "conserved"):
            getattr(block, f"set_{name}")(np.asarray(getattr(old, name))[:, ::-1])
        dn = MixingPatch(i=0, label="dn")
        block.patches.append(dn)
        grid = ember.grid.Grid([grid[0], block])
    return grid, up, dn


# What goes over a plane


@by_layout
@pytest.mark.parametrize("chi, bow", [(0, 0), (35, 0.01), (90, 0), (180, 0), (270, 0)])
def test_the_mean_is_that_of_the_mass_flow_out(chi, bow, axes):
    grid, up, _ = make_pair(npitch_up=9, chi=chi, bow=bow, axes=axes, stretch=0.4)
    _vary(grid)
    grid.connectivity.mixing.exchange_step()
    found, back = up.get_field_avg(("b", "a"), {"b": "a"})
    assert not back.any()
    assert np.allclose(found[:, 0], _mean(up, "b", by="a"), rtol=2e-3)
    assert np.allclose(found[:, 1], _mean(up, "a"), rtol=2e-3)
    # It is not merely the mean over the pitch
    _, share = _flux_out(up)
    plain = (share * _by_span(up, up.block_view.fields["a"])).sum(1)
    assert np.abs(found[:, 1] - plain).max() > 1e-2


def test_nodes_where_the_flow_comes_back_have_no_part():
    grid, up, _ = make_pair(npitch_up=9)
    block = _vary(grid)[0]
    grid.connectivity.mixing.exchange_step()
    Vx, field = np.array(block.Vx), np.array(block.fields["a"])
    Vx[-1, :, 3:6] = -30.0
    field[-1, :, 3:6] = 1e6
    block.set_Vx(Vx)
    block.set_field("a", field)
    found, back = up.get_field_avg(("a",), {})
    found = found[:, 0]
    assert np.array_equal(back, _flux_out(up)[0] < 0)
    assert np.allclose(found, _mean(up, "a"), rtol=1e-4) and found.max() < 1


def test_a_station_with_nothing_to_weight_by_has_a_plainer_mean():
    grid, up, _ = make_pair(npitch_up=9)
    block = _vary(grid)[0]
    grid.connectivity.mixing.exchange_step()
    Vx, a = np.array(block.Vx), np.array(block.fields["a"])
    Vx[-1, 0] = 0.0
    a[-1, 2] = 0.0
    a[-1, 3, :4] = -1.0  # Not to have a weight below zero
    block.set_Vx(Vx)
    block.set_Vr(0.0)
    block.set_field("a", a)
    found = up.get_field_avg(("b",), {"b": "a"})[0][:, 0]
    _, share = _flux_out(up)
    b = _by_span(up, up.block_view.fields["b"])
    assert np.isclose(found[0], (share * b).sum(1)[0], rtol=1e-5)
    assert np.isclose(found[2], _mean(up, "b")[2], rtol=1e-4)
    assert b[3, 4:].min() <= found[3] <= b[3, 4:].max()


@pytest.mark.parametrize("flip", [False, True])
def test_both_sides_have_the_value_that_crosses(flip):
    """With more nodes over the pitch on one side than on the other."""
    grid, up, dn = _uneven(flip)
    _vary(grid)
    sides = _exchange(grid, weights={"b": "a"})
    (enters1, value1), (enters2, value2) = sides[up.label], sides[dn.label]
    assert not enters1.any() and enters2.all()
    assert np.allclose(value1[:, 0], _mean(up, "a"), rtol=1e-4)
    assert np.allclose(value1[:, 1], _mean(up, "b", by="a"), rtol=1e-4)
    assert np.array_equal(value2, value1[:: -1 if flip else 1])
    assert np.ptp(value1[:, 0]) > 0.02


@pytest.mark.parametrize("flip", [False, True])
def test_a_reversed_station_gives_its_mean_the_other_way(flip):
    grid, up, dn = _uneven(flip)
    _vary(grid, swing=5.0)
    stations = 1, 5 if flip else 1
    for block, j in zip(grid, stations):
        Vx = np.array(block.Vx)
        Vx[:, j] = -30.0
        block.set_Vx(Vx)
    sides = _exchange(grid)
    (enters1, value1), (enters2, value2) = sides[up.label], sides[dn.label]
    assert np.array_equal(np.nonzero(enters1)[0], [stations[0]] * 9)
    assert np.array_equal(np.nonzero(~enters2)[0], [stations[1]] * 14)
    assert np.array_equal(value1, value2[:: -1 if flip else 1])
    assert np.isclose(value1[1, 0], _mean(dn, "a")[stations[1]], rtol=1e-4)
    others = np.arange(7) != 1
    assert np.allclose(value1[others, 0], _mean(up, "a")[others], rtol=1e-4)


def test_near_no_flow_each_station_has_one_direction():
    """Each side has a flag that is slow to change, and here both of them are set."""
    grid, up, dn = make_pair()
    _vary(grid, swing=0.0)
    both = False
    for V in (-20.0, 20.0, 1e-3, -1e-3, 0.0):
        for block in grid:
            Vx = np.array(block.Vx)
            Vx[:, 3] = V
            block.set_Vx(Vx)
        sides = _exchange(grid)
        (enters1, value1), (enters2, value2) = sides[up.label], sides[dn.label]
        assert np.array_equal(value1, value2)
        # One is entered at every node, and the other at none
        whole1, whole2 = enters1.all(1), enters2.all(1)
        assert np.array_equal(whole1, ~whole2)
        both |= up._entering_shared[3] == dn._entering_shared[3]
    assert both


# The equations, in a flow that is held


def _chain(n_block=2, npitch=9, ni=17, state=None, **fields):
    """Blocks in a row, periodic over the pitch, with values for the first inlet."""
    states = [{"ni": ni, "nspan": 9, **(state or {})} for _ in range(n_block)]
    grid, planes = make_chain(states, npitch=npitch)
    for block in grid:
        block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])
        for name in fields:
            block.set_field(name, 0.5)
    inlet, outlet = InletPatch(i=0), OutletPatch(i=-1)
    grid[0].patches.append(inlet)
    grid[-1].patches.append(outlet)
    for name, value in fields.items():
        inlet.set_field(name, value)
    inlet.set_Po_To(float(grid[0].Po.mean()), float(grid[0].To.mean()))
    inlet.set_Alpha(float(grid[0].Alpha.mean()))
    inlet.set_Beta(0.0)
    outlet.set_P(float(grid[0].P.mean()))
    grid = ember.grid.Grid(list(grid))
    grid.set_L_ref(LEN_M)
    grid.calculate_wdist()
    return grid, planes


def _settle(grid, model, n_step=40):
    """Solve for the fields in the flow as it is."""
    march = _march(grid, model)
    for i in range(n_step):
        grid.connectivity.mixing.exchange_step()
        march.transport.step(1e4, i == 0)
    return march.transport


def _wave(npitch, low=0.2, high=1.0):
    """Values that differ over the pitch of an inlet, and are the same at both ends."""
    wave = 0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, npitch))
    return (low + (high - low) * wave)[None, None, :]


def _flux(patch, *names):
    """Flux of a product of fields through each station, over the mass flow there."""
    flux, share = _flux_out(patch)
    product = np.prod([_by_span(patch, patch.block_view.fields[n]) for n in names], 0)
    return (share * flux * product).sum(1) / (share * flux).sum(1)


def test_a_field_goes_on_as_its_mean():
    """Through two planes, with blocks that differ in how many nodes they have."""
    grid, planes = _chain(3, npitch=(9, 13, 17), c=_wave(9))
    _settle(grid, Tracer())
    for up, dn in planes:
        after = _by_span(dn, dn.block_view.fields["c"])
        assert np.ptp(after, axis=1).max() == 0.0
        assert np.allclose(after[:, 0], _mean(up, "c"), rtol=1e-5)
        assert np.allclose(_flux(up, "c"), _flux(dn, "c"), rtol=1e-5)
    before = _by_span(planes[0][0], planes[0][0].block_view.fields["c"])
    assert np.ptp(before, axis=1).min() > 0.05
    # It has no source, so what leaves is the mean of what came in
    (outlet,) = grid.patches.outlet
    assert np.allclose(_flux(outlet, "c"), _flux(planes[0][0], "c"), rtol=1e-4)


def test_the_flux_is_conserved_where_some_of_the_flow_comes_back():
    """At part of the pitch, of fields that vary there too."""
    grid, planes = _chain(a=_wave(9), b=1.2 - _wave(9))
    ((up, dn),) = planes
    for block in grid:
        Vx = np.array(block.Vx)
        Vx[:, 2:6, 3:6] = -40.0
        block.set_Vx(Vx)
    _settle(grid, Pair())
    flux, share = _flux_out(up)
    back = flux < 0
    gross = (share * np.abs(flux)).sum(1)
    net = (share * flux).sum(1)
    assert back[2:6].any(1).all() and np.all(net[2:6] < 0.7 * gross[2:6])
    for names in (("a",), ("a", "b")):
        product = np.prod([_by_span(dn, dn.block_view.fields[n]) for n in names], 0)
        assert np.allclose(_flux(up, *names), product[:, 0], rtol=1e-4)
    a, after = (_by_span(p, p.block_view.fields["a"]) for p in (up, dn))
    assert np.allclose(a[back], after[back], rtol=1e-4)
    assert 0.2 - 1e-5 < a.min() and a.max() < 1 + 1e-5


def test_a_plane_alters_no_field_that_is_the_same_over_the_pitch():
    """With diffusion, decay and a profile over the span, next to one long block."""
    profile = np.linspace(0.2, 1.0, 9) ** 2
    cut, _ = _chain(2, c=profile)
    whole, _ = _chain(1, ni=33, c=profile)
    block = whole[0]
    x = np.linspace(0, 2 * LEN_M, 33)[:, None, None]
    block.set_x(block.x - block.x + cut[0].x[0, 0, 0] + x)
    whole.calculate_wdist()
    for grid in (cut, whole):
        _settle(grid, Tracer(1e-4, 50.0))
    one, two = (np.asarray(b.fields["c"]) for b in cut)
    alone = np.asarray(block.fields["c"])
    joined = np.concatenate((one, two[1:]))
    assert np.ptp(alone[:, 4, 0]) > 0.02
    # Diffusion along the flow is all that does not go over a plane
    assert np.abs(joined - alone).max() < 2e-3


def test_the_product_with_a_weight_is_conserved():
    # Without swirl, which would carry them over the lines of the grid and smooth them out
    grid, planes = _chain(state={"Vt": 0.0}, a=_wave(9), b=1.2 - _wave(9))
    _settle(grid, Pair())
    ((up, dn),) = planes
    assert np.allclose(_flux(up, "a"), _flux(dn, "a"), rtol=1e-5)
    assert np.allclose(_flux(up, "a", "b"), _flux(dn, "a", "b"), rtol=1e-4)
    # Which the mean of the field alone does not do
    assert np.all(_mean(up, "b") > 1.05 * _flux(dn, "b"))


def test_the_viscosity_of_the_sst_model_is_what_crosses():
    """Most of the energy in a wake, and a stream between with a far longer time scale."""
    assert MenterSST.mix_weights == {"omega_inv": "tke"}
    grid, up, dn = make_pair(npitch_up=33)
    for block in grid:
        wake = np.exp(-(((np.linspace(-1, 1, block.nk)) / 0.2) ** 2))
        block.set_field("tke", np.broadcast_to(0.1 + 50 * wake, block.shape))
        block.set_field("omega_inv", np.broadcast_to(1e-2 - 9.9e-3 * wake, block.shape))
    sides = _exchange(grid, MenterSST.names, MenterSST.mix_weights)
    tke, omega_inv = sides[dn.label][1].T
    flux = _flux(up, "tke", "omega_inv")
    assert np.allclose(tke * omega_inv, flux, rtol=1e-4)
    plain = _exchange(grid, MenterSST.names)[dn.label][1].T
    assert np.all(np.prod(plain, 0) > 2 * flux)


def test_the_side_that_is_held_follows_the_flow():
    grid, planes = _chain(c=_wave(9))
    ((up, dn),) = planes
    march = _march(grid, Tracer())
    transport = march.transport
    for V in (None, -30.0, 30.0):
        if V is not None:
            for block in grid:
                Vx = np.array(block.Vx)
                Vx[:, 4] = V
                block.set_Vx(Vx)
        grid.connectivity.mixing.exchange_step()
        transport.step(1e4, True)
        held = [
            _by_span(p, transport._place(transport.held["c"], i)[p.slice])
            for i, p in enumerate((up, dn))
        ]
        back = np.zeros(9, bool)
        back[4] = V == -30.0
        assert np.array_equal(held[0], np.repeat(back[:, None], 9, 1))
        assert np.array_equal(held[1], np.repeat(~back[:, None], 9, 1))
        c = _by_span(up, up.block_view.fields["c"])
        assert (np.ptp(c[4]) == 0.0) == bool(back[4])


def test_a_value_on_walls_comes_before_that_of_a_plane():
    model = Tracer(1e-3)
    model.at_wall = {"c": 0.25}
    grid, planes = _chain(c=1.0)
    _settle(grid, model)
    for patch in planes[0]:
        c = _by_span(patch, patch.block_view.fields["c"])
        assert np.all(c[[0, -1]] == 0.25) and np.all(c[1:-1] > 0.25)


def test_every_place_of_a_node_has_the_same_value():
    """Where the second row is of two blocks, and a node is on two planes."""
    grid, _ = _chain(c=_wave(9))
    blocks = []
    for old, part in ((grid[0], None), (grid[1], (0, 5)), (grid[1], (4, None))):
        some = old[:, slice(*part)] if part else old
        block = ember.block.Block(shape=some.shape)
        for name in ("fluid", "Nb"):
            getattr(block, f"set_{name}")(getattr(old, name))
        for name in ("x", "r", "t", "conserved"):
            getattr(block, f"set_{name}")(np.array(getattr(some, name)))
        block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])
        if part:
            block.patches.append(PeriodicPatch(j=-1 if part[0] == 0 else 0))
            block.patches.append(MixingPatch(i=0))
            block.patches.append(OutletPatch(i=-1))
        else:
            block.patches.append(MixingPatch(i=-1, j=(0, 4)))
            block.patches.append(MixingPatch(i=-1, j=(4, -1)))
            block.patches.append(InletPatch(i=0))
            block.patches[-1].set_field("c", _wave(9))
        blocks.append(block)
    grid = ember.grid.Grid(blocks)
    grid.set_L_ref(LEN_M)
    grid.calculate_wdist()
    rng = np.random.default_rng(0)
    for block in grid:
        block.set_field("c", rng.random(block.shape))
    transport = _settle(grid, Tracer(), 3)
    eq = transport.equations
    for array in (transport.field, transport.held["c"]):
        array = array[transport.to_place].astype("f8")
        low, high = np.full(eq.n, np.inf), np.full(eq.n, -np.inf)
        np.minimum.at(low, eq.ids, array)
        np.maximum.at(high, eq.ids, array)
        assert np.array_equal(low, high)
    assert np.array_equal(grid[1].fields["c"][:, -1], grid[2].fields["c"][:, 0])


@pytest.mark.parametrize("weights", [{"a": "c"}, {"c": "a"}, ["a"]])
def test_weights_that_make_no_sense_are_refused(weights):
    grid, _ = _chain(a=1.0, b=1.0)
    model = Pair()
    model.mix_weights = weights
    with pytest.raises(ValueError, match="mix_weights"):
        _march(grid, model)


# With the flow


def _duct(cut):
    """A duct with walls at hub and casing, cut in two by a plane or not."""
    grid = build_duct_grid(
        48 * 16 * 12, nj=17, nk=13, ER=1.2, periodic_k="full", length_ratio=6.0
    )
    if not cut:
        return grid
    (old,) = grid
    blocks = []
    for part, end in ((slice(0, old.ni // 2 + 1), -1), (slice(old.ni // 2, None), 0)):
        some = old[part]
        block = ember.block.Block(shape=some.shape)
        for name in ("fluid", "Nb"):
            getattr(block, f"set_{name}")(getattr(old, name))
        for name in ("x", "r", "t"):
            getattr(block, f"set_{name}")(np.array(getattr(some, name)))
        block.set_Omega(float(old.Omega))
        block.set_conserved(np.array(some.conserved))
        block.patches.extend([PeriodicPatch(k=0), PeriodicPatch(k=-1)])
        block.patches.append(MixingPatch(i=end))
        blocks.append(block)
    blocks[0].patches.append(old.patches.inlet[0].copy())
    blocks[1].patches.append(old.patches.outlet[0].copy())
    grid = ember.grid.Grid(blocks)
    grid.set_L_ref(old.L_ref)
    grid.calculate_wdist()
    return grid


def _set(grid, **fields):
    for block in grid:
        for name, value in fields.items():
            block.set_field(name, value)
            for patch in block.patches.inlet:
                patch.set_field(name, value)


def test_a_uniform_field_stays_so_in_a_march():
    grid = _duct(cut=True)
    _set(grid, c=0.3)
    history = ImplicitSolver(n_step=40, transport=Tracer(1e-4)).run(grid)
    assert not history.diverged
    assert max(np.abs(b.fields["c"] - 0.3).max() for b in grid) < 1e-6


@pytest.mark.parametrize("model", [SpalartAllmaras(), MenterSST()])
def test_a_duct_in_two_has_the_same_turbulence(model):
    """To what the wall stations of the plane of the flow cost, which is some of its loss."""
    found = []
    for cut in (False, True):
        grid = _duct(cut)
        block = grid[0]
        nu = float((block.mu / block.rho).mean())
        tke = 1.5 * (0.02 * float(np.asarray(block.V_rel).max())) ** 2
        values = {"nu_sa": 3 * nu, "tke": tke, "omega_inv": 10 * nu / tke}
        _set(grid, **{name: values[name] for name in model.names})
        solver = ImplicitSolver(n_step=2000, transport=model, wall_law=model.wall_law)
        history = solver.run(grid)
        assert not history.diverged and history.i_step[-1] < 1900
        exit_ = grid[-1].patches.outlet[0].block_view.squeeze()
        found.append([mass_average(exit_.fields[n], exit_) for n in model.names])
    assert np.allclose(*found, rtol=0.07)
    for name in model.names:
        if name in model.mix_weights:
            continue
        up, dn = grid.patches.mixing
        assert np.allclose(_flux(up, name)[1:-1], _flux(dn, name)[1:-1], rtol=5e-3)
