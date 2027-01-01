"""The viscous force in C (:mod:`ember._visc`) against the same sums in numpy.

The reference is written from the definition, over whole arrays in double
precision: gradients by Gauss, the mixing length, the mean stress on each face,
the wall function, and the flows through all faces added up. The block it is
compared on has nothing in it that is zero, uniform or symmetric by luck: a
skewed mesh, swirl, walls that turn at speeds of their own, faces that are
partly wall, surfaces with slip, and viscosity, conductivity, specific heat and laminar fraction
that all vary.
"""

import types

import numpy as np
import pytest
from test_wall_yplus import A1, A2, A3, RE_SMALL, _reichardt_cf_np

import ember.block
import ember.grid
from ember import _visc, fortran, util
from ember.fluid import PerfectFluid
from ember.inviscid import InviscidPatch

ENDS = ("i1", "ni", "j1", "nj", "k1", "nk")
PR_TURB = 0.9


def _at(axis, index):
    """Index of one layer of the last three axes."""
    return (Ellipsis, *(index if x == axis else slice(None) for x in range(3)))


def _wave(shape, seed, low, high):
    """A smooth field with no symmetry, between two values."""
    phase = np.random.default_rng(seed).uniform(0.0, 6.0, 4)
    i, j, k = np.meshgrid(*(np.linspace(0.0, 1.0, n) for n in shape), indexing="ij")
    x = np.sin(5.0 * i + phase[0]) + np.sin(4.0 * j + 2.0 * k + phase[1])
    x += np.sin(6.0 * k - 3.0 * i + phase[2]) + np.sin(7.0 * i * j + phase[3])
    return low + (high - low) * (x + 4.0) / 8.0


def _build(shape, cusp=None):
    """What :mod:`ember._visc` reads of a block, and transport for it."""
    block = ember.block.Block(shape=shape)
    xrt = util.linmesh3((0.0, 0.3), (0.5, 0.8), (0.0, 0.2), shape)
    block.set_x(xrt[..., 0] + 0.03 * xrt[..., 1] + _wave(shape, 1, 0.0, 0.01))
    block.set_r(xrt[..., 1] + _wave(shape, 2, 0.0, 0.01))
    block.set_t(xrt[..., 2] + 0.1 * xrt[..., 0] + _wave(shape, 3, 0.0, 0.008))
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72))
    block.set_P_T(1e5, _wave(shape, 4, 280.0, 340.0).astype("f4"))
    block.set_Vx(_wave(shape, 5, 50.0, 150.0).astype("f4"))
    block.set_Vr(_wave(shape, 6, -30.0, 30.0).astype("f4"))
    block.set_Vt(_wave(shape, 7, -60.0, 120.0).astype("f4"))
    block.set_Omega(60.0)
    block.set_wdist(_wave(shape, 8, 0.0, 0.1).astype("f4"))
    block.set_fac_lam(_wave(shape, 9, 0.0, 0.8).astype("f4"))

    rng = np.random.default_rng(10)
    weight, solid, spin = {}, {}, {}
    for end, plane in block.ijk_wall_visc.items():
        # A third each of walls, of free faces and of faces that are partly both
        w = rng.uniform(-1.0, 2.0, plane.shape).clip(0.0, 1.0)
        weight[end] = np.asfortranarray(w.astype("f4"))
        # A half of them solid too, where they are not wall
        slips = rng.random(plane.shape) < 0.5
        solid[end] = np.asfortranarray(np.where(slips, 0.0, w).astype("f4"))
    if cusp:
        for faces in (weight, solid):
            faces["wallk1"][:] = faces["wallnk"][:] = 1.0
    for end, plane in block.Omega_wall_nd.items():
        s = float(block.Omega_nd) * rng.uniform(-1.0, 2.0, plane.shape)
        spin[end] = np.asfortranarray(s.astype("f4"))

    names = "conserved_nd T_nd r_nd wdist_nd fac_lam vol_nd dAi_nd dAj_nd dAk_nd"
    out = types.SimpleNamespace(**{x: getattr(block, x) for x in names.split()})
    out.shape, out.Omega_nd = shape, block.Omega_nd
    out.ijk_wall_visc, out.ijk_wall_conv, out.Omega_wall_nd = weight, solid, spin
    out.i_cusp, out.j_cusp = cusp or ((0, 0), (0, 0))

    # Viscosity by which both sides of the limit of mu_t and of the switch in the
    # friction factor are met
    mu = np.exp(_wave(shape, 11, np.log(1e-8), np.log(1.0)))
    fields = mu, 1.4 * mu * _wave(shape, 12, 0.7, 1.3), _wave(shape, 13, 0.8, 1.2)
    return out, tuple(np.asfortranarray(x, dtype="f4") for x in fields)


def _mean(x, *axes):
    """Mean over neighbours along each of these of the last three axes."""
    for axis in axes:
        x = np.moveaxis(x, axis - 3, 0)
        x = np.moveaxis(0.5 * (x[1:] + x[:-1]), 0, axis - 3)
    return x


def _reference(block, transport, law=0, faces=None):
    """tau and q, the turbulent viscosity and the force, in double precision."""
    f8 = np.float64
    mu, kappa, cp = (np.asarray(x, f8) for x in transport)
    cons, T, r = (
        np.asarray(getattr(block, x), f8) for x in ["conserved_nd", "T_nd", "r_nd"]
    )
    vol, om = np.asarray(block.vol_nd, f8), float(block.Omega_nd)
    dA = [np.asarray(getattr(block, f"dA{x}_nd"), f8) for x in "ijk"]
    others = [[y for y in range(3) if y != x] for x in range(3)]
    rho = cons[..., 0]
    V = np.stack([cons[..., 1], cons[..., 2], cons[..., 3] / r]) / rho
    V[2] -= om * r

    def grad(x):
        out = sum(np.diff(_mean(x, *others[a]) * dA[a], axis=a + 1) for a in range(3))
        out = out / vol
        out[1] -= _mean(x, 0, 1, 2) / _mean(r, 0, 1, 2)
        return out

    gx, gr, gt = (grad(x) for x in V)
    swirl = _mean(V[2], 0, 1, 2) / _mean(r, 0, 1, 2)
    curl = np.sqrt(
        (gt[1] + swirl - gr[2]) ** 2 + (gx[2] - gt[0]) ** 2 + (gr[0] - gx[1]) ** 2
    )
    mu_c = _mean(mu, 0, 1, 2)
    mix = (
        _mean(rho, 0, 1, 2)
        * (0.41 * _mean(np.asarray(block.wdist_nd, f8), 0, 1, 2)) ** 2
        * curl
    )
    lam = np.asarray(block.fac_lam, f8)
    mu_t = (1.0 - _mean(lam, 0, 1, 2)) * np.minimum(mix, 3000.0 * mu_c)
    shear = [gx[0], gr[1], gt[2], gx[1] + gr[0], gx[2] + gt[0], gr[2] + gt[1] - swirl]
    cond = _mean(kappa, 0, 1, 2) + mu_t * _mean(cp, 0, 1, 2) / PR_TURB
    tq = np.concatenate([(mu_c + mu_t) * np.stack(shear), -cond * grad(T)])

    force, first, count = np.zeros((4, *vol.shape)), [], {"wall": 0, "laminar": 0}
    for a in range(3):
        ends = []
        for end in (0, 1):
            w = np.asarray(block.ijk_wall_conv[f"wall{ENDS[2 * a + end]}"], f8)
            x = (2.0 * w - 1.0) * tq[_at(a, slice(-1, None) if end else slice(0, 1))]
            if faces is not None and faces[2 * a + end] is not None:
                halo = np.asarray(faces[2 * a + end], f8)[..., 1]
                x = np.expand_dims(np.moveaxis(halo, 1, 0), a + 1)
            ends.append(x)
        s = _mean(np.concatenate([ends[0], tq, ends[1]], axis=a + 1), a)
        rf, Vf, d = _mean(r, *others[a]), _mean(V, *others[a]), dA[a]
        F = np.stack(
            [
                s[0] * d[0] + s[3] * d[1] + s[4] * d[2],
                s[3] * d[0] + s[1] * d[1] + s[5] * d[2],
                s[4] * d[0] + s[5] * d[1] + s[2] * d[2],
            ]
        )
        work = Vf[0] * F[0] + Vf[1] * F[1] + (Vf[2] + om * rf) * F[2]
        F = np.stack([F[0], F[1], rf * F[2], work - (s[6:] * d).sum(axis=0)])
        first.append(F.copy())

        for end in (0, 1):
            at, off, name = _at(a, -end), _at(a, -2 if end else 1), ENDS[2 * a + end]
            w = np.asarray(block.ijk_wall_visc[f"wall{name}"], f8).squeeze(a)
            turn = np.asarray(block.Omega_wall_nd[f"omega_wall{name}_nd"], f8).squeeze(
                a
            )
            U = Vf[off].copy()
            U[2] -= (turn - om) * rf[at]
            speed, area = (
                np.sqrt((U**2).sum(axis=0) + 1e-9),
                np.sqrt((d[at] ** 2).sum(axis=0)),
            )
            rho_w, mu_w = (_mean(x, *others[a])[off] for x in (rho, mu))
            Re = rho_w * speed * vol[at] / np.maximum(area, 1e-20) / mu_w
            if law:
                cf = _reichardt_cf_np(Re)
            else:
                ln = np.log(np.maximum(Re, RE_SMALL))
                cf = np.where(Re < RE_SMALL, 2.0 / Re, A1 + A2 / ln + A3 / ln**2).clip(
                    0.0
                )
            part = _mean(lam, *others[a])[at]
            cf = part * 2.0 / Re + (1.0 - part) * cf
            U *= (-1.0 if end else 1.0) * 0.5 * cf * rho_w * speed * area
            U[2] *= rf[at]
            F[at] = w * F[at] + (1.0 - w) * np.concatenate([U, turn[None] * U[2:]])
            count["wall"] += np.sum(w < 1.0)
            count["laminar"] += np.sum((w < 1.0) & (Re < RE_SMALL))
        force += np.diff(F, axis=a + 1)

    if block.i_cusp[0]:
        cells = tuple(slice(p - 1, q - 1) for p, q in (block.i_cusp, block.j_cusp))
        half = 0.5 * (first[2][..., 0] - first[2][..., -1])[(slice(None), *cells)]
        force[(slice(None), *cells, 0)] += half
        force[(slice(None), *cells, -1)] += half
    count["limited"] = np.mean(mix > 3000.0 * mu_c)
    return tq, mu_t, np.moveaxis(force, 0, -1), count


def _force(block, transport, faces=(None,) * 6, **kwargs):
    ni, nj, nk = block.shape
    out = np.full((ni - 1, nj - 1, nk - 1, 4), np.nan, "f4", order="F")
    mu_t = np.full((ni - 1, nj - 1, nk - 1), np.nan, "f4", order="F")
    _visc.force(block, transport, PR_TURB, faces, out, mu_t, **kwargs)
    return out, mu_t


def _shell(block, transport, which=range(6)):
    shapes = ember.block._viscous_face_shapes(*block.shape)
    faces = [np.full(n, np.nan, "f4", order="F") for n in shapes]
    faces = [x if i in which else None for i, x in enumerate(faces)]
    _visc.shell(block, transport, PR_TURB, faces)
    return faces


def _close(got, want, tol=2e-5):
    """Agreement of each component to within a part of its largest value."""
    got, want = (np.moveaxis(np.atleast_1d(x), -1, 0) for x in (got, want))
    for m, (a, b) in enumerate(zip(got, want)):
        error = np.abs(a - b).max() / np.abs(b).max()
        assert error < tol, f"component {m} is out by {error:.1e}"


# Runs of cells are 32 long and vectors 8, so these end on and beside both
SHAPES = [
    (8, 7, 6),
    (33, 6, 5),
    (34, 5, 9),
    (42, 40, 7),
    (73, 9, 8),
    (2, 2, 2),
    (4, 3, 2),
]


@pytest.mark.parametrize("law", [0, 1])
@pytest.mark.parametrize("shape", SHAPES)
def test_force_is_that_of_the_definition(shape, law):
    block, transport = _build(shape)
    _, mu_t, want, count = _reference(block, transport, law)
    if min(shape) > 4:
        assert 0.02 < count["limited"] < 0.98
        assert 0.02 < count["laminar"] / count["wall"] < 0.98
    got, got_mu = _force(block, transport, law=law)
    _close(got, want)
    _close(got_mu[..., None], mu_t[..., None])


@pytest.mark.parametrize("shape", SHAPES)
def test_shell_is_the_stress_at_the_ends(shape):
    """The cells at each end, and beyond it what a wall or a free face leaves.

    The tolerance is for the round-off of a temperature gradient over short cells.
    """
    block, transport = _build(shape)
    tq = _reference(block, transport)[0]
    for i, face in enumerate(_shell(block, transport)):
        want = np.moveaxis(tq[_at(i // 2, -(i % 2))], 0, 1)
        w = block.ijk_wall_conv[f"wall{ENDS[i]}"].squeeze(i // 2)[:, None]
        scale = np.abs(tq).max(axis=(1, 2, 3))[:, None]
        assert np.abs((face[..., 0] - want) / scale).max() < 2e-4
        assert np.abs((face[..., 1] - (2 * w - 1) * want) / scale).max() < 2e-4


def test_neighbours_are_read_from_the_ends_given():
    """Any stress beyond an end is used there, and only an end given one needs it."""
    block, transport = _build((41, 9, 8))
    rng = np.random.default_rng(3)
    faces = _shell(block, transport)
    for face in faces:
        face[..., 1] *= rng.uniform(-1.0, 2.0, face.shape[:-1])
    _close(
        _force(block, transport, faces)[0], _reference(block, transport, faces=faces)[2]
    )
    for which in [(4, 5), (0,), (1, 2)]:
        some = [x if i in which else None for i, x in enumerate(faces)]
        want = _reference(block, transport, faces=some)[2]
        _close(_force(block, transport, some)[0], want)
    # And without any it is as if each had been given its own
    given = _force(block, transport, _shell(block, transport))[0]
    _close(_force(block, transport)[0], given, 1e-6)


def test_cusp_joins_the_ends_along_k():
    block, transport = _build((40, 9, 8), cusp=((5, 38), (2, 7)))
    want = _reference(block, transport)[2]
    faces = _shell(block, transport, (4, 5))
    _close(_force(block, transport, faces)[0], want)
    # Not by too little to tell: without it the answer is another
    without = _force(block, transport, faces, cusp=(0, 0, 0, 0))[0]
    assert np.abs(without - want).max() > 1e-3 * np.abs(want).max()


@pytest.mark.parametrize("shape", [(41, 40, 19), (300, 4, 9), (20, 70, 5)])
def test_threads_and_panels_do_not_matter(shape):
    block, transport = _build(shape)
    faces = _shell(block, transport)
    want, want_mu = _force(block, transport, faces)
    for rows in (1, 2, 5, 16, 1000):
        got, mu_t = _force(block, transport, faces, rows=rows)
        _close(got, want, 2e-6)
        np.testing.assert_array_equal(mu_t[:-1, :-1, :-1], want_mu[:-1, :-1, :-1])
    pool = fortran.omp_pool
    before = int(pool.pool_nthreads())
    try:
        for n in (1, 2, 3, 5, 8):
            pool.pool_set_nthreads(n)
            got, mu_t = _force(block, transport, faces)
            _close(got, want, 2e-6)
            np.testing.assert_array_equal(mu_t[:-1, :-1, :-1], want_mu[:-1, :-1, :-1])
    finally:
        pool.pool_set_nthreads(before)


def test_a_face_of_no_area_has_no_force():
    """Where a wall closes to a point the friction must stay finite."""
    block, transport = _build((12, 6, 5))
    block.dAk_nd = np.array(block.dAk_nd, order="F")
    block.dAk_nd[:, 3:7, :, 0] = 0.0
    for law in (0, 1):
        got = _force(block, transport, law=law)[0]
        assert np.isfinite(got).all()
        if law == 0:  # the reference solves the other only to a finite bound
            _close(got, _reference(block, transport)[2])


def test_yplus_is_from_the_friction_of_the_force():
    """y+ = Re sqrt(cf / 2) on walls, with cf the law's, and 0 off them."""
    block, transport = _build((37, 7, 6))
    block.fac_lam = np.zeros_like(block.fac_lam)
    laminar = np.ones_like(block.fac_lam)
    for law in (0, 1):
        turbulent = _visc.yplus(block, transport, law)
        block.fac_lam, keep = laminar, block.fac_lam
        root_Re = _visc.yplus(block, transport, law)
        block.fac_lam = keep
        for i, (y, root) in enumerate(zip(turbulent, root_Re)):
            wall = block.ijk_wall_visc[f"wall{ENDS[i]}"].squeeze(i // 2) == 0.0
            assert (y[~wall] == 0.0).all() and (y[wall] > 0.0).all()
            Re = root[wall] ** 2
            want = Re * np.sqrt(0.5 * _visc.friction(Re, law))
            np.testing.assert_allclose(y[wall], want, rtol=1e-5)


def test_arguments_are_checked():
    """ctypes does not know what the C reads and writes, so this must."""
    block, transport = _build((9, 7, 6))
    mu, kappa, cp = transport
    with pytest.raises((ValueError, TypeError)):
        _force(block, (mu.astype("f8"), kappa, cp))
    with pytest.raises((ValueError, TypeError)):
        _force(block, (mu, kappa[:-1], cp))
    with pytest.raises((ValueError, TypeError)):
        _force(block, (mu, kappa, np.ascontiguousarray(cp)))
    with pytest.raises((ValueError, TypeError)):
        _force(block, transport, scratch=np.empty(10, "f4"))
    with pytest.raises(ValueError, match="cusp"):
        _force(block, transport, cusp=(1, 5, 1, 7))


def test_surfaces_with_slip_have_no_drag():
    """So with slip all round, a block has no force from outside, torque or heat."""
    shape = (12, 9, 10)
    block = ember.block.Block(shape=shape)
    xrt = util.linmesh3((0.0, 0.3), (0.5, 0.8), (0.0, 0.2), shape)
    for m, name in enumerate("xrt"):
        getattr(block, f"set_{name}")(xrt[..., m] + _wave(shape, m, 0.0, 0.008))
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-3, Pr=0.72))
    block.set_P_T(1e5, _wave(shape, 4, 280.0, 340.0).astype("f4"))
    for m, name in enumerate(("Vx", "Vr", "Vt")):
        getattr(block, f"set_{name}")(_wave(shape, 5 + m, 50.0, 150.0).astype("f4"))
    block.set_Nb(31)
    for a in "ijk":
        block.patches.extend([InviscidPatch(**{a: end}) for end in (0, -1)])
    grid = ember.grid.Grid([block])
    grid.set_L_ref(0.1)
    block.set_wdist(0.01)
    grid.update_sources(False)
    force = np.asarray(block.F_body_nd, "f8")[..., [1, 3, 4]]  # That along r turns
    net, size = force.sum(axis=(0, 1, 2)), np.abs(force).sum(axis=(0, 1, 2))
    assert (size > 0).all()
    assert np.abs(net / size).max() < 1e-5
