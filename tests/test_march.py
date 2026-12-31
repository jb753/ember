"""The compiled residual and march (``ember._march``) against their definition.

Each function is held to a plain float64 version of what it says it does: flows as sums over
the corners of the faces, the smoothing as a solve with its matrix, the multigrid level by
level, and the nodes as means over cells. None of that knows of the panels, runs, strips
and threads that the compiled code cuts a block into, so shapes are chosen to end those in
every way: single cells, less than a vector, one more than a run, thin in each direction.
"""

import numpy as np
import pytest

from ember import _march, fortran

TOL = 5e-6  # of the greatest value
THREADS = (1, 2, 3, 8)


def _threads(run):
    """Results of `run` at one thread, after checking that others give the same."""
    before = int(fortran.omp_pool.pool_nthreads())
    results = []
    try:
        for n in THREADS:
            fortran.omp_pool.pool_set_nthreads(n)
            results.append(run())
    finally:
        fortran.omp_pool.pool_set_nthreads(before)
    for other in results[1:]:
        for a, b in zip(results[0], other, strict=True):
            _close(b, a, 1e-6)
    return results[0]


def _close(got, want, tol=TOL):
    assert np.isfinite(got).all()
    np.testing.assert_allclose(
        got, want, rtol=0, atol=tol * max(np.abs(want).max(), 1e-30)
    )


def _random(seed=0):
    rng = np.random.default_rng(seed)
    return lambda *shape, low=0.0: np.asfortranarray(rng.random(shape) + low, "f4")


def _smooth(x, sf):
    """Solve (1 - sf d2) along each direction, with no gradient at the ends."""
    for axis in range(3):
        n = x.shape[axis]
        d2 = np.diff(np.eye(n), axis=0)
        x = np.moveaxis(
            np.moveaxis(x, axis, -1) @ np.linalg.inv(np.eye(n) + sf * d2.T @ d2),
            -1,
            axis,
        )
    return x


def _sum_blocks(x):
    """Sums over blocks of eight cells."""
    for axis in range(3):
        n = x.shape[axis] // 2
        x = np.add.reduceat(x, 2 * np.arange(n), axis=axis)
    return x


def _repeat(x):
    for axis in range(3):
        x = np.repeat(x, 2, axis=axis)
    return x


def _to_nodes(x):
    """Mean over the cells round each node, counting those at an end twice."""
    for axis in range(3):
        n = x.shape[axis]
        below = np.take(x, np.r_[0, 0:n], axis=axis)
        x = 0.5 * (below + np.take(x, np.r_[0:n, n - 1], axis=axis))
    return x


# ---- The residual


def _corner_mean(q, axis):
    for other in {0, 1, 2} - {axis}:
        ends = [
            np.take(q, np.arange(q.shape[other] - 1) + z, axis=other) for z in (0, 1)
        ]
        q = 0.5 * (ends[0] + ends[1])
    return q


def _flows(case, axis):
    """Flows of five components through all faces along an axis, and what they are from."""
    cons, P, r = (case[k].astype("f8") for k in ("cons", "P", "r"))
    rho, dP = cons[..., 0], P - case["P_offset"]
    v = [cons[..., 1] / rho, cons[..., 2] / rho, cons[..., 3] / rho]
    mass = [cons[..., 1], cons[..., 2], cons[..., 3] / r - rho * case["Omega"] * r]
    dA = np.moveaxis(case["dA"][axis].astype("f8"), 0, -1)
    free = sum(_corner_mean(m, axis) * dA[..., d] for d, m in enumerate(mass))
    mdot = free.copy()
    for end, wall in zip((0, -1), case["walls"][2 * axis :], strict=False):
        at = [slice(None)] * 3
        at[axis] = [end]
        mdot[tuple(at)] *= wall
    means = [_corner_mean(q, axis) for q in (*v, (cons[..., 4] + P) / rho, dP, r * dP)]
    return (
        _assemble(mdot, mdot, means, means[5] * dA[..., 2], dA, case["Omega"]),
        free,
        means,
        dA,
    )


def _assemble(mass, mdot, means, torque, dA, Omega):
    Vx, Vr, rVt, ho, p, _ = means
    axial, radial = p * dA[..., 0], p * dA[..., 1]
    out = [
        mass,
        mdot * Vx + axial,
        mdot * Vr + radial,
        mdot * rVt + torque,
        mdot * ho + Omega * torque,
    ]
    return np.stack(np.broadcast_arrays(*out), axis=-1)


def _residual(case, cusp, sf):
    total = case["F_body"].astype("f8")
    for axis in range(3):
        f, free, means, dA = _flows(case, axis)
        if axis == 2 and cusp[0] > 0 and f.shape[2] > 2:
            # The two sides trade one flow of mass, angular momentum and energy
            at = (slice(cusp[0] - 1, cusp[1] - 1), slice(cusp[2] - 1, cusp[3] - 1))
            ends = (*at, [0, -1])
            sides = f[..., 0], free, *means, means[5] * dA[..., 2]
            mass, mdot, *mean, torque = (
                x[ends].mean(axis=2, keepdims=True) for x in sides
            )
            f[ends] = _assemble(
                mass,
                mdot,
                mean,
                torque,
                dA[ends],
                case["Omega"],
            )
        total = total - np.diff(f, axis=axis)
    return _smooth(total, sf)


def _case(shape):
    random = _random()
    ni, nj, nk = shape
    ci, cj, ck = ni - 1, nj - 1, nk - 1
    walls = [random(1, cj, ck) for _ in range(2)]
    walls += [random(ci, 1, ck) for _ in range(2)]
    walls += [random(ci, cj, 1) for _ in range(2)]
    faces = ((3, ni, cj, ck), (3, ci, nj, ck), (3, ci, cj, nk))
    return {
        "cons": random(*shape, 5, low=0.5),
        "P": random(*shape, low=1.0),
        "P_offset": 1.2,
        "r": random(*shape, low=1.0),
        "Omega": 0.3,
        "dA": [random(*face, low=-0.5) for face in faces],
        "F_body": random(ci, cj, ck, 5, low=-0.5),
        "walls": walls,
    }


SHAPES = [
    (2, 2, 2),
    (2, 9, 9),
    (9, 2, 9),
    (9, 9, 2),
    (3, 4, 5),
    (10, 17, 9),
    (65, 9, 9),
    (66, 9, 33),
    (74, 33, 12),
    (130, 41, 17),
]


@pytest.mark.parametrize("sf", [0.0, 1.0])
@pytest.mark.parametrize("cusped", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_residual(shape, cusped, sf):
    ni, nj, nk = shape
    case = _case(shape)
    cusp = (max(1, ni // 3), ni, max(1, nj // 4), nj) if cusped else (0, 0, 0, 0)

    def run():
        out = np.full((ni - 1, nj - 1, nk - 1, 5), np.nan, "f4", order="F")
        sums = np.full(
            tuple((n - 1) // 2 for n in shape) + (5,), np.nan, "f4", order="F"
        )
        with_sums = all(n % 2 for n in shape)
        _march.residual(
            **case, cusp=cusp, sf=sf, out=out, sums=sums if with_sums else None
        )
        return (out, sums) if with_sums else (out,)

    out, *sums = _threads(run)
    want = _residual(case, cusp, sf)
    _close(out, want)
    if sums:
        _close(sums[0], _sum_blocks(want))


# ---- The march


def _coarse_change(q, dt, vol, n_levels, scale, conf, lag, start_lag, rf_lag):
    """Change of each cell from all coarse levels, and what the lagged correction keeps."""
    s = _sum_blocks(q)
    kept = None
    if lag is not None:
        # The correction follows A - s, and starts from none
        realised, kept = (a.astype("f8") for a in lag)
        if start_lag:
            kept = -s
        else:
            correction = rf_lag * realised + kept
            kept = (1.0 - rf_lag) * correction - rf_lag * s
            s = s + correction
    volumes, rates = vol.astype("f8"), vol.astype("f8") / dt
    total = 0.0
    for level in range(1, n_levels + 1):
        volumes, rates = _sum_blocks(volumes), _sum_blocks(rates)
        s = s if level == 1 else _sum_blocks(s)
        gain = scale * conf["fac"] / 4**level / conf["expon"] ** (level - 1)
        change = gain * (volumes / rates)[..., None] * _smooth(s, conf["sf"])
        for _ in range(level):
            change = _repeat(change)
        total = total + change
    return total, kept


MARCHES = [
    ((2, 5, 9), 0),
    ((12, 7, 10), 0),
    ((74, 33, 12), 0),
    ((3, 3, 3), 1),
    ((9, 9, 9), 3),
    ((17, 9, 25), 3),
    ((33, 133, 9), 2),
    ((73, 41, 25), 3),
    ((139, 27, 19), 1),
]
# Smoothing and lagged correction, which are of the multigrid
SETTINGS = [(0.0, None), (1.0, None), (1.0, "start"), (0.7, "on")]


@pytest.mark.parametrize("dampin", [0.0, 2.0])
@pytest.mark.parametrize("scree", [False, True])
@pytest.mark.parametrize(
    "shape, n_levels, sf, lag",
    [(*m, *s) for m in MARCHES for s in SETTINGS if m[1] or s == SETTINGS[0]],
)
def test_march(shape, n_levels, scree, dampin, sf, lag):
    random = _random(1)
    cells = tuple(n - 1 for n in shape)
    first = tuple(n // 2 for n in cells) + (5,)
    residual, before = random(*cells, 5, low=-0.5), random(*cells, 5, low=-0.5)
    dt, vol = random(*cells, low=0.1), random(*cells, low=0.1)
    base, rfac = random(*shape, 5, low=1.0), 0.5 * random(5)
    lagged = random(*first, low=-0.5), random(*first, low=-0.5)
    scale, conf = 0.7, {"fac": 0.3, "expon": 1.4, "sf": sf}
    start = lag == "start"

    r = residual.astype("f8")
    q = 2.0 * r - before if scree else r
    change, coarse_change = scale * dt[..., None].astype("f8") * q, 0.0
    if n_levels:
        coarse_change, kept = _coarse_change(
            q, dt, vol, n_levels, scale, conf, lagged if lag else None, start, 0.4
        )
        change = change + coarse_change
    want = {}
    if dampin:
        size = np.abs(change)
        want["rfac"] = np.prod(cells) * scale / (dampin * size.sum((0, 1, 2)))
        change = change / (1.0 + (size * rfac / scale).max(axis=-1, keepdims=True))
    want["cons"] = base + _to_nodes(change)
    if lag:
        want["kept"], want["state"] = kept, base + _to_nodes(coarse_change)

    def run(summed=False):
        cons, limiter, history = base.copy("F"), rfac.copy(), before.copy("F")
        got, kwargs = {}, {}
        if n_levels:
            buffer = np.full(_march.coarse_len(shape, 3), np.nan, "f4")
            coarse = kwargs["coarse"] = _march.Coarse(buffer, shape, n_levels)
            _march.coarse_dt(coarse, dt, vol)
            if summed:
                coarse.sums[...] = _sum_blocks(residual.astype("f8"))
                coarse.sums_before[...] = _sum_blocks(before.astype("f8"))
        if lag:
            keep = lagged[1].copy("F")
            # In a stage the state is written over the base, in a step to its own place
            state = np.full_like(base, np.nan) if scree else base.copy("F")
            kwargs.update(
                lag=(lagged[0], keep), rf_lag=0.4, start_lag=start, state_lag=state
            )
            got.update(kept=keep, state=state)
        origin = cons if scree else kwargs.get("state_lag", base)
        _march.march(
            cons,
            origin,
            residual,
            dt,
            scale,
            limiter,
            dampin,
            history=history if scree else None,
            summed=summed,
            summed_before=summed,
            **kwargs,
            **conf,
        )
        if scree:
            np.testing.assert_array_equal(history, residual)
            if n_levels:
                _close(coarse.sums_before, _sum_blocks(r))
        if dampin:
            got["rfac"] = limiter
        got["cons"] = cons
        return [got[key] for key in want]

    for got in (_threads(run), run(summed=True)):
        for value, wanted in zip(got, want.values(), strict=True):
            _close(value, wanted)


# ---- The lagged correction


def _to_cells(x):
    """Means over the nodes of each cell, those on a side of the block counted double."""
    for axis in range(3):
        n = x.shape[axis]
        w = np.full(n, 0.5)
        w[[0, -1]] = 1.0
        along = np.moveaxis(x, axis, -1)
        along = (w[:-1] * along[..., :-1] + w[1:] * along[..., 1:]) / (w[:-1] + w[1:])
        x = np.moveaxis(along, -1, axis)
    return x


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize(
    "shape", [(3, 3, 3), (5, 3, 9), (9, 9, 9), (33, 17, 9), (73, 41, 25)]
)
def test_capture(shape, copy):
    random = _random(2)
    cons, start = random(*shape, 5), random(*shape, 5)
    dt = random(*(n - 1 for n in shape), low=0.1)
    change = (cons.astype("f8") - start) / (0.7 * _to_nodes(dt.astype("f8")))[..., None]
    want = _sum_blocks(_to_cells(change))

    def run():
        state = start.copy("F")
        out = np.full(want.shape, np.nan, "f4", order="F")
        _march.capture(cons, state, dt, 0.7, out, copy)
        np.testing.assert_array_equal(state, cons if copy else start)
        return (out,)

    _close(_threads(run)[0], want)


# ---- The smoothing of the flow


def _smoothed(x, sf4, s2):
    """`x` smoothed with second-order factors s2 at each node, one for each direction."""
    out = x.astype("f8")
    for axis in range(3):
        n = x.shape[axis]
        D = np.diff(np.eye(n), 2, axis=0)  # Second difference, where it fits
        second = np.zeros((n, n))
        second[1:-1] = 0.5 * D
        second[[0, -1]] = -D[[0, -1]]
        along = np.moveaxis(x.astype("f8"), axis, -1)
        a = np.moveaxis(np.broadcast_to(s2[axis], x.shape[:3]), axis, -1)[..., None, :]
        change = a * (along @ second.T)
        change -= np.maximum(sf4 - a, 0.0) / 6.0 * (along @ (D.T @ D).T)
        out += np.moveaxis(change, -1, axis)
    return out


def _sensor(q, axis):
    q = np.moveaxis(q.astype("f8"), axis, -1)
    before, at, after = q[..., :-2], q[..., 1:-1], q[..., 2:]
    s = np.abs(before - 2.0 * at + after) / (before + 2.0 * at + after)
    # A node at an end takes that of the one next to it
    return np.moveaxis(np.concatenate([s[..., :1], s, s[..., -1:]], axis=-1), -1, axis)


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("n_component", [1, 5])
@pytest.mark.parametrize(
    "shape",
    [(5, 5, 5), (5, 9, 7), (6, 5, 12), (17, 40, 9), (40, 17, 33), (131, 70, 21)],
)
def test_smooth(shape, n_component, adaptive):
    random = _random(3)
    x = random(*shape, n_component, low=-0.3)
    P, T = random(*shape, low=0.5), random(*shape, low=0.5)
    if adaptive:
        kwargs = {"sf4": 0.05, "sf2": 0.8, "sf2_T": 0.4, "sf2_max": 0.1, "P": P, "T": T}
        s2 = [np.maximum(0.8 * _sensor(P, d), 0.4 * _sensor(T, d)) for d in range(3)]
        s2 = [np.minimum(s, 0.1) for s in s2]
        assert (s2[0] == 0.1).any() and (s2[0] < 0.05).any()
        want = _smoothed(x, 0.05, s2)
    else:
        kwargs = {"sf4": 0.05, "sf2": 0.02}
        # Constant factors do not take from one another
        want = _smoothed(x, 0.07, [np.float64(0.02)] * 3)

    def run():
        out = x.copy("F")
        _march.smooth(out, **kwargs)
        return (out,)

    _close(_threads(run)[0], want, 1e-6)


def test_smooth_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="5 nodes"):
        _march.smooth(np.ones((5, 4, 5, 1), "f4", order="F"), 0.1, 0.1)
    x = np.ones((5, 5, 5, 1), "f4", order="F")
    with pytest.raises(ValueError, match="neither"):
        _march.smooth(x, 0.1, 0.1, P=x[..., 0])


# ---- What is handed to the C


def test_arrays_are_checked():
    case = _case((5, 5, 5))
    out = np.zeros((4, 4, 4, 5), "f4", order="F")
    call = {"cusp": (0, 0, 0, 0), "sf": 0.0}
    with pytest.raises(ValueError, match="shape"):
        _march.residual(**case, **call, out=np.empty((3, 4, 4, 5), "f4", order="F"))
    with pytest.raises(TypeError, match="single precision"):
        _march.residual(**case, **call, out=out.astype("f8"))
    with pytest.raises(TypeError, match="Fortran order"):
        _march.residual(**case, **call, out=np.ascontiguousarray(out))
    with pytest.raises(ValueError, match="scratch"):
        _march.residual(**case, **call, out=out, scratch=np.empty(3, "f4"))
    coarse = _march.Coarse(
        np.zeros(_march.coarse_len((5, 5, 5), 1), "f4"), (5, 5, 5), 1
    )
    dt = np.ones((4, 4, 4), "f4", order="F")
    with pytest.raises(ValueError, match="scratch"):
        _march.coarse_dt(coarse, dt, dt, np.empty(3, "f4"))
