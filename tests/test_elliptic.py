"""Tests for the elliptic grid generation kernels.

Module tested: ember.elliptic

Test cases:
- Winslow sweeps match the same steps written out in numpy: on a ring of
  cells round a circle, its wall nodes sliding round it, with singular,
  sliding and corner-patch rows besides; and on random stencils with pitch
  shifts
- Winslow sweeps raise on a coordinate that is NaN or infinite, as given
  or made so by the sweeps
- Floors of zero on the lines out from the wall change nothing, and floors
  above every cell hold each cell of those lines at least as long; ceilings
  above every cell change nothing, ceilings below every cell hold each cell
  of those lines no longer, and both together hold each cell between them
- Settling sweeps that neither space nor even are the sweeps with the wall
  held; their spacing of the wall matches the least squares it solves, written
  out, spreads the nodes as wanted when that pull is strong, and puts them on
  the feet of the perpendiculars when it is nothing; and five lines out of a
  point are taken to even angles and lengths, the nodes further out less
- The polish cost and its gradient match the same terms written out in
  numpy, on a perturbed grid with a folded cell and pitch shifts, and the
  gradient matches finite differences of the cost
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ember.elliptic import polish_cost, settle_sweeps, winslow_sweeps


#
# WINSLOW SWEEPS
#


def nearest_on_line(line, s_line, p):
    """Arc length of the point on a closed line (n, 2) nearest `p`, by brute
    force over its samples and then the segment either side."""
    m = len(line) - 1
    k = int(np.argmin(np.sum((line[:m] - p) ** 2, axis=1)))
    best, s = np.inf, s_line[k]
    for ka in (k - 1, k):
        kb = ka + 1
        if ka < 0:
            ka, kb = m - 1, m
        a, b = line[ka], line[kb]
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        d = np.sum((a + t * (b - a) - p) ** 2)
        if d < best:
            best, s = d, s_line[ka] + t * (s_line[kb] - s_line[ka])
    return s


def reference_sweeps(X, g, s, pitch, irregular, slide, corner, wall, n_sweep):
    """The sweeps written out in numpy, independently of the kernel."""
    X = np.array(X, dtype=np.float64)
    nodes_i, ptr_i, col_i, w_i, c_i = irregular
    nodes_s, ptr_s, col_s, w_s, c_s = slide
    cp_node, cp_corner, cp_dy, cp_f = corner
    wn0, wn1, dy0, dy1, line, s_line, floor, _, _ = wall
    S = s_line[-1]
    n_w = len(wn0)
    for _ in range(n_sweep):
        V = X[g].copy()
        V[..., 1] += s * pitch
        E, NE, N, NW, W, SW, So, SE = (V[:, k] for k in range(1, 9))
        r_xi, r_eta = 0.5 * (E - W), 0.5 * (N - So)
        a = np.sum(r_eta**2, axis=-1)[:, None]
        b = np.sum(r_xi * r_eta, axis=-1)[:, None]
        c = np.sum(r_xi**2, axis=-1)[:, None]
        new = (a * (E + W) + c * (N + So) - 0.5 * b * (NE - SE + SW - NW)) / (
            2 * (a + c)
        )
        irr = np.array(
            [
                w_i[ptr_i[n] : ptr_i[n + 1]] @ X[col_i[ptr_i[n] : ptr_i[n + 1]]]
                for n in range(len(nodes_i))
            ]
        ).reshape(-1, 2)
        irr[:, 1] += c_i
        X[g[:, 0]] = new
        X[nodes_i] = irr
        ys = np.array(
            [
                w_s[ptr_s[n] : ptr_s[n + 1]] @ X[col_s[ptr_s[n] : ptr_s[n + 1]], 1]
                for n in range(len(nodes_s))
            ]
        )
        X[nodes_s, 1] = ys + c_s
        xc = X[cp_corner].copy()
        xc[:, 1] += cp_dy
        X[cp_node] = xc + (X[cp_node] - xc) * np.asarray(cp_f)[:, None]
        if n_w:
            p0 = X[wn0] + np.stack((np.zeros(n_w), dy0), axis=1)
            p1 = X[wn1] + np.stack((np.zeros(n_w), dy1), axis=1)
            s0 = np.array([nearest_on_line(line, s_line, p) for p in p0])
            s1 = np.array([nearest_on_line(line, s_line, p) for p in p1])
            half = n_w // 2
            for q in (s0, s1):
                q[:half] = np.where(q[:half] > 0.75 * S, q[:half] - S, q[:half])
                q[half:] = np.where(q[half:] < 0.25 * S, q[half:] + S, q[half:])
                q[-1] = q[0] + S
            before = np.concatenate(([s0[-2] - S], s0[:-1]))
            after = np.concatenate((s0[1:], [s0[1] + S]))
            s_new = np.clip(s1, 0.5 * (before + s0), 0.5 * (s0 + after))
            s_new = np.maximum.accumulate(s_new - floor) + floor
            s_new[-1] = s_new[0] + S
            s_new = np.minimum.accumulate((s_new - floor)[::-1])[::-1] + floor
            sm = np.mod(s_new, S)
            foot = np.stack([np.interp(sm, s_line, line[:, d]) for d in (0, 1)], axis=1)
            foot[:, 1] -= dy0
            X[wn0] = foot
    return X


def ring_case(ni=24, nk=5, n_extra=30, seed=1):
    """A ring of cells round the unit circle, its wall sliding round it, and
    extra nodes with singular, sliding and corner-patch rows."""
    rng = np.random.default_rng(seed)
    theta = 2 * np.pi * np.arange(ni) / ni
    radius = 1.0 + 0.15 * np.arange(nk) ** 1.2
    # Off the circle a little, and skewed, for the sweeps to have work to do.
    th = theta[:, None] + 0.04 * rng.standard_normal((ni, nk)) * (np.arange(nk) > 0)
    rr = radius[None, :] + 0.02 * rng.standard_normal((ni, nk)) * (np.arange(nk) > 0)
    ring = np.stack((rr * np.cos(th), rr * np.sin(th)), axis=-1).reshape(-1, 2)
    num = np.arange(ni * nk).reshape(ni, nk)
    extra = rng.uniform(-3, 3, (n_extra, 2))
    X = np.concatenate((ring, extra))
    x0 = ni * nk

    offsets = [
        (0, 0),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ]
    g = np.array(
        [
            [num[(i + di) % ni, k + dk] for di, dk in offsets]
            for i in range(ni)
            for k in range(1, nk - 1)
        ]
    )
    s = np.zeros_like(g)

    def rows(nodes, width):
        ptr = np.arange(len(nodes) + 1) * width
        col = rng.integers(0, len(X), len(nodes) * width)
        w = rng.uniform(0.1, 0.4, len(nodes) * width)
        return nodes, ptr, col, w, rng.uniform(-0.1, 0.1, len(nodes))

    irregular = rows(x0 + np.arange(0, 5), 5)
    slide = rows(x0 + np.arange(5, 10), 3)
    corner = (
        x0 + np.arange(10, 20),
        x0 + np.arange(20, 30),
        rng.uniform(-0.2, 0.2, 10),
        rng.uniform(0.6, 1.0, 10),
    )

    # The wall: the circle, finely sampled, from angle zero round once.
    t = np.linspace(0.0, 2 * np.pi, 4001)
    line = np.stack((np.cos(t), np.sin(t)), axis=1)
    line[-1] = line[0]
    s_line = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    )
    wn0 = np.append(num[:, 0], num[0, 0])
    wn1 = np.append(num[:, 1], num[0, 1])
    s_built = np.append(theta, 2 * np.pi)
    floor = np.concatenate(([0.0], np.cumsum(0.1 * np.diff(s_built))))
    seg = [np.argmin(np.sum((line[:-1] - X[n]) ** 2, axis=1)) for n in wn0]
    seg_out = [np.argmin(np.sum((line[:-1] - X[n]) ** 2, axis=1)) for n in wn1]
    zero = np.zeros(len(wn0))
    wall = (wn0, wn1, zero, zero, line, s_line, floor, seg, seg_out)
    return X, g, s, irregular, slide, corner, wall


@pytest.mark.parametrize("n_sweep", [1, 5])
def test_sweeps_match_reference_on_a_ring(n_sweep):
    X, g, s, irregular, slide, corner, wall = ring_case()
    out, _, _ = winslow_sweeps(X, g, s, 0.0, irregular, slide, corner, wall, n_sweep)
    ref = reference_sweeps(X, g, s, 0.0, irregular, slide, corner, wall, n_sweep)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_sweeps_match_reference_on_random_stencils_with_pitch():
    rng = np.random.default_rng(2)
    n_node, n_reg, pitch = 200, 150, 0.7
    X = rng.standard_normal((n_node, 2))
    g = rng.integers(0, n_node, (n_reg, 9))
    g[:, 0] = rng.permutation(n_node)[:n_reg]
    s = rng.integers(-1, 2, (n_reg, 9))
    s[:, 0] = 0
    none = (
        np.zeros(0, int),
        np.zeros(1, int),
        np.zeros(0, int),
        np.zeros(0),
        np.zeros(0),
    )
    no_corner = (np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0))
    no_wall = (
        np.zeros(0, int),
        np.zeros(0, int),
        np.zeros(0),
        np.zeros(0),
        np.zeros((2, 2)),
        np.zeros(2),
        np.zeros(0),
        np.zeros(0, int),
        np.zeros(0, int),
    )
    out, _, _ = winslow_sweeps(X, g, s, pitch, none, none, no_corner, no_wall, 1)
    ref = reference_sweeps(X, g, s, pitch, none, none, no_corner, no_wall, 1)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def ring_lines(ni=24, nk=5):
    """The ring's lines off the wall beyond the first, k = 2 to nk - 2, as
    the wall nodes are, the first again at the end, and no shift."""
    num = np.arange(ni * nk).reshape(ni, nk)
    nodes = np.concatenate((num[:, 2 : nk - 1], num[:1, 2 : nk - 1]))
    return nodes, np.zeros(nodes.shape)


def test_sweeps_unchanged_by_lines_of_no_weight():
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, dy = ring_lines()
    args = (X, g, s, 0.0, irregular, slide, corner, wall, 3)
    out, _, _ = winslow_sweeps(*args, orth=1.0)
    lines = (nodes, dy, np.zeros(nodes.shape[1]))
    out_lines, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines)
    np.testing.assert_array_equal(out_lines, out)


def test_sweeps_square_lines_to_the_wall():
    # Drawn the whole way, the first line out and the next lie on the
    # circle's normal through each wall node, its radius, at their distances
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, dy = ring_lines()
    wn0, wn1 = wall[0], wall[1]
    lines = (nodes[:, :1], dy[:, :1], np.ones(1))
    out, _, _ = winslow_sweeps(
        X, g, s, 0.0, irregular, slide, corner, wall, 2, orth=1.0, orth_lines=lines
    )
    radial = out[wn0[:-1]] / np.linalg.norm(out[wn0[:-1]], axis=1)[:, None]
    for n in (wn1[:-1], nodes[:-1, 0]):
        d = out[n] - out[wn0[:-1]]
        cross = radial[:, 0] * d[:, 1] - radial[:, 1] * d[:, 0]
        np.testing.assert_allclose(cross / np.linalg.norm(d, axis=1), 0.0, atol=1e-3)
        assert np.all(np.sum(radial * d, axis=1) > 0.0)


def test_sweeps_refuse_node_numbers_out_of_range():
    X, g, s, irregular, slide, corner, wall = ring_case()
    g = g.copy()
    g[0, 1] = len(X)
    with pytest.raises(ValueError):
        winslow_sweeps(X, g, s, 0.0, irregular, slide, corner, wall, 1)


NO_NODES = np.zeros(0, int)
NO_ROWS = (NO_NODES, np.zeros(1, int), NO_NODES, np.zeros(0), np.zeros(0))
NO_CORNER = (NO_NODES, NO_NODES, np.zeros(0), np.zeros(0))


def test_settling_sweeps_with_nothing_to_settle_are_sweeps_of_a_held_wall():
    X, g, s, irregular, slide, corner, wall = ring_case()
    out, _, _ = settle_sweeps(
        X, g, s, 0.0, irregular, slide, corner, (*wall[:6], *wall[7:]), 10, relax=0.8
    )
    ref, _, _ = winslow_sweeps(
        X, g, s, 0.0, irregular, slide, corner, wall, 10, slide_wall=0.0, relax=0.8
    )
    # Not to the last bit: the two are compiled with different options
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def _wanted(s_line):
    """Cells wanted round the circle, four times as many to a length at angle
    zero as opposite it, adding up to the ring's 24."""
    s = np.linspace(0.0, s_line[-1], 2001)
    density = 1.0 + 0.6 * np.cos(2 * np.pi * s / s[-1])
    c = np.concatenate(([0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))))
    return s, 24.0 * c / c[-1]


@pytest.mark.parametrize("w_edge, w_mid", [(0.0, 0.0), (2.0, 0.1), (1e8, 1e8)])
def test_settling_sweeps_space_the_wall(w_edge, w_mid):
    X, g, s, irregular, slide, corner, wall = ring_case()
    wn0, wn1, _, _, line, s_line, _, seg, seg_out = wall
    tab, c_tab = _wanted(s_line)
    n, S = len(wn0) - 1, s_line[-1]
    width, s_edge = 0.1 * S, 0.5 * S
    args = (X, g, s, 0.0, irregular, slide, corner)
    held = (*wall[:6], seg, seg_out)
    out, _, _ = settle_sweeps(
        *args, held, 1, spacing=(tab, c_tab, w_edge, w_mid, width, s_edge)
    )

    # The same sweep with the wall held, and the least squares written out
    Y, _, _ = settle_sweeps(*args, held, 1)

    def arcs(nodes):
        a = np.array([nearest_on_line(line, s_line, p) for p in Y[nodes].astype(float)])
        return a

    s0, foot = arcs(wn0[:-1]), arcs(wn1[:-1])
    s0 = np.unwrap(s0, period=S)
    foot = s0 + (foot - s0 + 0.5 * S) % S - 0.5 * S
    mid = 0.5 * (s0 + np.append(s0[1:], s0[0] + S))
    near = np.min(
        [np.abs((mid - e + 0.5 * S) % S - 0.5 * S) for e in (0.0, s_edge)], axis=0
    )
    w = w_mid + (w_edge - w_mid) * np.exp(-((near / width) ** 2))
    turns = np.floor(foot / S)
    c_foot = np.interp(foot - turns * S, tab, c_tab) + turns * 24.0
    even = 24.0 * np.arange(n) / n
    D = np.roll(np.eye(n), -1, axis=0) - np.eye(n)
    d = np.linalg.solve(np.eye(n) + D.T @ (w[:, None] * D), c_foot - even)
    c = (even + d) % 24.0
    want = np.interp(c, c_tab, tab)
    got = np.arctan2(out[wn0[:-1], 1], out[wn0[:-1], 0]) % (2 * np.pi)
    off = (got - 2 * np.pi * want / S + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(off, 0.0, atol=2e-5)

    np.testing.assert_allclose(np.hypot(*out[wn0].T), 1.0, atol=1e-5)
    gaps = np.interp(np.unwrap(got) / (2 * np.pi) * S % S, tab, c_tab)
    if w_edge > 1e6:
        np.testing.assert_allclose((np.diff(gaps) + 12) % 24 - 12, 1.0, atol=1e-3)


@pytest.mark.parametrize("total", [0, 3])
@pytest.mark.parametrize("within", [0.0, 0.5])
def test_settling_sweeps_draw_facing_wall_nodes_level(total, within):
    """The far side of the circle from where its line starts the leading edge, so
    that places as far from it either way are level, with room for share `within`
    of the pairs."""
    X, g, s, irregular, slide, corner, wall = ring_case()
    wn0, wn1, _, _, line, s_line, _, seg, seg_out = wall
    tab, c_tab = _wanted(s_line)
    n, S = len(wn0) - 1, s_line[-1]
    # Nodes of the even ring `total` apart are level with it turned by half that
    tab_level = tab - 0.5 * S - 0.5 * total * S / n
    w_pair, w = 2.0, 0.5
    args = (X, g, s, 0.0, irregular, slide, corner, (*wall[:6], seg, seg_out), 1)
    spacing = (tab, c_tab, w, w, 1.0, 0.0)
    Y, _, _ = settle_sweeps(*args)

    def arcs(nodes):
        return np.array(
            [nearest_on_line(line, s_line, p) for p in Y[nodes].astype(float)]
        )

    def cells(a):
        turns = np.floor(a / S)
        return np.interp(a - turns * S, tab, c_tab) + turns * 24.0

    s0 = np.unwrap(arcs(wn0[:-1]), period=S)
    foot = s0 + (arcs(wn1[:-1]) - s0 + 0.5 * S) % S - 0.5 * S
    other = (total - np.arange(n)) % n
    level = s0 - 0.5 * S - 0.5 * total * S / n
    apart = (level + level[other] + 0.5 * S) % S - 0.5 * S
    # None at all if for none: a pair on the edge of it could fall either way
    room = np.quantile(np.abs(apart), within) if within else 0.0
    rest = np.sign(apart) * np.maximum(np.abs(apart) - room, 0.0)
    assert 4 < np.count_nonzero(rest) < (n if within else n + 1)
    pairs = (total, tab_level, np.full(len(tab), room), w_pair)
    out, _, _ = settle_sweeps(*args, spacing=spacing, pairs=pairs)

    pull = w_pair * (rest != 0.0)
    even = 24.0 * np.arange(n) / n
    D = np.roll(np.eye(n), -1, axis=0) - np.eye(n)
    d = np.linalg.solve(
        np.eye(n) + np.diag(pull) + w * D.T @ D,
        cells(foot) - even + pull * (cells(s0 - 0.5 * rest) - even),
    )
    want = np.interp((even + d) % 24.0, c_tab, tab)
    got = np.arctan2(out[wn0[:-1], 1], out[wn0[:-1], 0]) % (2 * np.pi)
    off = (got - 2 * np.pi * want / S + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(off, 0.0, atol=2e-5)


@pytest.mark.parametrize("wrong", ["not spaced", "too short", "falling"])
def test_settling_sweeps_refuse_pairs_they_cannot_draw_level(wrong):
    X, g, s, irregular, slide, corner, wall = ring_case()
    tab, c_tab = _wanted(wall[5])
    spacing, level = (tab, c_tab, 1.0, 1.0, 1.0, 0.0), tab - tab.mean()
    if wrong == "not spaced":
        spacing = None
    elif wrong == "too short":
        level = level[1:]
    else:
        level = -level
    with pytest.raises(ValueError, match="paired|Levels"):
        settle_sweeps(
            *(X, g, s, 0.0, irregular, slide, corner, (*wall[:6], *wall[7:]), 1),
            spacing=spacing,
            pairs=(0, level, np.zeros(len(tab)), 1.0),
        )


@pytest.mark.parametrize("pitch", [0.0, 0.7])
def test_settling_sweeps_even_the_lines_round_a_point(pitch):
    """Five lines, one brought beside the point by a pitch, and five nodes
    further out between them that take half the move."""
    angle = np.radians([10.0, 60.0, 170.0, 200.0, 330.0])
    size = np.array([1.0, 1.5, 0.7, 1.2, 0.9])
    centre = np.array([0.3, -0.2])
    P = size[:, None] * np.stack((np.cos(angle), np.sin(angle)), axis=1)
    mid = 2.0 * np.exp(0.5j * (angle + np.append(angle[1:], angle[0] + 2 * np.pi)))
    X = np.concatenate(([[0.0, 0.0]], P, np.stack((mid.real, mid.imag), 1))) + centre
    dy = np.zeros(10)
    dy[2] = pitch
    X[3, 1] -= pitch
    pair = [(i, i) for i in range(5)] + [(i, (i + 1) % 5) for i in range(5)]
    stars = (
        [0, 10],
        [0],
        [np.arange(1, 6)],
        [dy[:5]],
        np.arange(1, 11),
        dy,
        pair,
        np.repeat([0.0, 0.5], 5),
        np.repeat([1.0, 0.5], 5),
        1.0,
        1.0,
    )
    # One regular node far off, in the middle of a square its sweep leaves it in
    square = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1)]
    square = np.array([*square, (1, -1)], dtype=float) + 5.0
    X = np.concatenate((X, square))
    g = 11 + np.arange(9)[None]
    shift = np.zeros_like(g)
    line = np.array([[9.0, 9.0], [10.0, 9.0], [10.0, 10.0], [9.0, 9.0]])
    s_line = np.array([0.0, 1.0, 2.0, 2.0 + np.sqrt(2.0)])
    # A wall of one node, the square's last, which is put on it
    ring, seg = np.full(2, len(X) - 1), np.zeros(2, int)
    wall = (ring, ring, np.zeros(2), np.zeros(2), line, s_line, seg, seg)
    out, _, _ = settle_sweeps(
        X, g, shift, pitch, NO_ROWS, NO_ROWS, NO_CORNER, wall, 1, stars=stars
    )
    d = out[1:6].astype(float) - out[0]
    d[:, 1] += dy[:5]
    got = np.sort(np.degrees(np.arctan2(d[:, 1], d[:, 0])))
    np.testing.assert_allclose(np.diff(got), 72.0, atol=1e-3)
    np.testing.assert_allclose(np.hypot(*d.T), np.exp(np.log(size).mean()), rtol=1e-5)
    # The node half way between the first two lines by half their mean move
    turn = np.radians(72.0 * np.arange(5)) - angle
    turn -= np.angle(np.exp(1j * turn).mean())
    turn = np.angle(np.exp(1j * turn))
    grow = np.log(size).mean() - np.log(size)
    z = mid[0] * np.exp(0.5 * (grow[:2].mean() + 1j * turn[:2].mean()))
    np.testing.assert_allclose(out[6] - out[0], [z.real, z.imag], atol=1e-5)


def test_settling_sweeps_find_the_wall_from_anywhere():
    """Started from samples on the far side of the wall, the same places."""
    X, g, s, irregular, slide, corner, wall = ring_case()
    tab, c_tab = _wanted(wall[5])
    spacing = (tab, c_tab, 1.0, 1.0, 1.0, 0.0)
    out = []
    for far in (0, 2000):
        seg = [(np.asarray(k) + far) % 4000 for k in wall[7:]]
        out.append(
            settle_sweeps(
                *(X, g, s, 0.0, irregular, slide, corner),
                (*wall[:6], *seg),
                5,
                spacing=spacing,
            )[0]
        )
    np.testing.assert_allclose(out[0], out[1], atol=1e-5)


def _lines_out(wall, ni=24, nk=5, n_out=4, n_cell=12, pull=0.3):
    """The ring's lines out to its last node but one, and that beyond: two, the
    second a quarter turn on in `y` alone, with a wall cell that changes round
    the wall."""
    num = np.arange(ni * nk).reshape(ni, nk)
    dy = np.zeros((ni, n_out))
    dy[5:9] = 0.4
    beyond = np.stack((num[:, n_out], np.roll(num[:, n_out], 1)), axis=1)
    dy_beyond = np.full((ni, 2), 0.1)
    d = 0.01 + 0.005 * np.sin(np.linspace(0.0, 2 * np.pi, len(wall[4]) - 1))
    return num[:, :n_out], dy, beyond, dy_beyond, d, n_cell, pull


def test_settling_sweeps_stretch_the_lines_out_from_the_wall():
    X, g, s, irregular, slide, corner, wall = ring_case()
    args = (X, g, s, 0.0, irregular, slide, corner, (*wall[:6], *wall[7:]), 1)
    nodes, dy, beyond, dy_beyond, d, n_cell, pull = lines = _lines_out(wall)
    out, _, _ = settle_sweeps(*args, lines=lines)

    # The same sweep without, and the stretch written out
    Y = settle_sweeps(*args)[0].astype(float)
    P, Q = Y[nodes], Y[beyond]
    P[..., 1] += dy
    Q[..., 1] += dy_beyond
    d = d[np.asarray(wall[7])[:-1]]
    length = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(axis=1)
    h = 0.5 * np.linalg.norm(Q - P[:, -1:], axis=-1).mean(axis=1)
    rate = (h / d) ** (1.0 / n_cell)
    want = np.log((h - d) / (rate - 1.0) / length)
    w = np.exp(-0.5 * np.arange(-4, 5) ** 2.0)
    want = sum(wk * np.roll(want, -k) for k, wk in zip(range(-4, 5), w / w.sum()))
    grown = np.exp(np.clip(pull * want, -0.2, 0.2))
    assert np.ptp(grown) > 0.01
    P = P[:, :1] + grown[:, None, None] * (P - P[:, :1])
    P[..., 1] -= dy
    # The wall nodes stay, and only nodes of the lines move
    Y[nodes[:, 1:]] = P[:, 1:]
    np.testing.assert_allclose(out, Y, atol=1e-6)


def test_settling_sweeps_in_one_call_are_those_in_many():
    X, g, s, irregular, slide, corner, wall = ring_case()
    tab, c_tab = _wanted(wall[5])
    how = dict(
        spacing=(tab, c_tab, 2.0, 0.1, 0.6, 3.0), every=5, lines=_lines_out(wall)
    )
    args = (g, s, 0.0, irregular, slide, corner)
    once = settle_sweeps(X, *args, (*wall[:6], *wall[7:]), 20, **how)[0]
    Y, seg = X, wall[7:]
    for _ in range(4):
        Y, *seg = settle_sweeps(Y, *args, (*wall[:6], *seg), 5, **how)
    np.testing.assert_array_equal(once, Y)


def test_settling_sweeps_on_several_threads_are_those_on_one():
    cases = [ring_case(seed=k) for k in range(8)]

    def sweep(case):
        X, g, s, irregular, slide, corner, wall = case
        args = (X, g, s, 0.0, irregular, slide, corner, (*wall[:6], *wall[7:]))
        return settle_sweeps(*args, 300, lines=_lines_out(wall))[0]

    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(sweep, cases))
    for one, case in zip(together, cases):
        np.testing.assert_array_equal(one, sweep(case))


@pytest.mark.parametrize("wrong", ["missing line", "no wall cell", "no cells"])
def test_settling_sweeps_refuse_lines_they_cannot_stretch(wrong):
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, dy, beyond, dy_beyond, d, n_cell, pull = _lines_out(wall)
    if wrong == "missing line":
        nodes, beyond = nodes[:-1], beyond[:-1]
    elif wrong == "no wall cell":
        d[7] = 0.0
    else:
        n_cell = 0
    with pytest.raises(ValueError, match="Lines to stretch"):
        settle_sweeps(
            *(X, g, s, 0.0, irregular, slide, corner, (*wall[:6], *wall[7:]), 1),
            lines=(nodes, dy, beyond, dy_beyond, d, n_cell, pull),
        )


def test_settling_sweeps_refuse_node_numbers_out_of_range():
    X, g, s, irregular, slide, corner, wall = ring_case()
    wn0 = np.array(wall[0])
    wn0[3] = len(X)
    with pytest.raises(ValueError, match="Node numbers"):
        settle_sweeps(
            X, g, s, 0.0, irregular, slide, corner, (wn0, *wall[1:6], *wall[7:]), 1
        )


#
# POLISH
#


def reference_polish_cost(X, ids, dy, la, lb, eps, power, w_size):
    """The polish cost and its gradient written out in numpy."""
    P = X[ids].copy()
    P[..., 1] += dy
    edges = [((1, 0), (3, 0)), ((1, 0), (2, 1)), ((2, 3), (2, 1)), ((2, 3), (3, 0))]
    f = 0.0
    G = np.zeros((len(ids), 4, 2))
    for (pa, ma), (pb, mb) in edges:
        ta = (P[:, pa] - P[:, ma]) / la[:, None]
        tb = (P[:, pb] - P[:, mb]) / lb[:, None]
        det = ta[:, 0] * tb[:, 1] - ta[:, 1] * tb[:, 0]
        root = np.sqrt(det**2 + eps**2)
        dreg = 0.5 * (det + root)
        dd = 0.5 * (1.0 + det / root)
        mu = (np.sum(ta**2, 1) + np.sum(tb**2, 1)) / (2.0 * dreg)
        dmu = power * mu ** (power - 1.0)
        f += np.sum(mu**power + w_size * 0.5 * (dreg + 1.0 / dreg))
        dF = (-dmu * mu / dreg + w_size * 0.5 * (1.0 - 1.0 / dreg**2)) * dd
        ga = (dmu / dreg)[:, None] * ta + dF[:, None] * np.stack(
            (tb[:, 1], -tb[:, 0]), 1
        )
        gb = (dmu / dreg)[:, None] * tb + dF[:, None] * np.stack(
            (-ta[:, 1], ta[:, 0]), 1
        )
        ga /= la[:, None]
        gb /= lb[:, None]
        G[:, pa] += ga
        G[:, ma] -= ga
        G[:, pb] += gb
        G[:, mb] -= gb
    g = np.zeros_like(X)
    np.add.at(g, ids.ravel(), G.reshape(-1, 2))
    return f, g


def polish_case(seed=3, fold=True):
    """A perturbed grid of 6 by 5 cells, with the cells round one node folded
    if `fold`, its last row of nodes stored a pitch down in y and shifted
    back up in every cell, as across a periodic boundary."""
    rng = np.random.default_rng(seed)
    ni, nk = 7, 6
    x, y = np.meshgrid(
        np.arange(ni, dtype=float), np.arange(nk, dtype=float), indexing="ij"
    )
    X = np.stack((x.ravel(), y.ravel()), 1) + 0.15 * rng.standard_normal((ni * nk, 2))
    g = np.arange(ni * nk).reshape(ni, nk)
    ids = np.stack((g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]), -1).reshape(-1, 4)
    if fold:
        X[g[3, 3]] = X[g[4, 4]] + 0.3
    pitch = 2.5
    top = g[:, -1].ravel()
    X[top, 1] -= pitch
    dy = np.where(np.isin(ids, top), pitch, 0.0)
    la = 1.0 + 0.2 * rng.random(len(ids))
    lb = 1.0 + 0.2 * rng.random(len(ids))
    return X, ids, dy, la, lb


@pytest.mark.parametrize("power", [1.0, 4.0])
def test_polish_cost_matches_reference(power):
    X, ids, dy, la, lb = polish_case()
    f, g = polish_cost(X, ids, dy, la, lb, 1e-3, power, 0.7)
    f_ref, g_ref = reference_polish_cost(X, ids, dy, la, lb, 1e-3, power, 0.7)
    # The folded corners' regularised Jacobians are tiny, so their terms run
    # to 1e30 and rounding differs in the tenth figure.
    assert np.isclose(f, f_ref, rtol=1e-8)
    np.testing.assert_allclose(g, g_ref, rtol=1e-7, atol=1e-8 * np.abs(g_ref).max())


def test_polish_cost_gradient_is_the_cost_s():
    X, ids, dy, la, lb = polish_case(fold=False)
    f, g = polish_cost(X, ids, dy, la, lb, 1e-3, 4.0, 0.7)
    h = 1e-6
    rng = np.random.default_rng(0)
    for n in rng.choice(len(X), 6, replace=False):
        for c in range(2):
            Xp, Xm = X.copy(), X.copy()
            Xp[n, c] += h
            Xm[n, c] -= h
            fd = (
                polish_cost(Xp, ids, dy, la, lb, 1e-3, 4.0, 0.7)[0]
                - polish_cost(Xm, ids, dy, la, lb, 1e-3, 4.0, 0.7)[0]
            ) / (2 * h)
            assert np.isclose(g[n, c], fd, rtol=1e-5, atol=1e-6 * abs(f))


def test_polish_cost_refuses_node_numbers_out_of_range():
    X, ids, dy, la, lb = polish_case()
    ids = ids.copy()
    ids[0, 0] = len(X)
    with pytest.raises(ValueError):
        polish_cost(X, ids, dy, la, lb, 1e-3)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_sweeps_raise_on_a_coordinate_not_finite(bad):
    # On the node outside a wall node, whose nearest point on the wall line
    # the sweeps step to: a NaN there once stepped it forever
    X, g, s, irregular, slide, corner, wall = ring_case()
    X = X.copy()
    X[wall[1][0], 0] = bad
    with pytest.raises(FloatingPointError, match="as given"):
        winslow_sweeps(X, g, s, 0.0, irregular, slide, corner, wall, 3, orth=1.0)


def test_sweeps_raise_on_a_coordinate_made_not_finite():
    # A singular point weighted to infinity makes one in the first sweep
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, ptr, col, w, c = irregular
    irregular = (nodes, ptr, col, np.full_like(w, 1e30), c)
    with pytest.raises(FloatingPointError, match="after the sweeps"):
        winslow_sweeps(X, g, s, 0.0, irregular, slide, corner, wall, 3, orth=1.0)


def test_sweeps_unchanged_by_floors_of_zero():
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, dy = ring_lines()
    lines = (nodes, dy, np.zeros(nodes.shape[1]))
    args = (X, g, s, 0.0, irregular, slide, corner, wall, 3)
    out, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines)
    floors = (np.zeros(len(nodes)), np.zeros(nodes.shape))
    out_floors, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines, floors=floors)
    np.testing.assert_array_equal(out_floors, out)


def test_sweeps_hold_the_lines_out_from_the_wall_to_their_floors():
    # Floors above every cell of the lines out: each cell, from the wall
    # node to the node outside it and on through the lines, ends no shorter
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, dy = ring_lines()
    wn0, wn1 = wall[0], wall[1]
    lines = (nodes, dy, np.zeros(nodes.shape[1]))
    args = (X, g, s, 0.0, irregular, slide, corner, wall, 3)
    chain = np.column_stack((wn0, wn1, nodes))[:-1]

    def cells(Y):
        return np.linalg.norm(np.diff(Y[chain], axis=1), axis=-1)

    out, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines)
    w_min = np.full(len(wn0), 0.25)
    on_min = np.full(nodes.shape, 0.3)
    floor = np.column_stack((w_min, on_min))[:-1]
    assert np.all(cells(out) < floor)

    floors = (w_min, on_min)
    out_floors, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines, floors=floors)
    assert np.all(cells(out_floors) >= floor * (1.0 - 1e-5))
    # The wall nodes stay where they slid, on the wall
    np.testing.assert_allclose(np.linalg.norm(out_floors[wn0], axis=1), 1.0, atol=1e-5)


def _ring_chain():
    """The ring case, its lines out from the wall, and a function of a grid
    returning the length of every cell along those lines."""
    X, g, s, irregular, slide, corner, wall = ring_case()
    nodes, dy = ring_lines()
    lines = (nodes, dy, np.zeros(nodes.shape[1]))
    args = (X, g, s, 0.0, irregular, slide, corner, wall, 3)
    chain = np.column_stack((wall[0], wall[1], nodes))[:-1]

    def cells(Y):
        return np.linalg.norm(np.diff(Y[chain], axis=1), axis=-1)

    return args, lines, wall, nodes, cells


def test_sweeps_unchanged_by_ceilings_above_every_cell():
    args, lines, wall, nodes, cells = _ring_chain()
    out, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines)
    big = (np.full(len(nodes), 1e30), np.full(nodes.shape, 1e30))
    out_big, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines, ceilings=big)
    np.testing.assert_array_equal(out_big, out)


def test_sweeps_hold_the_lines_out_from_the_wall_to_their_ceilings():
    # Ceilings below every cell of the lines out: each cell ends no longer
    args, lines, wall, nodes, cells = _ring_chain()
    out, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines)
    cap = 0.5 * cells(out).min()
    assert np.all(cells(out) > cap)

    ceilings = (np.full(len(nodes), cap), np.full(nodes.shape, cap))
    out_cap, _, _ = winslow_sweeps(*args, orth=1.0, orth_lines=lines, ceilings=ceilings)
    assert np.all(cells(out_cap) <= cap * (1.0 + 1e-5))
    # The wall nodes stay where they slid, on the wall
    np.testing.assert_allclose(np.linalg.norm(out_cap[wall[0]], axis=1), 1.0, atol=1e-5)


def test_sweeps_hold_the_lines_out_from_the_wall_between_floor_and_ceiling():
    args, lines, wall, nodes, cells = _ring_chain()
    w_min, on_min = np.full(len(nodes), 0.25), np.full(nodes.shape, 0.3)
    floor = np.column_stack((w_min, on_min))[:-1]
    out, _, _ = winslow_sweeps(
        *args,
        orth=1.0,
        orth_lines=lines,
        floors=(w_min, on_min),
        ceilings=(1.1 * w_min, 1.1 * on_min),
    )
    assert np.all(cells(out) >= floor * (1.0 - 1e-5))
    assert np.all(cells(out) <= 1.1 * floor * (1.0 + 1e-5))
