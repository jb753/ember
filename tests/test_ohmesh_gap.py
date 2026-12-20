"""Tests of the tip gap kernels, on an ellipse for a blade.

Module tested: ember._ohmesh
"""

import numpy as np
import pytest

from ember._ohmesh import gap_blocks, gap_outline, gap_score

N, M = 80, 12
"""Cells round the blade, and round its nose and its tail."""

START = np.array([0.36, 0.2, -0.12, 0.12, -0.2, 0.6, 0.06, 0.45])

HALF = M // 2
CORNERS = (HALF, N // 2 - HALF, N // 2 + HALF, N - HALF)


def ellipse(s_frac, a=1.0, b=0.12):
    """Points and inward normals at fractions of the way round from the tail."""
    t = np.linspace(0.0, 2.0 * np.pi, 20001)
    x, y = a * np.cos(t), -b * np.sin(t)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    t = np.interp(s_frac, s / s[-1], t)
    P = np.stack((a * np.cos(t), -b * np.sin(t)), axis=-1)
    n = np.stack((-b * np.cos(t), a * np.sin(t)), axis=-1)
    return P, n / np.linalg.norm(n, axis=-1, keepdims=True), s[-1]


@pytest.fixture
def outline():
    f = np.arange(N + 1) / N
    W, normal, S = ellipse(f)
    P, inward, _ = ellipse(np.linspace(0.0, 1.0, 801))
    wall, _, _ = ellipse(np.linspace(0.0, 1.0, 2001))
    x = np.linspace(-1.0, 1.0, 201)
    camber = np.stack((x, np.zeros_like(x)), axis=-1)
    d = np.full(N + 1, 2e-3)
    return gap_outline(W, f * S, normal, d, P, inward, S, wall, camber, x + 1, 0.36)


def test_the_largest_circles_inside_the_outline(outline):
    # Half as thick as the ellipse at the middle of its sides
    assert outline.r_max == pytest.approx(0.12, rel=1e-3)
    assert outline.r[200] == pytest.approx(0.12, rel=1e-2)
    # And no more than its radius of curvature at the ends, b^2 / a
    assert outline.r[0] < 1.1 * 0.12**2


@pytest.mark.parametrize("match", [False, True])
def test_the_blocks_fit_the_outline_and_each_other(outline, match):
    iA, iB, iC, iD = CORNERS
    O, H = gap_blocks(outline, CORNERS, START, match)
    assert O.shape == (N + 1, 9, 2)
    assert H.shape == (iB - iA + 1, M + 1, 2)
    np.testing.assert_array_equal(O[:, -1], outline.nodes)
    inner = O[:, 0]
    fit = {"rtol": 0.0, "atol": 1e-12}
    np.testing.assert_allclose(H[::-1, 0], inner[iA : iB + 1], **fit)
    np.testing.assert_allclose(H[0], inner[iB : iC + 1], **fit)
    tail = np.concatenate((inner[iD:], inner[1 : iA + 1]))
    np.testing.assert_allclose(H[-1, ::-1], tail, **fit)
    if match:
        np.testing.assert_allclose(H[:, -1], inner[iC : iD + 1], **fit)


def test_nodes_level_along_the_camber_line_do_not_refuse_the_blocks(outline):
    """As by a joint of two stretches of it, where nodes in good order are as far along:
    a gap matched all round makes no use of that, and one that is not goes on past it."""
    along = outline.along.copy()
    along[150:170] = along[150]
    along[630:650] = along[630]
    flat = outline._replace(along=along)
    at = np.interp(outline.s / outline.S, np.linspace(0.0, 1.0, len(along)), along)
    assert (np.diff(at) == 0.0).any()

    for got, was in zip(
        gap_blocks(flat, CORNERS, START, True),
        gap_blocks(outline, CORNERS, START, True),
    ):
        np.testing.assert_array_equal(got, was)
    assert gap_blocks(flat, CORNERS, START, False) is not None


def test_the_score_is_the_worst_corner_and_step_smoothed(outline):
    off, step = [], []
    for B in gap_blocks(outline, CORNERS, START):
        di, dk = np.diff(B, axis=0), np.diff(B, axis=1)
        for u in (di[:, :-1], di[:, 1:]):
            for v in (dk[:-1], dk[1:]):
                cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
                angle = np.degrees(np.arctan2(cross, (u * v).sum(-1)))
                off.append(np.abs(90.0 - angle).ravel())
        L = np.log(np.linalg.norm(di, axis=-1))
        step.append(np.abs(np.diff(L, axis=0)).ravel())
    off, step = np.concatenate(off), np.concatenate(step)

    def most(x, scale):
        return x.max() + scale * np.log(np.exp((x - x.max()) / scale).sum())

    want = most(off, 2.0) + 8.0 * most(step, 0.1)
    assert gap_score(outline, CORNERS, START) == pytest.approx(want, rel=1e-6)


def test_numbers_that_cross_the_nodes_over_have_no_blocks(outline):
    x = START.copy()
    x[1:3] = 1.5, -1.5
    x[5] = 0.05
    assert gap_blocks(outline, CORNERS, x) is None
    assert gap_score(outline, CORNERS, x) == 1000.0


@pytest.mark.parametrize(
    "corners, match, why",
    [
        ((6, 6, 46, 74), False, "order"),
        ((6, 34, 45, 74), False, "round the tail"),
        ((6, 33, 45, 74), True, "cannot match"),
    ],
)
def test_corners_that_cannot_be_are_refused(outline, corners, match, why):
    with pytest.raises(ValueError, match=why):
        gap_blocks(outline, corners, START, match)
