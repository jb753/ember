r"""Kernels for turbigen's passage mesher, with no promise to anyone else.

- :func:`settle_sweeps` smooths a grid by sweeps of Winslow's equations, spacing the
  nodes on a wall and evening the corners as it goes;
- :func:`polish_cost` is the target-matrix cost of cells, and its gradient;
- :func:`gap_outline`, :func:`gap_blocks` and :func:`gap_score` build the two blocks
  of a blade's tip gap on a surface of constant span, and say how bad they are.

The tip gap has an O block, whose outer face is the blade's outline, and an H block
inside it from nose to tail. The O block's inner face is the outline offset inwards,
cut off at nose and tail by two straight lines, the H block's ends, between four of
its nodes. Eight numbers `x` and which nodes those are say all there is to say, so
that the best can be searched for. In order: the O block's thickness over the
blade's greatest; how far each of the four corners A, B, C, D is moved along the
inner face from the foot of its node's normal, in half widths of the blade there;
over how many of those that fades along the side; how evenly the nodes round nose
and tail are spread, from as they are on the outline at zero; and how much the O
block's lines bend to leave the outline square.
"""

from collections import namedtuple

import numpy as np

# At the top, and not where they are called: first imported by several threads at once,
# as callers sweep grids, one could find it half loaded
from ember import _meshfort


def settle_sweeps(
    X,
    stencil_g,
    stencil_s,
    pitch,
    irregular,
    slide,
    corner,
    wall,
    n_sweep,
    orth=0.0,
    relax=1.0,
    spacing=None,
    stars=None,
    every=5,
    lines=None,
    pairs=None,
    least=0.0,
):
    r"""Sweeps of Winslow's equations that space the wall and even the corners.

    Each sweep solves :math:`\alpha r_{\xi\xi} - 2 \beta r_{\xi\eta} + \gamma
    r_{\eta\eta} = 0` at every regular node, frozen at the coordinates it starts
    from, and puts singular points and then sliding nodes at weighted rows; draws
    nodes near a corner towards it; and with `orth` squares the node outside each wall
    node to the wall. After each `every` of them come up to three moves, so that the
    grid comes to rest with them all:

    - with `spacing`, the wall nodes along the wall, to balance a pull to the foot of
      the perpendicular from the node outside each with one to gaps that are all the
      same multiple of the cell wanted where they are. With :math:`c` counted in cells
      wanted round the line and :math:`d` its departure from an even count, the least of
      :math:`\sum_i (c_i - c_{\mathrm{foot},i})^2 + \sum_i w_i (d_{i+1} - d_i)^2`
      round the ring. With `pairs`, also a pull to be level with the node each faces
      across the blade;
    - with `stars`, the grid round each singular point turned and stretched
      towards lines that leave it at even angles and as long as each other;
    - with `lines`, each line out from the wall stretched towards the length
      that cells growing at one rate fill, from the wall cell to the cell beyond
      its end, evened a little over neighbouring lines.

    Python's lock is let go of meanwhile, so grids of their own can be swept on
    several threads at once.

    Parameters
    ----------
    X : array, shape (n_node, 2)
        Node coordinates :math:`(x, y)`.
    stencil_g, stencil_s : int arrays, shape (n_reg, 9)
        Node numbers of each regular node's stencil, counted from zero, centre
        first then E, NE, N, NW, W, SW, S, SE, and the pitch shift of each.
    pitch : float
        Period in `y`, or zero for none.
    irregular : tuple
        Singular points ``(nodes, indptr, indices, weights, const)``: each
        node to ``weights @ X[indices]`` over its row of the compressed sparse
        rows, plus `const` in `y`.
    slide : tuple
        Sliding nodes ``(nodes, indptr, indices, weights, const)``, the same
        in `y` only.
    corner : tuple
        ``(nodes, corners, dy, f)``: each node to ``c + (X[node] - c) * f``,
        `c` its corner seen shifted `dy` in `y`.
    wall : tuple
        ``(nodes, outside, dy, dy_outside, line, s_line, seg, seg_out)``: the
        wall nodes in order round a closed ring, the last the first a turn on,
        and the node outside each, both seen shifted in `y`; the closed line
        (n_line, 2) they lie on, its last point its first, and arc lengths along
        it; and the samples of the line nearest each node and the node outside it.
    n_sweep : int
        Number of sweeps.
    orth : float
        Fraction of the way each node outside a wall node is drawn towards the
        wall's outward normal each sweep, from zero to one. Outward is away from
        the inside of the closed wall line, whichever sense it winds in. Left out
        of the last sweep before each move, or the foot of each perpendicular
        would be where the wall node is already.
    relax : float
        Fraction of the way every node but the wall nodes moves each sweep, from
        where the sweep found it to where it would otherwise put it. One is plain
        point-Jacobi; below one the sweeps damp the node-to-node oscillation that
        leaves undamped where the grid is skewed, and converge to the same grid
        more slowly.
    spacing : tuple, optional
        ``(s, cells, w_edge, w_mid, width, s_edge)``: the cells wanted from the
        start of the wall line, ``cells``, at arc lengths ``s`` along the whole
        of it, both rising; and the weight :math:`w` of evenness, ``w_edge`` at
        the start of the line and at arc length ``s_edge`` and ``w_mid`` away
        from them, between as a Gaussian of that width. None to hold the wall
        nodes where they are.
    stars : tuple, optional
        ``(ptr, corner, lines, lines_dy, nodes, dy, pair, part, fade, turn,
        grow)``: the singular points, shape (n_star,); the node next to each on
        every line out of it and what brings it beside the point in `y`, shapes
        (n_star, n_line); the nodes to move with it, in compressed sparse rows
        by ``ptr``, and what brings each beside it; the two lines either side
        of each, shape (n, 2), how far it is from the first to the second, and
        how much of the move it takes; and how far, from zero to one, the lines
        are taken to even angles and lengths each time. None for none.
    every : int
        Sweeps between moves.
    lines : tuple, optional
        ``(nodes, dy, outside, dy_outside, d_wall, n_cell, pull)``: the lines out
        from the wall, one from each node of the wall in turn but the last, which
        is the first again, shape (n_wall - 1, n_out), each from its wall node
        on, and what brings each node beside the wall's in `y`; the two nodes
        further out than the end of each, or one twice, and the same of them,
        shape (n_wall - 1, 2); the wall cell at each sample of the wall line; how
        many cells, each half as long as the grid's outside, are to fill a line;
        and how far, from zero to one, lines are taken to that length each time.
        None to leave them as they are swept.
    pairs : tuple, optional
        ``(total, level, room, weight)``: wall nodes whose numbers round the wall
        add up to ``total``, or to that and the number of them, face each other.
        Each place on the wall has a ``level``, rising, at the arc lengths ``s``
        of `spacing`, which adds up to nothing or a whole turn of it for two
        places level with each other. Two nodes out of level by more than the
        mean of their ``room``, at the same arc lengths, are each pulled to undo
        half the rest, by ``weight`` in cells wanted against one for squareness.
        Needs `spacing`. None for no such pull.

    least : float, optional
        The least a gap between wall nodes may be, over that they would all be at the
        same multiple of the cell wanted: one under it is sprung back, as good as
        stopped. None may be at zero. Needs `spacing`.

    Returns
    -------
    X : array, shape (n_node, 2)
        Swept coordinates, single precision.
    seg, seg_out : int arrays
        Samples nearest each wall node and the node outside it, to start the
        next call from.

    Raises
    ------
    FloatingPointError
        If a coordinate is NaN or infinite as given, or after the sweeps.
    """

    def ints(a):
        a = np.asfortranarray(a, dtype=np.int32)
        return a if a.size else np.zeros((1,) * max(a.ndim, 1), dtype=np.int32)

    def reals(a):
        a = np.asfortranarray(a, dtype=np.float32)
        return a if a.size else np.zeros((1,) * max(a.ndim, 1), dtype=np.float32)

    X = np.array(X, dtype=np.float32, order="F")
    nodes_i, ptr_i, col_i, w_i, c_i = irregular
    nodes_s, ptr_s, col_s, w_s, c_s = slide
    cp_node, cp_corner, cp_dy, cp_f = corner
    wn0, wn1, dy0, dy1, line, s_line, seg0, seg1 = wall
    seg0, seg1 = (np.array(a, dtype=np.int32) for a in (seg0, seg1))
    if spacing is None:
        # A negative weight holds the wall
        spacing = ([0.0, 1.0], [0.0, 1.0], -1.0, -1.0, 1.0, 0.0)
        if pairs is not None:
            raise ValueError("Wall nodes are only paired as they are spaced.")
    s_tab, c_tab, w_edge, w_mid, width, s_edge = spacing
    if pairs is None:
        pairs = (0, np.zeros(len(s_tab)), np.zeros(len(s_tab)), 0.0)
    total, level, room, w_pair = pairs
    if len(level) != len(s_tab) or len(room) != len(s_tab):
        raise ValueError("Levels and room are needed at each `s` of `spacing`.")
    if w_pair > 0.0 and not (np.diff(level) > 0.0).all():
        raise ValueError("Levels must rise all along the wall line.")
    if stars is None:
        none = np.zeros(0)
        stars = ([0, 0], none, np.zeros((0, 1)), np.zeros((0, 1)), none, none)
        stars += (np.zeros((0, 2)), none, none, 0.0, 0.0)
    ptr, c, spokes, spokes_dy, nodes, dy, pair, part, fade, turn, grow = stars
    pair = np.zeros((1, 2)) if not len(pair) else pair
    if lines is None:
        none = np.zeros((1, 2))
        lines = (none, none, none, none, [1.0], 1, 0.0)
    ln_node, ln_dy, out_node, out_dy, d_wall, n_cell, pull = lines
    d_wall = np.asarray(d_wall, dtype=np.float64)

    for g in (stencil_g, nodes_i, col_i, nodes_s, col_s, cp_node, cp_corner):
        _check_nodes(g, len(X))
    for g in (wn0, wn1, c, spokes, nodes, ln_node, out_node):
        _check_nodes(g, len(X))
    if every < 1:
        raise ValueError(f"every={every} must be at least one.")
    if pull > 0.0 and not (
        len(ln_node) == len(out_node) == len(wn0) - 1
        and len(d_wall) >= len(s_line) - 1
        and d_wall.min() > 0.0
        and n_cell >= 1
    ):
        raise ValueError(
            "Lines to stretch need one for each wall node but the last, a wall "
            "cell above zero at each sample of the wall line, and a cell or more."
        )

    status = _meshfort.settle_sweeps(
        X,
        np.empty_like(X),
        ints(stencil_g),
        ints(stencil_s),
        ints(nodes_i),
        ints(ptr_i) if len(nodes_i) else np.zeros(2, dtype=np.int32),
        ints(col_i),
        reals(w_i),
        reals(c_i),
        ints(nodes_s),
        ints(ptr_s) if len(nodes_s) else np.zeros(2, dtype=np.int32),
        ints(col_s),
        reals(w_s),
        reals(c_s),
        ints(cp_node),
        ints(cp_corner),
        reals(cp_dy),
        reals(cp_f),
        ints(wn0),
        ints(wn1),
        reals(dy0),
        reals(dy1),
        np.asfortranarray(line, dtype=np.float64),
        np.asarray(s_line, dtype=np.float64),
        seg0,
        seg1,
        np.asarray(s_tab, dtype=np.float64),
        np.asarray(c_tab, dtype=np.float64),
        float(w_edge),
        float(w_mid),
        float(width),
        float(s_edge),
        float(least),
        np.asarray(level, dtype=np.float64),
        np.asarray(room, dtype=np.float64),
        float(w_pair),
        int(total),
        ints(ptr),
        ints(c),
        ints(spokes),
        reals(spokes_dy),
        ints(nodes),
        reals(dy),
        ints(pair),
        reals(part),
        reals(fade),
        float(turn),
        float(grow),
        ints(ln_node),
        reals(ln_dy),
        ints(out_node),
        reals(out_dy),
        d_wall,
        int(n_cell),
        float(pull),
        float(pitch),
        float(orth),
        float(relax),
        int(every),
        int(n_sweep),
        len(nodes_i),
        len(nodes_s),
        len(cp_node),
        len(c),
    )
    if status:
        when = "as given" if status == 1 else "after the sweeps"
        raise FloatingPointError(f"Winslow sweeps: a coordinate is not finite {when}.")
    return X, seg0, seg1


def _check_nodes(g, n_node):
    """Raise unless every node number of `g` is one of `n_node`."""
    g = np.asarray(g)
    if g.size and (g.min() < 0 or g.max() >= n_node):
        raise ValueError(f"Node numbers must lie in [0, {n_node}).")


def polish_cost(X, ids, dy, la, lb, eps, power=1.0, w_size=1.0):
    r"""Target-matrix cost of the corners of a set of cells, and its gradient.

    At a corner with edges :math:`a` along `i` and :math:`b` along `k`, scaled
    by the cell's target lengths into :math:`T = [a / l_a, b / l_b]`, the cost
    is the shape term :math:`\mu = |T|^2 / (2 \det T)` raised to `power`, plus
    `w_size` times the size term :math:`(\det T + 1 / \det T) / 2`, with
    :math:`\det T` regularised by `eps` so that a folded corner costs a finite,
    steep amount -- the target-matrix optimisation of Knupp, as a mesher's
    polish minimises it.

    Parameters
    ----------
    X : array, shape (n_node, 2)
        Node coordinates :math:`(x, y)`.
    ids : int array, shape (n_cell, 4)
        Node numbers of each cell, counted from zero, in the order
        :math:`(i, k)`, :math:`(i + 1, k)`, :math:`(i + 1, k + 1)`,
        :math:`(i, k + 1)`.
    dy : array, shape (n_cell, 4)
        Shift in `y` of each of a cell's nodes, where it straddles a periodic
        boundary.
    la, lb : array, shape (n_cell,)
        Target lengths of each cell's edges along `i` and `k`.
    eps : float
        Regularisation of the corner Jacobian.
    power : float
        Power each corner's shape term is raised to.
    w_size : float
        Weight of the size term against the shape term.

    Returns
    -------
    f : float
        The cost summed over every corner of every cell.
    g : array, shape (n_node, 2)
        Its gradient with respect to `X`.

    """
    ids = np.asfortranarray(ids, dtype=np.int32)
    if ids.size and (ids.min() < 0 or ids.max() >= len(X)):
        raise ValueError(f"Cell node numbers must lie in [0, {len(X)}).")
    return _meshfort.polish_cost(
        np.asfortranarray(X, dtype=np.float64),
        ids,
        np.asfortranarray(dy, dtype=np.float64),
        np.asfortranarray(la, dtype=np.float64),
        np.asfortranarray(lb, dtype=np.float64),
        float(eps),
        float(power),
        float(w_size),
    )


GapOutline = namedtuple(
    "GapOutline", "nodes s normal d_wall P inward r along S r_max first places"
)
"""A blade's outline and its nodes, as the tip gap's kernels take them.

The nodes, (n, 2), the last the first again, their arc lengths, the inward normal and
the first cell wanted at each; the outline at even arc lengths all the way round, (m, 2),
and there the inward normal, the radius of the largest circle inside touching it, and
how far along the camber line the inner face is; the arc length all the way round and
the largest of those radii; and first cells of lines across the O block, as fractions of
their length, with where the nodes of a line with each lie along it."""


def gap_outline(
    nodes, s, normal, d_wall, P, inward, S, wall, camber, s_camber, t_O, n_O=8
):
    """Return the :class:`GapOutline` of a blade, given all but what is found here.

    Parameters
    ----------
    nodes, s, normal, d_wall, P, inward, S :
        As :class:`GapOutline` has them.
    wall : array, shape (n_wall, 2)
        The outline sampled evenly and closely.
    camber, s_camber : array, shapes (n_camber, 2), (n_camber,)
        The camber line and arc lengths along it.
    t_O : float
        A usual thickness of the O block, for `along`.
    n_O : int
        Cells across the O block.
    """

    def f(a):
        return np.asfortranarray(a, dtype=np.float64)

    P, inward = f(P), f(inward)
    r, along, r_max = _meshfort.radius_level(
        P, inward, f(wall), t_O, f(s_camber), f(camber)
    )
    # Cells growing at one rate, for rates from one to four
    rate = np.linspace(1.0, 4.0, 400)
    cell = rate[:, None] ** np.arange(n_O)
    at = np.cumsum(cell / cell.sum(1, keepdims=True), axis=1)
    at = np.concatenate((np.zeros((len(rate), 1)), at), axis=1)[::-1]
    return GapOutline(
        *(f(nodes), f(s), f(normal), f(d_wall), P, inward, f(r), f(along)),
        *(float(S), float(r_max), f(at[:, 1]), f(at)),
    )


def gap_blocks(outline, corners, x, match=False):
    """Return the O block (n, n_O + 1, 2), from its inner face out, and the H block
    (iB - iA + 1, iC - iB + 1, 2), from the nose and from the side the outline starts
    along; or None if the numbers put them out of order.

    Parameters
    ----------
    outline : GapOutline
    corners : tuple of int
        ``(iA, iB, iC, iD)``, the nodes the H block's corners are at: tail and nose
        of the side the outline starts along, nose and tail of the other, with as
        many cells from B to C as from D round to A.
    x : array, shape (8,)
        The numbers, as the module has them.
    match : bool
        Whether the H block's nodes on the other side too are the O block's, which
        takes as many from C to D as from A to B.
    """
    iA, iB, iC, _ = _check_corners(outline, corners, match)
    O, H, ok = _meshfort.gap_blocks(
        *outline, corners, x, match, ni=iB - iA + 1, nk=iC - iB + 1
    )
    return (O, H) if ok else None


def gap_score(outline, corners, x, match=False, by_step=8.0):
    """Return how bad :func:`gap_blocks` would be: the greatest departure of any
    corner from square [deg], smoothed, and `by_step` for every factor of e that cells
    side by side along either block differ by; 1000 if there are none."""
    corners = _check_corners(outline, corners, match)
    return _meshfort.gap_score(*outline, corners, x, match, by_step)


def _check_corners(outline, corners, match):
    """Return `corners`, or raise if the blocks cannot have them."""
    iA, iB, iC, iD = corners
    n = len(outline.nodes) - 1
    if not 0 < iA < iB < iC < iD < n:
        raise ValueError(f"Corners {corners} are not in order within {n} cells.")
    if iC - iB != iA + n - iD:
        raise ValueError(
            f"Corners {corners} of {n} have {iC - iB} cells round the nose and "
            f"{iA + n - iD} round the tail, not as many."
        )
    if match and iB - iA != iD - iC:
        raise ValueError(
            f"Corners {corners} have {iB - iA} cells along one side and {iD - iC} "
            "along the other: they cannot match."
        )
    return corners
