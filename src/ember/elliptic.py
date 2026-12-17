"""Kernels for elliptic grid generation.

ember does not generate grids, but a mesher that smooths them by Winslow
sweeps, and polishes their poorest cells, spends most of its time in those two
loops, and this is where the compiled code lives. The kernels take node
numbers and coordinates only, so they serve any block structure a mesher
assembles.
"""

import numpy as np

import ember.fortran


def winslow_sweeps(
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
    slide_wall=1.0,
    orth_lines=None,
    relax=1.0,
    floors=None,
    ceilings=None,
):
    r"""Point-Jacobi sweeps of Winslow's equations, in single precision.

    Each sweep moves every regular node to the solution of its nine-point
    stencil of

    .. math::
        \alpha r_{\xi\xi} - 2 \beta r_{\xi\eta} + \gamma r_{\eta\eta} = 0,

    frozen at the coordinates the sweep starts from, and every singular point
    to a weighted row of the same; then every sliding node in `y` to a
    weighted row of the coordinates after that; then draws every node near a
    corner towards it; then slides every wall node along a closed line
    `slide_wall` of the way to the foot of the perpendicular from the node
    outside it, no further than half way to either neighbour, its gaps to
    them kept above a floor; then, if
    `orth` is positive, draws every node outside a wall node towards the
    wall's outward normal at it, at the distance it lies, by `orth` of the
    way, which squares the grid at the wall where sliding cannot.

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
        ``(nodes, outside, dy, dy_outside, line, s_line, floor, seg, seg_out)``:
        the wall nodes in order round a closed ring, the last the first a turn
        on, and the node outside each, both seen shifted in `y`; the closed
        line (n_line, 2) they lie on, its last point its first, and arc
        lengths along it; the least cumulative arc length of each node past
        the first; and the samples of the line each node and the node outside
        it were nearest the sweep before.
    n_sweep : int
        Number of sweeps.
    slide_wall : float or array, shape (n_wall,)
        Fraction of the way each wall node slides towards the foot of the
        perpendicular from the node outside it each sweep, one for all or one
        per wall node: one, the whole way; zero holds the wall node where it
        is.
    orth : float
        Fraction of the way each node outside a wall node is drawn towards
        the wall's outward normal each sweep, from zero, which leaves them
        be, to one. Outward is away from the inside of the closed wall line,
        whichever sense it winds in.
    orth_lines : tuple, optional
        ``(nodes, dy, weights)``: further lines out beyond the nodes outside
        the wall nodes, ``nodes`` (n_wall, n_lines) and their shifts ``dy``
        in `y`, each drawn after those towards the same normal from the node
        inside it, at the distance it lies, by `orth` times its line's
        ``weights``.
    relax : float
        Fraction of the way every node but the wall nodes moves each sweep,
        from where the sweep found it to where it would otherwise put it. One,
        the default, is plain point-Jacobi; below one, under-relaxed, the
        sweeps damp the node-to-node oscillation that plain point-Jacobi
        leaves undamped where the grid is skewed, and converge to the same
        grid more slowly. The wall nodes always keep where they slid, on the
        wall line.
    floors : tuple, optional
        ``(w_min, on_min)``, shapes (n_wall,) and (n_wall, n_lines): with
        `orth_lines`, the least length of each cell of each line out from a
        wall node, the first from the wall node to the node outside it, the
        rest between the lines of `orth_lines` in turn. Each sweep ends with
        every node nearer the node inside it than that pushed out along the
        cell between them to it, line by line out, so the lines keep their
        thickness where the sweeps would draw them in. None for no floor.
    ceilings : tuple, optional
        ``(w_max, on_max)``, shaped as `floors`: the most length of each of
        those cells. Each node further from the node inside it than that is
        pulled in along the cell between them to it, in the same pass as the
        floors push out, so the lines keep their thickness where the sweeps
        would spread them out. None for no ceiling.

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
        If a coordinate is NaN or infinite as given, the sweeps then not
        run, or after them.

    """
    f32 = np.float32
    i32 = np.int32

    # f2py takes an array whose dimension is zero to be one long, so an
    # empty group is passed as one dummy entry, its count given as zero.
    def ints(a):
        a = np.ascontiguousarray(a, dtype=i32)
        return a if a.size else np.zeros(1, dtype=i32)

    def reals(a):
        a = np.ascontiguousarray(a, dtype=f32)
        return a if a.size else np.zeros(1, dtype=f32)

    def doubles(a):
        a = np.ascontiguousarray(a, dtype=np.float64)
        return a if a.size else np.zeros(1)

    Xf = np.array(X, dtype=f32, order="F")
    nodes_i, ptr_i, col_i, w_i, c_i = irregular
    nodes_s, ptr_s, col_s, w_s, c_s = slide
    cp_node, cp_corner, cp_dy, cp_f = corner
    wn0, wn1, dy0, dy1, line, s_line, floor, seg0, seg1 = wall
    n_w = len(wn0)
    seg0 = ints(seg0).copy()
    seg1 = ints(seg1).copy()
    n_node = len(Xf)
    stencil_g = np.asfortranarray(stencil_g, dtype=i32)
    if orth_lines is not None and np.shape(orth_lines[0])[1]:
        on_n, on_dy, on_w = orth_lines
        m_on = len(on_w)
    else:
        # As many rows as the wall arrays, which come as one unused entry
        # when there is no wall
        rows = max(n_w, 1)
        on_n, on_dy, on_w, m_on = (
            np.zeros((rows, 1)),
            np.zeros((rows, 1)),
            np.zeros(1),
            0,
        )
    on_n = np.asfortranarray(on_n, dtype=i32)
    w_min, on_min = np.zeros(on_n.shape[0]), np.zeros(on_n.shape)
    big = np.finfo(f32).max  # not inf: the kernel is built assuming finite values
    w_max, on_max = np.full(on_n.shape[0], big), np.full(on_n.shape, big)
    m_min = 0
    if m_on and floors is not None:
        w_min, on_min = floors
        m_min = 1
    if m_on and ceilings is not None:
        w_max, on_max = ceilings
        m_min = 1
    on_dy = np.asfortranarray(on_dy, dtype=f32)
    for g in (
        stencil_g,
        nodes_i,
        col_i,
        nodes_s,
        col_s,
        cp_node,
        cp_corner,
        wn0,
        wn1,
        on_n[:, :m_on],
    ):
        g = np.asarray(g)
        if g.size and (g.min() < 0 or g.max() >= n_node):
            raise ValueError(f"Node numbers must lie in [0, {n_node}).")
    status = ember.fortran.winslow_sweeps(
        Xf,
        np.empty_like(Xf),  # scratch for the relaxation
        stencil_g,
        np.asfortranarray(stencil_s, dtype=i32),
        ints(nodes_i),
        ints(ptr_i) if len(nodes_i) else np.zeros(2, dtype=i32),
        ints(col_i),
        reals(w_i),
        reals(c_i),
        ints(nodes_s),
        ints(ptr_s) if len(nodes_s) else np.zeros(2, dtype=i32),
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
        np.ascontiguousarray(s_line, dtype=np.float64),
        doubles(floor),
        seg0,
        seg1,
        float(pitch),
        float(orth),
        reals(np.broadcast_to(np.asarray(slide_wall, dtype=f32), (n_w,))),
        float(relax),
        int(n_sweep),
        len(nodes_i),
        len(nodes_s),
        len(cp_node),
        n_w,
        on_n,
        on_dy,
        reals(on_w),
        m_on,
        reals(np.broadcast_to(np.asarray(w_min, dtype=f32), (on_n.shape[0],))),
        np.asfortranarray(np.broadcast_to(np.asarray(on_min, dtype=f32), on_n.shape)),
        reals(np.broadcast_to(np.asarray(w_max, dtype=f32), (on_n.shape[0],))),
        np.asfortranarray(np.broadcast_to(np.asarray(on_max, dtype=f32), on_n.shape)),
        m_min,
    )
    if status:
        when = ("as given", "after the sweeps")[status - 1]
        raise FloatingPointError(f"Winslow sweeps: a coordinate is not finite {when}.")
    return Xf, seg0[:n_w], seg1[:n_w]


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
):
    r"""Sweeps of Winslow's equations that space the wall and even the corners.

    Sweeps as :func:`winslow_sweeps` makes them, the wall nodes held, and after
    each `every` of them up to three moves, so that the grid comes to rest with
    them all:

    - with `spacing`, the wall nodes along the wall, to balance a pull to the
      foot of the perpendicular from the node outside each, which squares the
      grid to the wall, and a pull to gaps that are all the same multiple of
      the cell wanted where they are. With :math:`c` counted in cells wanted
      round the line and :math:`d` its departure from an even count, the least
      of

      .. math::
          \sum_i (c_i - c_{\mathrm{foot},i})^2 + \sum_i w_i (d_{i+1} - d_i)^2

      round the ring. No node is tied to a place on the wall. With `pairs`,
      also a pull to be level with the node each faces across the blade;
    - with `stars`, the grid round each singular point turned and stretched
      towards lines that leave it at even angles and as long as each other;
    - with `lines`, each line out from the wall stretched towards the length
      that cells growing at one rate fill, from the wall cell to the cell beyond
      its end, evened a little over neighbouring lines.

    Python's lock is let go of meanwhile, so grids of their own can be swept on
    several threads at once.

    Parameters
    ----------
    X, stencil_g, stencil_s, pitch, irregular, slide, corner, relax :
        As for :func:`winslow_sweeps`.
    wall : tuple
        ``(nodes, outside, dy, dy_outside, line, s_line, seg, seg_out)``: as for
        :func:`winslow_sweeps`, but with no floor.
    n_sweep : int
        Number of sweeps.
    orth : float
        As for :func:`winslow_sweeps`, but left out of the last sweep before
        each move, or the foot of each perpendicular would be where the wall
        node is already.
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
    import ember._meshfort  # noqa: PLC0415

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

    status = ember._meshfort.settle_sweeps(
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
        raise FloatingPointError("Winslow sweeps: a coordinate is not finite.")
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
    return ember.fortran.polish_cost(
        np.asfortranarray(X, dtype=np.float64),
        ids,
        np.asfortranarray(dy, dtype=np.float64),
        np.asfortranarray(la, dtype=np.float64),
        np.asfortranarray(lb, dtype=np.float64),
        float(eps),
        float(power),
        float(w_size),
    )
