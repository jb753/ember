"""Structured traverse cuts built from a grid's own lines.

The work behind :func:`ember.cut.structured_traverse`. Every block the cut
crosses cleanly, with one family of its grid lines each crossing the cut the
same number of times, gives an exact structured patch: each node a linear
interpolation along one grid edge. So does each run of lines in a block
crossed only part-way that crosses once from endwall to endwall. Patches that
share a side, across an interface or a periodic face, are stitched into
chains. What lies between chains is a hole, filled from the marching cubes
triangles of the ragged blocks along rows that start and end on the chains'
exact nodes.

With no patch at all, as where an inclined cut crosses one block near the
hub and the next near the casing, the sheet is built from its spanwise
surfaces instead. On each, the runs of lines that cross once give exact row
segments, stitched across interfaces and periodic faces into rings round the
pitch; each ring starts on the grid line the one below starts on, matched by
position where blocks meet. A surface that no ring covers is cut alone by
marching squares and its loop resampled at thetas blended from the rows
either side. Where that cannot be done, or with no chain at all otherwise,
the hole runs the whole pitch between two copies of the periodic seam.

Anything that scales with the grid is done in the kernels of
``_fortran/traverse.f90``; this module handles only the patches, their
sides, and the few surfaces cut alone.
"""

import itertools

import numpy as np

import ember.cut
import ember.fortran
import ember.grid
from ember._kdtree import KDTree
from ember._struct import same_variables
from ember.nonmatch import NonMatchPatch
from ember.nonreflecting import NonReflectingPatch
from ember.notwall import NotWallPatch
from ember.periodic import PeriodicPatch

F32 = np.float32

# Faces with grid beyond them, or the domain's end: a cut runs on across
# them. Unlike ember.patch.PERMEABLE_TYPES, a cusp is left out: its two faces
# have the solid wedge between them, which has no grid, so for a cut it is a
# solid like a wall. A probe changes nothing and is ignored.
_OPEN = (PeriodicPatch, NonMatchPatch, NonReflectingPatch, NotWallPatch)

# The fraction of the cut's area through partly crossed blocks that its pieces
# may seem to leave out, for the curvature of the grid lines: under 4e-4 of it on
# the meshes of a turbine stage and a compressor cascade.
_COVER_TOL = 5e-3


def _distance(xr_cut, block):
    """The fields and coefficients the kernels form the cut's distance from."""
    args = ember.cut._distance_args(xr_cut, block)
    if len(args) == 1:
        a = np.asfortranarray(args[0], dtype=F32)
        return a, a, (1.0, 0.0, 0.0)
    a, b, coeffs = args
    return (np.asfortranarray(a, dtype=F32), np.asfortranarray(b, dtype=F32), coeffs)


def _counts(dist, shape):
    """Signs at the nodes, crossings per line of each axis, and positive nodes."""
    ni, nj, nk = shape
    sgn = np.empty(shape, dtype=np.int8, order="F")
    cnt = [
        np.empty(s, dtype=np.int32, order="F") for s in ((nj, nk), (ni, nk), (ni, nj))
    ]
    prev_j = np.empty(ni, dtype=np.int8)
    prev_k = np.empty((ni, nj), dtype=np.int8, order="F")
    a, b, (na, nb, c0) = dist
    n_pos = ember.fortran.crossing_counts(a, b, na, nb, c0, sgn, *cnt, prev_j, prev_k)
    return sgn, cnt, n_pos


def _open_faces(block):
    """Which nodes of each face of the block an open patch covers: for each
    (axis, end), a mask over the other two axes in order."""
    lims = [
        (patch, patch.ijk_lim_abs)
        for patch in block.patches
        if isinstance(patch, _OPEN)
    ]
    out = {}
    for o in range(3):
        a, b = (x for x in range(3) if x != o)
        for end in (0, block.shape[o] - 1):
            mask = np.zeros((block.shape[a], block.shape[b]), dtype=bool)
            for _, lim in lims:
                if lim[o][0] == lim[o][1] == end:
                    mask[lim[a][0] : lim[a][1] + 1, lim[b][0] : lim[b][1] + 1] = True
            out[o, end] = mask
    return out


def _solid_flags(block, sgn, ax, nth, p, q, open_faces):
    """1 at the nodes of a patch that lie on a solid face of the block, else 0.

    A patch's first or last row or column lies on the block's face when its
    range reaches that end of the axis. Each of its nodes is on the edge of
    that face where its line along `ax` crosses for the nth time, and is on a
    solid unless an open patch covers both ends of the edge.
    """
    others = [s for s in range(3) if s != ax]
    flags = np.zeros((p[1] - p[0], q[1] - q[0]), dtype=F32)
    for which, o in enumerate(others):
        rng, other = (p, q)[which], others[1 - which]
        orng = (p, q)[1 - which]
        for end in (0, block.shape[o] - 1):
            if (rng[0] if end == 0 else rng[1] - 1) != end:
                continue
            # Signs and coverage over the face, axis `ax` first
            face = _face(sgn, o, end)
            opened = open_faces[o, end]
            if ax > other:
                face, opened = face.T, opened.T
            change = np.cumsum(np.diff(face.astype(np.int8), axis=0) != 0, axis=0)
            s = np.argmax(change >= nth, axis=0)
            cols = np.arange(orng[0], orng[1])
            solid = ~(opened[s[cols], cols] & opened[s[cols] + 1, cols])
            if which == 0:
                flags[0 if end == 0 else -1, :] = solid
            else:
                flags[:, 0 if end == 0 else -1] = solid
    return flags


def _patch(block, dist, sgn, ax, nth, p=None, q=None, solid=None):
    """Block data at the nth crossing of every line along axis `ax`.

    The lines are indexed by the other two axes in order; `p` and `q` are
    (start, stop) ranges along them, the whole axis by default. Given the
    block's open faces as `solid`, one more variable after the data marks
    the nodes on a solid face.
    """
    others = [s for s in range(3) if s != ax]
    p = p or (0, block.shape[others[0]])
    q = q or (0, block.shape[others[1]])
    n1, n2 = p[1] - p[0], q[1] - q[0]
    nvar = block._data.shape[-1]
    out = np.empty((n1, n2, nvar), dtype=F32, order="F")
    edge = np.empty((n1, n2), dtype=np.int32, order="F")
    cnt = np.empty((n1, n2), dtype=np.int32, order="F")
    a, b, (na, nb, c0) = dist
    data = np.asfortranarray(block._data, dtype=F32)
    ember.fortran.crossing_patch(
        a, b, na, nb, c0, sgn, data, ax + 1, nth, p[0], q[0], out, edge, cnt
    )
    if solid is not None:
        flags = _solid_flags(block, sgn, ax, nth, p, q, solid)
        out = np.concatenate([out, flags[..., None]], axis=-1)
    return out


def block_patches(
    block, xr_cut, solid=False, span_lines=False, crossings=None, dist=None
):
    """Exact patches of the cut through one block, and how it was crossed.

    Returns (patches, status, crossings), status "miss" where the cut does
    not cross the block, "clean" where one axis's lines all cross it the
    same number of times, one patch per crossing, and "ragged" otherwise,
    the patches then those of the runs that do cross cleanly. crossings is
    the block's (distance, signs, counts per line of each axis, positive
    nodes), for the rows of a ragged block to be taken from. With `solid`, each patch has
    one more variable marking its nodes on a solid face. A block whose lines
    along its span are the ones crossing makes a patch across its other two
    axes, reaching neither endwall, which one sheet from hub to casing cannot
    use: it is ragged, unless `span_lines` keeps the patch, as a cut along
    the blade-to-blade surface wants; it is then "span". `crossings` from
    an earlier call on the same cut are reused, or failing those its
    distance `dist`.
    """
    if crossings is None:
        dist = _distance(xr_cut, block) if dist is None else dist
        sgn, cnt, n_pos = _counts(dist, block.shape)
        crossings = (dist, sgn, cnt, n_pos)
    dist, sgn, cnt, n_pos = crossings
    solid = _open_faces(block) if solid else None
    if n_pos == 0 or n_pos == sgn.size:
        return [], "miss", crossings
    uniform = [
        (int(c.flat[0]), ax)
        for ax, c in enumerate(cnt)
        if c.size and c.flat[0] > 0 and c.min() == c.max()
    ]
    if not uniform:
        return _sub_patches(block, dist, sgn, cnt, solid), "ragged", crossings
    m, ax = min(uniform)
    # Lines that run endwall to endwall, crossing the cut part-way up the
    # span, make a patch that reaches neither wall
    along_span = [a for a in range(3) if _ends_on_walls(block, a)] == [ax]
    if along_span and not span_lines:
        return [], "ragged", crossings
    patches = [_patch(block, dist, sgn, ax, n, solid=solid) for n in range(1, m + 1)]
    return patches, "span" if along_span else "clean", crossings


def _ends_on_walls(block, axis):
    """Whether neither face at the ends of `axis` carries a periodic patch,
    interface or periodic face alike: both are walls."""
    n = block.shape[axis]
    for patch in block.patches:
        if not isinstance(patch, PeriodicPatch):
            continue
        # Only a patch on a face of this axis can say; resolving every
        # patch's limits costs more than the rest of a cut through a block
        try:
            if patch.const_dim != axis:
                continue
        except ValueError:
            pass
        lim = patch.ijk_lim_abs[axis]
        if lim[0] == lim[1] and lim[0] in (0, n - 1):
            return False
    return True


def _runs(mask, min_len=2):
    """(start, stop) of the runs of True in `mask` at least `min_len` long."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, stops = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [(a, b) for a, b in zip(starts, stops) if b - a >= min_len]


def _sub_patches(block, dist, sgn, cnt, solid=False):
    """Exact patches from the runs of a ragged block's lines that cross once.

    For an axis whose lines cross at most once, take one of the other two
    axes whole, one that ends on walls at both faces so a patch runs endwall
    to endwall, and find the stations along the last axis where every line
    crosses exactly once. The choice covering most stations wins: no axis is
    assumed to be spanwise.
    """
    best = (0, None)
    for ax, c in enumerate(cnt):
        if c.size == 0 or c.max() > 1:
            continue
        others = [s for s in range(3) if s != ax]
        for whole in (0, 1):
            if not _ends_on_walls(block, others[whole]):
                continue
            runs = _runs((c == 1).all(axis=whole))
            cover = sum(b - a for a, b in runs)
            if cover > best[0]:
                best = (cover, (ax, whole, runs))
    if best[1] is None:
        return []
    ax, whole, runs = best[1]
    if whole == 0:
        return [_patch(block, dist, sgn, ax, 1, q=run, solid=solid) for run in runs]
    return [_patch(block, dist, sgn, ax, 1, p=run, solid=solid) for run in runs]


def _sides(P):
    """A patch's four sides: first and last rows, first and last columns."""
    return (P[0], P[-1], P[:, 0], P[:, -1])


def _side_last(P, side):
    """`P` turned so that its side `side` is its last row, in order."""
    return (P[::-1], P, np.swapaxes(P, 0, 1)[::-1], np.swapaxes(P, 0, 1))[side]


def _side_first(P, side):
    """`P` turned so that its side `side` is its first row, in order."""
    return (P, P[::-1], np.swapaxes(P, 0, 1), np.swapaxes(P, 0, 1)[::-1])[side]


def _side_match(sa, sb, ix, pitch, tol):
    """Whole pitches to add to side `sb` to bring it onto side `sa`, or None."""
    if sa.shape[0] != sb.shape[0]:
        return None
    xr_a, xr_b = sa[:, ix[:2]], sb[:, ix[:2]]
    if np.abs(xr_a - xr_b).max() > tol[0]:
        return None
    dt = sa[:, ix[2]].astype(float) - sb[:, ix[2]].astype(float)
    n = np.round(dt[0] / pitch)
    if np.abs(dt - n * pitch).max() > tol[1]:
        return None
    return n


def _corners(P, ix):
    """x and r of a patch's corners, as plain floats: (0, 0), (0, -1),
    (-1, 0) and (-1, -1)."""
    return P[[0, 0, -1, -1], [0, -1, 0, -1]][:, ix[:2]].astype(float).tolist()


# The corners each of a patch's four sides, as _sides lists them, runs between
_SIDE_ENDS = ((0, 1), (2, 3), (0, 2), (1, 3))


def _find_join(A, B, ix, pitch, tol, corners_a=None, corners_b=None):
    """(side of A, side of B, whether B's runs the other way, pitches) of a
    side the two patches share, or None. Sides are compared node for node
    only where their two ends coincide, from the patches' corners."""
    ca = _corners(A, ix) if corners_a is None else corners_a
    cb = _corners(B, ix) if corners_b is None else corners_b
    sides_b = _sides(B)
    for sa, side_a in enumerate(_sides(A)):
        (ax0, ar0), (ax1, ar1) = (ca[c] for c in _SIDE_ENDS[sa])
        for sb, side_b in enumerate(sides_b):
            if side_a.shape[0] != side_b.shape[0]:
                continue
            e0, e1 = _SIDE_ENDS[sb]
            for flip in (False, True):
                (bx0, br0), (bx1, br1) = (cb[e1], cb[e0]) if flip else (cb[e0], cb[e1])
                if (
                    max(abs(ax0 - bx0), abs(ar0 - br0), abs(ax1 - bx1), abs(ar1 - br1))
                    > tol[0]
                ):
                    continue
                n = _side_match(
                    side_a, side_b[::-1] if flip else side_b, ix, pitch, tol
                )
                if n is not None:
                    return sa, sb, flip, n
    return None


def stitch(patches, ix, pitch):
    """Join patches that share a whole side, a whole number of pitches apart.

    Each join puts one patch after the other along the first axis, theta of
    the second shifted by the pitches between them, the shared side kept
    once. Returns the joined arrays and the (x and r, theta) tolerances
    the sides were matched to: a few single precision steps.
    """
    if not patches:
        return [], (0.0, 0.0)
    big = np.max([np.abs(p[..., ix]).max(axis=(0, 1)) for p in patches], axis=0)
    tol = (
        4 * float(np.spacing(F32(big[:2].max()))),
        4 * float(np.spacing(F32(big[2]))),
    )
    items = list(patches)

    # The box in x and r of each patch's sides: two whose boxes are apart
    # share no side
    def box(p):
        e = np.concatenate([S[:, ix[:2]] for S in _sides(p)])
        return np.concatenate([e.min(axis=0), e.max(axis=0)]).astype(float).tolist()

    boxes = [box(p) for p in items]
    corners = [_corners(p, ix) for p in items]

    def apart(u, v):
        return (
            u[0] > v[2] + tol[0]
            or v[0] > u[2] + tol[0]
            or u[1] > v[3] + tol[0]
            or v[1] > u[3] + tol[0]
        )

    joined = True
    while joined:
        joined = False
        for a in range(len(items)):
            for b in range(len(items)):
                if a == b or apart(boxes[a], boxes[b]):
                    continue
                join = _find_join(
                    items[a], items[b], ix, pitch, tol, corners[a], corners[b]
                )
                if join is None:
                    continue
                sa, sb, flip, n = join
                A = _side_last(items[a], sa)
                B = _side_first(items[b], sb)
                B = B[:, ::-1] if flip else B
                B = B.copy()
                B[..., ix[2]] += F32(n * pitch)
                items[a] = np.concatenate([A, B[1:]])
                u, v = boxes[a], boxes[b]
                boxes[a] = [
                    min(u[0], v[0]),
                    min(u[1], v[1]),
                    max(u[2], v[2]),
                    max(u[3], v[3]),
                ]
                corners[a] = _corners(items[a], ix)
                del items[b], boxes[b], corners[b]
                joined = True
                break
            if joined:
                break
    return items, tol


def orient(chain, ix, xr_cut_nd, pitch):
    """Turn a chain to (span, pitch): hub first, theta increasing.

    Returns the chain and its arc length along the cut and theta in pitches.
    """
    n1, n2 = chain.shape[:2]
    xq = np.asfortranarray(chain[..., ix[:2]].reshape(-1, 2, order="F"), dtype=F32)
    arc = np.empty(n1 * n2, dtype=F32)
    ember.fortran.polyline_arc(np.asfortranarray(xr_cut_nd, dtype=F32), xq, arc)
    Z = arc.reshape(n1, n2, order="F").astype(float)
    T = chain[..., ix[2]].astype(float) / pitch
    if np.abs(np.diff(Z, axis=1)).mean() > np.abs(np.diff(Z, axis=0)).mean():
        chain, Z, T = (np.swapaxes(v, 0, 1) for v in (chain, Z, T))
    if Z[0].mean() > Z[-1].mean():
        chain, Z, T = chain[::-1], Z[::-1], T[::-1]
    if T[:, 0].mean() > T[:, -1].mean():
        chain, Z, T = chain[:, ::-1], Z[:, ::-1], T[:, ::-1]
    return chain, Z, T


def _orientation(chain, ix, xr_cut_nd, pitch):
    """A chain turned as :func:`orient` turns it, judged from its four sides
    alone: axis 0 along the cut, running on along it, theta rising on axis 1."""
    sides = _sides(chain)
    xq = np.asfortranarray(np.concatenate([S[:, ix[:2]] for S in sides]), dtype=F32)
    arc = np.empty(len(xq), dtype=F32)
    ember.fortran.polyline_arc(np.asfortranarray(xr_cut_nd, dtype=F32), xq, arc)
    n1, n2 = chain.shape[:2]
    Z = np.split(arc.astype(float), np.cumsum([n2, n2, n1]))
    T = [S[:, ix[2]].astype(float) / pitch for S in sides]
    # Rows first and last, columns first and last
    along_rows = np.abs(np.diff(Z[0])).mean() + np.abs(np.diff(Z[1])).mean()
    along_cols = np.abs(np.diff(Z[2])).mean() + np.abs(np.diff(Z[3])).mean()
    if along_rows > along_cols:
        chain = np.swapaxes(chain, 0, 1)
        Z, T = [Z[2], Z[3], Z[0], Z[1]], [T[2], T[3], T[0], T[1]]
    if Z[0].mean() > Z[1].mean():
        chain, T = chain[::-1], [T[1], T[0], T[2][::-1], T[3][::-1]]
    if T[2].mean() > T[3].mean():
        chain = chain[:, ::-1]
    return chain


def _roll_to_start(sheet, T, ix, pitch):
    """Start a closed sheet at the column whose hub theta is least modulo
    the pitch, whatever patch the stitching began from: the columns before
    it move to the end, a pitch on."""
    c0 = int(np.argmin(np.mod(T[0, :-1], 1.0)))
    if c0:
        tail = sheet[:, 1 : c0 + 1].copy()
        tail[..., ix[2]] += F32(pitch)
        sheet = np.concatenate([sheet[:, c0:], tail], axis=1)
    # Whole pitches off, so the first hub node lies in the first pitch
    n = np.floor(float(sheet[0, 0, ix[2]]) / pitch + 1e-6)
    if n:
        sheet = sheet.copy()
        sheet[..., ix[2]] -= F32(n * pitch)
    return sheet


def _arc(xr_nd, xq):
    """Arc length along the cut of points (n, 2), by the kernel."""
    arc = np.empty(len(xq), dtype=F32)
    ember.fortran.polyline_arc(
        np.asfortranarray(xr_nd, dtype=F32), np.asfortranarray(xq, dtype=F32), arc
    )
    return arc


def _embed(xrt, pitch):
    """Points in which copies a whole pitch apart in theta coincide."""
    phi = xrt[:, 2].astype(float) * (2 * np.pi / pitch)
    R = xrt[:, 1].astype(float) * pitch / (2 * np.pi)
    return np.ascontiguousarray(
        np.column_stack([xrt[:, 0], xrt[:, 1], R * np.cos(phi), R * np.sin(phi)])
    )


def _triangles(blocks, ix, pitch, xr_nd):
    """Marching cubes triangles of the ragged blocks, merged and described.

    `blocks` are (block, crossings) pairs, the cut's distance at the nodes
    taken from the crossings.

    Vertex copies within a few single precision steps of each other, modulo
    a pitch, share a merged id: the grid is snapped, so copies across an
    interface or a periodic face coincide to that. The merged mesh's edges
    give its Euler characteristic and its boundary loops, in order.
    """
    verts, faces, n = [], [], 0
    for block, crossings in blocks:
        a, b, coeffs = crossings[0]
        out = ember.cut._marching_cubes(block._data, a, b, coeffs)
        if out is None:
            continue
        v, f = out
        verts.append(np.asarray(v, dtype=F32))
        faces.append(f + n)
        n += len(v)
    V = np.concatenate(verts)
    faces = np.concatenate(faces).astype(np.int32)
    xrt = V[:, ix]
    big = np.abs(xrt).max(axis=0).astype(F32)
    tol = 4.0 * float(
        max(np.spacing(big[0]), np.spacing(big[1]), big[1] * np.spacing(big[2]))
    )

    emb = _embed(xrt, pitch)
    k = min(8, len(emb))
    dist, idx = KDTree(emb).query(emb, k=k)
    near = (dist <= tol) & (idx != np.arange(len(emb))[:, None])
    a = np.repeat(np.arange(len(emb), dtype=np.int32), k)[near.ravel()]
    b = idx[near].astype(np.int32)
    if len(a):
        mid = np.empty(len(emb), dtype=np.int32)
        parent = np.empty(len(emb), dtype=np.int32)
        n_mid = ember.fortran.union_labels(a, b, mid, parent)
    else:
        mid, n_mid = np.arange(len(emb), dtype=np.int32), len(emb)

    fm = np.asfortranarray(mid[faces].T, dtype=np.int32)
    nf = fm.shape[1]
    cap = 3 * nf
    start = np.empty(n_mid + 1, dtype=np.int32)
    bucket = np.empty(3 * nf, dtype=np.int32)
    uses = np.empty(3 * nf, dtype=np.int32)
    nbr = np.empty((2, n_mid), dtype=np.int32, order="F")
    mark = np.empty(n_mid, dtype=np.int32)
    loops = np.empty(cap, dtype=np.int32)
    loop_start = np.empty(cap + 1, dtype=np.int32)
    n_edge, _, n_loop, n_used, status = ember.fortran.edge_topology(
        fm, start, bucket, uses, nbr, mark, loops, loop_start, n_mid, nf, cap
    )
    degenerate = (fm[0] == fm[1]) | (fm[1] == fm[2]) | (fm[2] == fm[0])
    first = np.full(n_mid, -1)
    first[mid[::-1]] = np.arange(len(mid))[::-1]
    bnd_ids = loops[: max(loop_start[n_loop] - 1, 0)]
    return {
        "V": V,
        "faces": faces,
        "z": _arc(xr_nd, xrt[:, :2]).astype(float),
        "tn": xrt[:, 2].astype(float) / pitch,
        "mid": mid,
        "first": first,
        "tol": tol,
        "bnd_ids": bnd_ids,
        "bnd_emb": emb[first[bnd_ids]],
        "chi": n_used - n_edge + int((~degenerate).sum()),
        "status": status,
        "loops": [
            loops[loop_start[q] - 1 : loop_start[q + 1] - 1] for q in range(n_loop)
        ],
    }


def _corner(tri, xrt, pitch):
    """Merged id of the boundary vertex at a side's end node."""
    d = np.linalg.norm(tri["bnd_emb"] - _embed(xrt[None], pitch), axis=1)
    i = int(np.argmin(d))
    if d[i] > 1e-4 * max(1.0, float(np.abs(xrt[:2]).max())):
        raise ValueError(
            "A side of a hole does not meet the triangles: are the grid's "
            "periodic pairs snapped? See Grid.snap_periodic."
        )
    return int(tri["bnd_ids"][i])


def _wall(tri, c0, c1, t0, t1, z_tol):
    """The boundary between two corners along one endwall, in order.

    Walks the boundary loop through merged corner `c0` both ways to corner
    `c1`, keeping theta between `t0` and `t1`, and takes the way that stays
    nearest one arc length, which it checks is an endwall. Returns the pitchwise
    fractions, arc lengths and data of its vertices, corners excluded.
    """
    loop = next((lp for lp in tri["loops"] if c0 in lp), None)
    if loop is None or c1 not in loop:
        raise ValueError("A hole's corners do not lie on one boundary loop.")
    i0 = int(np.nonzero(loop == c0)[0][0])
    n = len(loop)
    best = None
    for step in (1, -1):
        walk = loop[(i0 + step * np.arange(1, n + 1)) % n]
        path = walk[: int(np.argmax(walk == c1))]
        v = tri["first"][path]
        tn = tri["tn"][v]
        # Unwrap along the walk from the first corner
        steps = np.diff(np.concatenate([[t0], tn]))
        t = t0 + np.cumsum(steps - np.round(steps))
        prev = t[-1] if len(t) else t0
        # The far corner, unwrapped from the last vertex, must be the side's
        tc = tri["tn"][tri["first"][c1]]
        tc += np.round(prev - tc)
        if abs(tc - t1) > 1e-4 or (
            len(t) and (t.min() < t0 - 1e-4 or t.max() > t1 + 1e-4)
        ):
            continue
        o = np.argsort(t, kind="stable")
        spread = float(np.ptp(tri["z"][v])) if len(v) else 0.0
        # Both ways round can keep theta between the corners: the endwall is
        # the way that stays at one arc length, not the one up the sides
        if best is None or spread < best[2]:
            best = (v[o], t[o], spread)
    if best is None:
        raise ValueError("No endwall path joins a hole's corners.")
    v, t, spread = best
    z = tri["z"][v]
    if spread > z_tol:
        raise ValueError(
            "A boundary of the cut between chains is not an endwall: the cut "
            "meets a blade, tip gap or other solid."
        )
    return (t - t0) / (t1 - t0), z, tri["V"][v]


def _drop_slivers(u, frac=0.2):
    """Ascending `u`, ends kept, without points that make a gap under `frac`
    of the larger neighbouring gap: where the cut runs nearly along grid
    lines their crossings bunch into slivers that say nothing of the
    resolution."""
    u = u.copy()
    while u.size > 3:
        gap = np.diff(u)
        nb = np.maximum(
            np.concatenate([gap[1:], [gap[-1]]]), np.concatenate([[gap[0]], gap[:-1]])
        )
        k = int(np.argmin(gap / nb))
        if gap[k] >= frac * nb[k]:
            break
        u = np.delete(u, k + 1 if k + 1 < u.size - 1 else k)
    return u


def _resample(u, m):
    return np.interp(np.linspace(0, 1, m), np.linspace(0, 1, u.size), u)


def _fill(tri, L, R, factor, ix, pitch):
    """A hole's grid and data, its first and last columns its exact sides.

    `L` and `R` are dicts of the sides' arc lengths "z", theta in pitches
    "t" and data "d", hub first. Rows join node j of each side; their
    spacing is that of the endwall vertices between the corners, slivers
    merged, blended along the span; the endwall rows take their values
    along the walls, the rest from the triangles.
    """
    n = L["z"].size
    z_tol = 0.5 * min(
        L["z"][1] - L["z"][0],
        R["z"][1] - R["z"][0],
        L["z"][-1] - L["z"][-2],
        R["z"][-1] - R["z"][-2],
    )
    walls = []
    for j in (0, -1):
        c0 = _corner(tri, L["d"][j, ix], pitch)
        c1 = _corner(tri, R["d"][j, ix] - np.array([0, 0, pitch]), pitch)
        u, z, d = _wall(tri, c0, c1, L["t"][j], R["t"][j], z_tol)
        walls.append(
            (
                np.concatenate([[0.0], u, [1.0]]),
                np.concatenate([[L["z"][j]], z, [R["z"][j]]]),
                np.concatenate([L["d"][j][None], d, R["d"][j][None]]),
            )
        )
    u_hub, u_cas = _drop_slivers(walls[0][0]), _drop_slivers(walls[1][0])
    m = int(factor) * (max(u_hub.size, u_cas.size) - 1) + 1
    s = ((L["z"] - L["z"][0]) / (L["z"][-1] - L["z"][0]))[:, None]
    U = (1 - s) * _resample(u_hub, m)[None] + s * _resample(u_cas, m)[None]
    T = L["t"][:, None] + U * (R["t"] - L["t"])[:, None]

    nvar = tri["V"].shape[1]
    out = np.zeros((n, m, nvar), dtype=F32, order="F")
    hits = np.zeros((n, m), dtype=np.int32, order="F")
    ember.fortran.fill_hole(
        np.asfortranarray(tri["z"], dtype=F32),
        np.asfortranarray(tri["tn"], dtype=F32),
        np.asfortranarray(tri["V"], dtype=F32),
        np.asfortranarray(tri["faces"].T, dtype=np.int32),
        *(np.asfortranarray(v, dtype=F32) for v in (L["z"], L["t"], R["z"], R["t"])),
        np.asfortranarray(T.T, dtype=F32),
        F32(1e-5),
        out,
        hits,
    )
    if (hits[1:-1, 1:-1] == 0).any():
        raise ValueError(
            f"{int((hits[1:-1, 1:-1] == 0).sum())} nodes of a hole lie on no "
            "triangle: the cut meets a solid between chains, or the grid's "
            "periodic pairs are not snapped (see Grid.snap_periodic)."
        )
    for j, (u, z, d) in zip((0, -1), walls):
        out[j] = np.stack([np.interp(U[j], u, d[:, q]) for q in range(nvar)], axis=-1)
    out[:, 0], out[:, -1] = L["d"], R["d"]
    out[1:-1, 1:-1, ix[2]] = T[1:-1, 1:-1] * pitch
    out[[0, -1], 1:-1, ix[2]] = T[[0, -1], 1:-1] * pitch
    return out


def _check_covered(tri, pieces, ix, pitch, xr_nd):
    """Refuse a cut whose `pieces` leave out some of the ragged blocks' triangles.

    `pieces` are the exact patches of those blocks and the holes filled. They
    can close round the pitch, or run from blade to blade, over part of the span
    alone, where the cut leaves the grid part-way up it or blocks are split
    across it. The rest then lies above or below them, not in a gap between
    them. Areas are over arc length and theta, where the cut lies flat, so those
    of the pieces add up to the triangles' but for the curvature of grid lines.
    """

    def cross(p, q):
        return np.abs(p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum()

    zt = np.stack([tri["z"], tri["tn"]], axis=-1)[tri["faces"]]
    area = cross(zt[:, 1] - zt[:, 0], zt[:, 2] - zt[:, 0])
    covered = 0.0
    for piece in pieces:
        z = _arc(xr_nd, piece[..., ix[:2]].reshape(-1, 2)).reshape(piece.shape[:2])
        q = np.stack([z, piece[..., ix[2]].astype(float) / pitch], axis=-1)
        covered += cross(q[1:, 1:] - q[:-1, :-1], q[1:, :-1] - q[:-1, 1:])
    if covered < (1.0 - _COVER_TOL) * area:
        raise ValueError(
            "The cut's structured pieces leave part of it out: it leaves the grid "
            "part-way up the span, or meets blocks split across the span. "
            "ember.cut.unstructured can cut it."
        )


def _side(chain, Z, T, col, shift=0.0, pitch=0.0, ix=None):
    """A chain's column as a hole side, `shift` pitches on."""
    d = chain[:, col].astype(F32).copy()
    if shift:
        d[:, ix[2]] += F32(shift * pitch)
    return {"z": Z[:, col], "t": T[:, col] + shift, "d": d}


def _seam(tri, ix, pitch):
    """The periodic seam as a hole side: merged vertices with copies a pitch
    apart, hub to casing, theta made continuous along it, near ones merged."""
    tn, mid, z = tri["tn"], tri["mid"], tri["z"]
    lo = np.full(mid.max() + 1, np.inf)
    hi = np.full(mid.max() + 1, -np.inf)
    np.minimum.at(lo, mid, tn)
    np.maximum.at(hi, mid, tn)
    groups = np.nonzero(hi - lo > 0.5)[0]
    if groups.size < 2:
        raise ValueError("The cut has no periodic seam from hub to casing.")
    v = tri["first"][groups]
    v = v[np.argsort(z[v], kind="stable")]
    zs, ts = z[v], tn[v].copy()
    for q in range(1, len(ts)):
        ts[q] += np.round(ts[q - 1] - ts[q])
    # Merge vertices nearer than a twentieth of the neighbouring gaps
    keep = np.ones(len(zs), dtype=bool)
    gap = np.diff(zs)
    for q in range(1, len(zs) - 1):
        nb = max(gap[q - 1] if q > 0 else 0.0, gap[q] if q < len(gap) else 0.0)
        if gap[q - 1] < 0.05 * nb:
            keep[q] = False
    v, zs, ts = v[keep], zs[keep], ts[keep]
    d = tri["V"][v].astype(F32).copy()
    d[:, ix[2]] = (ts * pitch).astype(F32)
    L = {"z": zs, "t": ts, "d": d}
    dR = d.copy()
    dR[:, ix[2]] += F32(pitch)
    R = {"z": zs, "t": ts + 1.0, "d": dR}
    return L, R


def _face(arr, axis, end):
    """The face of a block array at index `end` along `axis`, a view."""
    return arr[(slice(None),) * axis + (end,)]


def _span_axis(block, xr_nd, ix):
    """The one axis whose faces at both ends are walls, and whether its index
    runs casing to hub along the cut; None if there is not exactly one."""
    axes = [a for a in range(3) if _ends_on_walls(block, a)]
    if len(axes) != 1:
        return None
    s = axes[0]
    ends = np.stack(
        [
            _face(block._data, s, e)[..., ix[:2]].reshape(-1, 2).mean(axis=0)
            for e in (0, -1)
        ]
    )
    arc = _arc(xr_nd, ends)
    return s, bool(arc[0] > arc[1])


def _strips(block, crossings, lines, xr_nd, ix):
    """Exact strips of a block's spanwise surfaces, and its axes.

    On each surface of constant span index, a run of lines along the
    crossing axis that each cross the cut once gives an exact row segment;
    consecutive surfaces with the same runs make a strip. The crossing axis
    is the one of the two that are not the span whose lines cross once most
    often; the other is the pitch axis. Each strip carries two more
    variables after the data: its hub-first span index and the number of
    the grid line, along the span at a pitch index, that each node is on,
    numbered from `lines`. Returns (strips, (span, crossing, pitch axis,
    flipped)), or None where the block has no single span axis.
    """
    got = _span_axis(block, xr_nd, ix)
    if got is None:
        return None
    s, flip = got
    dist, sgn, cnt, _ = crossings
    ax = max((a for a in range(3) if a != s), key=lambda a: int((cnt[a] == 1).sum()))
    w = 3 - s - ax
    # Lines along ax are indexed by the other two axes in order
    once = cnt[ax] == 1 if s < w else (cnt[ax] == 1).T
    n_s = block.shape[s]
    strips = []
    j0 = 0
    while j0 < n_s:
        j1 = j0 + 1
        while j1 < n_s and np.array_equal(once[j1], once[j0]):
            j1 += 1
        for a, b in _runs(once[j0]):
            p, q = ((j0, j1), (a, b)) if s < w else ((a, b), (j0, j1))
            P = _patch(block, dist, sgn, ax, 1, p, q)
            if s > w:
                P = np.swapaxes(P, 0, 1)
            J = np.arange(j0, j1)
            if flip:
                P, J = P[::-1], n_s - 1 - J[::-1]
            extra = np.empty((*P.shape[:2], 2), dtype=F32)
            extra[..., 0] = J[:, None]
            extra[..., 1] = lines + np.arange(a, b)[None]
            strips.append(np.concatenate([P, extra], axis=-1))
        j0 = j1
    return strips, (s, ax, w, flip)


def _split(strips, jc):
    """The strips cut wherever any strip's span range starts or ends, so that
    those of different blocks on the same surfaces have whole sides alike."""
    cuts = sorted(
        {int(S[0, 0, jc]) for S in strips} | {int(S[-1, 0, jc]) + 1 for S in strips}
    )
    out = []
    for S in strips:
        j = S[:, 0, jc].astype(int)
        for lo, hi in itertools.pairwise(cuts):
            keep = (j >= lo) & (j < hi)
            if keep.any():
                out.append(S[keep])
    return out


def _ring(chain, ix, pitch, tol, jc):
    """A stitched chain turned to (span, pitch), hub first and theta rising,
    if it runs once round the pitch, its last column its first a pitch on,
    over consecutive span surfaces; else None."""
    J = chain[..., jc]
    if np.ptp(J[0]) > 0 or (chain.shape[0] > 1 and np.ptp(J[:, 0]) == 0):
        chain = np.swapaxes(chain, 0, 1)
        J = chain[..., jc]
    if J[0, 0] > J[-1, 0]:
        chain, J = chain[::-1], J[::-1]
    if chain[0, -1, ix[2]] < chain[0, 0, ix[2]]:
        chain = chain[:, ::-1]
    if np.any(np.diff(J[:, 0]) != 1):
        return None
    if _side_match(chain[:, -1], chain[:, 0], ix, pitch, tol) != 1:
        return None
    return np.ascontiguousarray(chain)


def _line_numbers(info, ix, pitch, n_line, j):
    """Each grid line's number, the least of those it shares across faces.

    A line along the span at a pitch index of one block ends its crossing
    lines on the faces normal to the crossing axis; where another block's
    such face shares the nodes, the two lines are one. The faces normal to
    the pitch axis join the end lines of neighbours the same way, and of a
    block round the whole pitch with itself. A face of one kind is not
    joined to one of the other, which would fold a whole face onto a line.
    Lines that meet meet on every spanwise surface, so the faces' nodes on
    the one of hub-first index `j` are enough.
    """
    pts, nums, kinds = [], [], []
    for block, (s, ax, w, flip), lines, _ in info:
        surf = _face(block._data, s, block.shape[s] - 1 - j if flip else j)
        # Axes of the surface, the span taken out
        ax2, w2 = ax - (ax > s), w - (w > s)
        num = lines + np.arange(block.shape[w])
        num = np.broadcast_to(num[None] if w2 else num[:, None], surf.shape[:2])
        for kind, f in ((0, ax2), (1, w2)):
            for end in (0, -1):
                pts.append(_face(surf, f, end)[..., ix])
                nums.append(_face(num, f, end))
                kinds.append(np.full(nums[-1].size, kind, dtype=np.int8))
    p = np.concatenate(pts)
    nums, kinds = np.concatenate(nums), np.concatenate(kinds)
    big = np.abs(p).max(axis=0).astype(F32)
    tol = 4.0 * float(
        max(np.spacing(big[0]), np.spacing(big[1]), big[1] * np.spacing(big[2]))
    )
    emb = _embed(p, pitch)
    k = min(8, len(emb))
    dist, idx = KDTree(emb).query(emb, k=k)
    near = (dist <= tol) & (idx != np.arange(len(emb))[:, None])
    a = np.repeat(np.arange(len(emb)), k)[near.ravel()]
    b = idx[near]
    same = kinds[a] == kinds[b]
    label = np.empty(n_line, dtype=np.int32)
    parent = np.empty(n_line, dtype=np.int32)
    ember.fortran.union_labels(
        np.ascontiguousarray(nums[a[same]], dtype=np.int32),
        np.ascontiguousarray(nums[b[same]], dtype=np.int32),
        label,
        parent,
    )
    return label


def _roll(ring, c, t_ref, ix, pitch):
    """A ring started at column `c`, whole pitches off so its first hub node
    is within half a pitch of theta `t_ref`; the last column its first a
    pitch on."""
    body = ring[:, :-1]
    tail = body[:, :c].copy()
    tail[..., ix[2]] += F32(pitch)
    head = body[:, c:]
    end = head[:, :1].copy()
    end[..., ix[2]] += F32(pitch)
    ring = np.concatenate([head, tail, end], axis=1)
    ring[..., ix[2]] -= F32(pitch * np.round((ring[0, 0, ix[2]] - t_ref) / pitch))
    return ring


def _surface_loop(info, j, ix, pitch):
    """The cut's exact loop on span surface `j`, every block's part joined:
    (theta in pitches rising, data), the first node not repeated; None if
    it is not one loop once round the pitch."""
    verts, segs, n = [], [], 0
    for block, (s, _, _, flip), _, crossings in info:
        a, b, (na, nb, c0) = crossings[0]
        n1, n2 = (block.shape[x] for x in range(3) if x != s)
        nvar = block._data.shape[-1]
        js = (block.shape[s] - 1 - j if flip else j) + 1
        vert = np.empty((nvar, (n1 - 1) * n2 + n1 * (n2 - 1)), dtype=F32, order="F")
        seg = np.empty((2, max(2 * (n1 - 1) * (n2 - 1), 1)), dtype=np.int32, order="F")
        n_vert, n_seg = ember.fortran.surface_cut(
            a,
            b,
            na,
            nb,
            c0,
            np.asfortranarray(block._data, dtype=F32),
            s + 1,
            js,
            np.empty((n1, n2), dtype=F32, order="F"),
            np.empty((n1, n2, 2), dtype=np.int32, order="F"),
            vert,
            seg,
        )
        verts.append(vert[:, :n_vert].T)
        segs.append(seg[:, :n_seg].T + n)
        n += n_vert
    if n < 3:
        return None
    V = np.concatenate(verts)
    S = np.concatenate(segs)

    # The copies of a vertex on an edge shared by two blocks coincide
    xrt = V[:, ix]
    big = np.abs(xrt).max(axis=0)
    tol = 4.0 * float(
        max(np.spacing(big[0]), np.spacing(big[1]), big[1] * np.spacing(big[2]))
    )
    emb = _embed(xrt, pitch)
    k = min(4, len(emb))
    dist, idx = KDTree(emb).query(emb, k=k)
    near = (dist <= tol) & (idx != np.arange(len(emb))[:, None])
    mid = np.empty(len(emb), dtype=np.int32)
    parent = np.empty(len(emb), dtype=np.int32)
    n_mid = ember.fortran.union_labels(
        np.repeat(np.arange(len(emb), dtype=np.int32), k)[near.ravel()],
        idx[near].astype(np.int32),
        mid,
        parent,
    )
    S = mid[S]
    S = np.unique(np.sort(S[S[:, 0] != S[:, 1]], axis=1), axis=0)
    first = np.empty(n_mid, dtype=np.int64)
    first[mid[::-1]] = np.arange(len(mid))[::-1]

    order = np.empty(n_mid, dtype=np.int32)
    n_order, status = ember.fortran.loop_order(
        np.asfortranarray(S.T, dtype=np.int32),
        np.empty((2, n_mid), dtype=np.int32, order="F"),
        order,
    )
    if status != 0:
        return None
    L = V[first[order[:n_order]]]
    t = L[:, ix[2]].astype(float) / pitch
    dt = np.diff(np.append(t, t[0]))
    dt -= np.round(dt)
    if abs(abs(dt.sum()) - 1.0) > 1e-3:
        return None
    if dt.sum() < 0:
        L, t = L[::-1], t[::-1]
        dt = np.diff(np.append(t, t[0]))
        dt -= np.round(dt)
    if np.any(dt <= 0.0):
        return None
    t = t[0] + np.concatenate([[0.0], np.cumsum(dt[:-1])])
    return t, L


def _rings(ragged, ix, pitch, xr_nd):
    """The sheet from rows round the pitch, where no block is crossed endwall
    to endwall; None where the blocks do not make one.

    A cut that crosses one block near the hub and another near the casing,
    as an inclined one does across an interface, gives no exact patch from
    endwall to endwall, though nearly every spanwise surface is crossed
    cleanly round the pitch in one block or another. Each block's exact
    strips are stitched across interfaces and periodic faces into rings,
    each running once round the pitch over a range of spanwise surfaces.
    Every ring is started on the grid line the one below it starts on, so
    that the columns follow the grid's own lines up the span. A surface
    no ring covers, where the cut crosses the interface between two blocks,
    is cut alone by marching squares, every vertex exact, and its row
    interpolated round the loop at thetas blended from the rows either
    side.

    The rows must all have the same number of nodes, and the hub and casing
    rows must be exact. The blocks must share one span axis of the same
    size, both of its faces walls.
    """
    info, lines, strips = [], 0, []
    n_span = None
    for block, crossings in ragged:
        got = _strips(block, crossings, lines, xr_nd, ix)
        if got is None:
            return None
        ss, axes = got
        if n_span is None:
            n_span = block.shape[axes[0]]
        elif block.shape[axes[0]] != n_span:
            return None
        info.append((block, axes, lines, crossings))
        lines += block.shape[axes[2]]
        strips += ss
    if not strips:
        return None

    nvar = strips[0].shape[-1] - 2
    jc, lc = nvar, nvar + 1
    chains, tol = stitch(_split(strips, jc), ix, pitch)
    # Chains that do not close round the pitch leave their surfaces to be
    # cut alone below, with the rest no ring covers
    found = [r for r in (_ring(c, ix, pitch, tol, jc) for c in chains) if r is not None]
    if not found:
        return None
    found.sort(key=lambda r: r[0, 0, jc])
    if len({r.shape[1] for r in found}) > 1:
        return None
    lo = [int(r[0, 0, jc]) for r in found]
    hi = [int(r[-1, 0, jc]) for r in found]
    if (
        lo[0] != 0
        or hi[-1] != n_span - 1
        or any(b <= a for a, b in zip(hi[:-1], lo[1:]))
    ):
        return None

    # Each ring on the grid line the one below starts on, else the nearest
    number = None
    if len(found) > 1:
        number = _line_numbers(info, ix, pitch, lines, n_span // 2)
    rows = [found[0]]
    for ring in found[1:]:
        below = rows[-1]
        start = number[int(below[0, 0, lc])]
        hit = np.nonzero(number[ring[0, :-1, lc].astype(int)] == start)[0]
        t_ref = float(below[-1, 0, ix[2]])
        if len(hit):
            c = int(hit[0])
        else:
            dt = np.mod(ring[0, :-1, ix[2]] - t_ref + 0.5 * pitch, pitch) - 0.5 * pitch
            c = int(np.argmin(np.abs(dt)))
        rows.append(_roll(ring, c, t_ref, ix, pitch))

    # The surfaces between rings: their exact loops at blended thetas
    sheet = [rows[0][..., :nvar]]
    for below, above in itertools.pairwise(rows):
        ja, jb = int(below[-1, 0, jc]), int(above[0, 0, jc])
        ta = below[-1, :, ix[2]].astype(float) / pitch
        tb = above[0, :, ix[2]].astype(float) / pitch
        for j in range(ja + 1, jb):
            got = _surface_loop(info, j, ix, pitch)
            if got is None:
                return None
            t, L = got
            u = (j - ja) / (jb - ja)
            tq = (1.0 - u) * ta + u * tb
            out = np.empty((len(tq), nvar), dtype=F32, order="F")
            ember.fortran.resample_loop(
                np.asfortranarray(t, dtype=F32),
                np.asfortranarray(L, dtype=F32),
                np.asfortranarray(tq, dtype=F32),
                ix[2] + 1,
                F32(pitch),
                out,
            )
            sheet.append(out[None])
        sheet.append(above[..., :nvar])
    return np.concatenate(sheet, axis=0)


def _order_chains(chains, ix, pitch):
    """The (chain, Z, T) `chains` in order round the pitch, each a copy moved
    by whole pitches to start within the first."""
    order = []
    for chain, Z, T in chains:
        n = np.floor(T[0, 0])
        chain = chain.copy()
        chain[..., ix[2]] -= F32(n * pitch)
        order.append((chain, Z, T - n))
    order.sort(key=lambda c: c[2][0, 0])
    return order


def _gap_sides(order, q, ix, pitch):
    """The sides of the gap after chain `q` of `order`: its own last column,
    and the first of the next, a pitch on where that is the first chain again."""
    chain, Z, T = order[q]
    nxt = order[(q + 1) % len(order)]
    shift = 1.0 if q + 1 == len(order) else 0.0
    L = _side(chain, Z, T, -1)
    R = _side(nxt[0], nxt[1], nxt[2], 0, shift, pitch, ix)
    return L, R


def traverse(grid, xr_cut, factor=1, untwist=0, cache=None):
    """One structured sheet of the cut through `grid`, as a 2D Block.

    `cache` maps id(block) to the block's crossings of this cut, reused
    where present and filled in where not."""
    cache = {} if cache is None else cache
    xr_cut = np.asarray(xr_cut, dtype=float)
    xr_ext = ember.cut._extend_ends(xr_cut, ember.cut._CUT_EXTEND)

    patches, ragged, partial, touched = [], [], [], []
    for bid, block in enumerate(grid):
        if not ember.cut._cut_reaches_block(xr_ext, block):
            continue
        ps, status, crossings = block_patches(
            block, xr_ext, crossings=cache.get(id(block))
        )
        cache[id(block)] = crossings
        if status == "miss":
            continue
        touched.append(block)
        if status == "ragged":
            ragged.append((block, crossings))
            partial += ps
        patches += ps
    if not touched:
        raise ValueError("The cut does not cross the grid.")
    if len({b.Nb for b in touched}) > 1:
        raise ValueError("The cut crosses blocks of different blade counts.")
    tmpl = touched[0]
    pitch = float(tmpl.pitch)
    ix = [tmpl._data_inds[k] for k in ("x", "r", "t")]
    xr_nd = np.ascontiguousarray(xr_ext / tmpl.L_ref)

    # No block crossed endwall to endwall: try the rows round the pitch
    if not patches:
        sheet = _rings(ragged, ix, pitch, xr_nd)
        if sheet is not None:
            T = sheet[..., ix[2]].astype(float) / pitch
            return _finish(
                tmpl, _roll_to_start(sheet, T, ix, pitch), ix, pitch, untwist
            )

    chains, tol = stitch(patches, ix, pitch)
    chains = [orient(c, ix, xr_nd, pitch) for c in chains]

    tri = _triangles(ragged, ix, pitch, xr_nd) if ragged else None
    if tri is not None:
        if tri["status"] != 0:
            raise ValueError("The cut's triangles are not a manifold surface.")
        rings = not chains
        if (rings and (tri["chi"] != 0 or len(tri["loops"]) != 2)) or (
            not rings and tri["chi"] != len(tri["loops"])
        ):
            raise ValueError(
                "The cut is not a blade-free annulus: it meets a blade or other "
                "solid, or the grid's periodic pairs are not snapped (see "
                "Grid.snap_periodic)."
            )

    if not chains:
        L, R = _seam(tri, ix, pitch)
        hole = _fill(tri, L, R, factor, ix, pitch)
        sheet = hole
        T = hole[..., ix[2]].astype(float) / pitch
        return _finish(tmpl, _roll_to_start(sheet, T, ix, pitch), ix, pitch, untwist)

    order = _order_chains(chains, ix, pitch)
    if len({c[0].shape[0] for c in order}) > 1:
        raise ValueError(
            "The cut's pieces have different numbers of spanwise nodes: "
            "a non-matching interface."
        )

    pieces = []
    for q, (chain, _, _) in enumerate(order):
        pieces.append(chain)
        L, R = _gap_sides(order, q, ix, pitch)
        if _side_match(L["d"], R["d"], ix, pitch, tol) is not None:
            continue
        if tri is None:
            raise ValueError(
                "The cut does not close round the pitch: it meets a blade or "
                "other solid, which structured_multiblock can cut."
            )
        partial.append(_fill(tri, L, R, factor, ix, pitch))
        pieces.append(partial[-1][:, 1:-1])
    if tri is not None:
        _check_covered(tri, partial, ix, pitch, xr_nd)
    first = order[0][0][:, :1].copy()
    first[..., ix[2]] += F32(pitch)
    sheet = np.concatenate(pieces + [first], axis=1)
    T = sheet[..., ix[2]].astype(float) / pitch
    # A chain that closed on itself repeats its first column at the end
    if np.abs(T[:, -1] - T[:, -2]).max() < 1e-6:
        sheet, T = sheet[:, :-1], T[:, :-1]
    if _side_match(sheet[:, -1], sheet[:, 0], ix, pitch, tol) != 1:
        raise ValueError(
            "The cut does not close round the pitch: it meets a blade or other "
            "solid, which structured_multiblock can cut."
        )
    return _finish(tmpl, _roll_to_start(sheet, T, ix, pitch), ix, pitch, untwist)


def _untwist(sheet, ix, pitch, factor):
    """Every row slid round to start at the hub's first theta, its intervals
    split `factor` ways, and the data interpolated by monotone cubics."""
    sheet = np.asfortranarray(sheet, dtype=F32)
    n, m, nvar = sheet.shape
    tn = np.asfortranarray(sheet[..., ix[2]] / F32(pitch), dtype=F32)
    out = np.empty((n, factor * (m - 1) + 1, nvar), dtype=F32, order="F")
    ember.fortran.slide_rows(tn, sheet, tn[0, 0], F32(pitch), ix[2] + 1, factor, out)
    return out


def _finish(tmpl, sheet, ix, pitch, untwist):
    """The sheet as a 2D Block, untwisted at `untwist` times the theta
    density if that is not zero."""
    if untwist:
        sheet = _untwist(sheet, ix, pitch, int(untwist))
    out = tmpl.empty(shape=sheet.shape[:2])
    out._data = np.asfortranarray(sheet, dtype=F32)
    return out


def _spans(piece, a, b, ix, pitch, tol):
    """Whether a piece has sides on both `a` and `b`, any way round."""
    sides = [v for S in _sides(piece) for v in (S, S[::-1])]
    return any(_side_match(a, S, ix, pitch, tol) is not None for S in sides) and any(
        _side_match(b, S, ix, pitch, tol) is not None for S in sides
    )


def _across(Ld, Rd, extra, sc, ix, pitch, tol):
    """Whether solid lies across a gap: both sides on solid faces in every
    row, but those that a separate piece spans from one side to the other,
    as a tip gap's piece spans the gap over a blade's tip."""
    open_rows = np.nonzero((Ld[:, sc] < 0.5) | (Rd[:, sc] < 0.5))[0]
    if open_rows.size == 0:
        return True
    if np.any(np.diff(open_rows) != 1):
        return False
    a, b = Ld[open_rows], Rd[open_rows]
    return any(_spans(e, a, b, ix, pitch, tol) for e in extra)


def multiblock(grid, xr_cut, factor=1, untwist=0):
    """The cut through every blade row of `grid` that it meets, as a list of
    2D sheets: see :func:`_row_multiblock`, which cuts one row."""
    rows = grid.rows if isinstance(grid, ember.grid.Grid) else [grid]
    xr_cut = np.asarray(xr_cut, dtype=float)
    sheets, missed = _rows_multiblock(rows, xr_cut, factor, untwist)
    if not sheets:
        # A cut lying exactly on a face the grid ends at, as its inlet,
        # outlet or an endwall, can have no node on its negative side: nodes
        # on the cut count as positive, so where the rest of the block is too
        # nothing changes sign. Run the other way, the rest is negative and
        # the face is cut. Only a cut that misses everything is tried again,
        # so one on an interface between blocks, which the block one side or
        # the other always crosses, comes out as it did; the sheets of the
        # cut run the other way are turned back to run along the cut given.
        back, _ = _rows_multiblock(rows, xr_cut[::-1], factor, untwist)
        sheets = [_rows_reversed(sheet) for sheet in back]
    if not sheets:
        raise missed
    return sheets


def _rows_multiblock(rows, xr_cut, factor, untwist):
    """The sheets of every row the cut crosses, and the error of the last
    row it missed."""
    sheets, missed = [], None
    xr_ext = ember.cut._extend_ends(xr_cut, ember.cut._CUT_EXTEND)
    for row in rows:
        row = same_variables(b for b in row if ember.cut._cut_reaches_block(xr_ext, b))
        try:
            sheets += _row_multiblock(row, xr_cut, factor, untwist)
        except ValueError as exc:
            if "does not cross" not in str(exc):
                raise
            missed = exc
    return sheets, missed


def _rows_reversed(sheet):
    """A sheet with its axis 0 the other way round, theta still rising on
    axis 1."""
    out = sheet.empty(shape=sheet.shape)
    out._data = np.asfortranarray(sheet._data[::-1])
    return out


def _endwall_axis(block):
    """The one axis whose faces at both ends no open patch touches, as the
    span's hub and casing faces; None unless there is exactly one."""
    touched = set()
    for patch in block.patches:
        if isinstance(patch, _OPEN):
            lim = patch.ijk_lim_abs
            touched.update((o, lim[o][0]) for o in range(3) if lim[o][0] == lim[o][1])
    axes = [
        o
        for o in range(3)
        if (o, 0) not in touched and (o, block.shape[o] - 1) not in touched
    ]
    return axes[0] if len(axes) == 1 else None


def _span_patch(block, xr_ext, dist=None):
    """The cut on a block's lines along its span: the data where each crosses,
    if every one crosses exactly once; "miss" where the cut misses the block;
    None otherwise. One pass of the axis_crossing kernel."""
    s = _endwall_axis(block)
    if s is None:
        return None
    dist = _distance(xr_ext, block) if dist is None else dist
    a, b, (na, nb, c0) = dist
    n1, n2 = (block.shape[x] for x in range(3) if x != s)
    out = np.empty((n1, n2, block._data.shape[-1]), dtype=F32, order="F")
    cnt = np.empty((n1, n2), dtype=np.int32, order="F")
    n_pos, n_min, n_max = ember.fortran.axis_crossing(
        a,
        b,
        na,
        nb,
        c0,
        np.asfortranarray(block._data, dtype=F32),
        s + 1,
        out,
        cnt,
        np.empty_like(cnt),
        np.empty(block.shape[:2], dtype=np.int8, order="F"),
    )
    if n_pos == 0 or n_pos == a.size:
        return "miss"
    return out if n_min == n_max == 1 else None


def _along_span(grid, xr_ext, dists):
    """The patches of a cut that every block it reaches crosses exactly once
    along its span, as a blade-to-blade cut is, or None. A block crossed any
    other way stops the search at once, so a traverse plane costs one pass.
    Each block's distance to the cut is kept in `dists`, by id(block)."""
    patches, tmpl = [], None
    for block in grid:
        if not ember.cut._cut_reaches_block(xr_ext, block):
            continue
        dists[id(block)] = _distance(xr_ext, block)
        got = _span_patch(block, xr_ext, dists[id(block)])
        if got is None:
            return None
        if isinstance(got, np.ndarray):
            patches.append(got)
            tmpl = tmpl or block
    return (patches, tmpl) if patches else None


def _short_of_a_pitch(sheets, untwist):
    """`sheets`, unless they are one sheet short of a pitch and `untwist` is
    asked of it, which cannot be: there is no pitch to slide its rows round."""
    if untwist and len(sheets) == 1:
        raise ValueError(
            "The cut ends on solid faces short of a pitch, so its rows cannot "
            "be slid round it: cut with untwist=0."
        )
    return sheets


def _row_multiblock(grid, xr_cut, factor=1, untwist=0):
    """The cut through `grid` as a list of 2D sheets, from the grid's lines.

    One sheet where traverse makes one. Otherwise its pieces: the exact
    patches, each marking the nodes it has on a solid face, stitched into
    chains. Chains with fewer rows than the longest, as a tip gap's, are
    sheets of their own. The rest are ordered round the pitch, and the gap
    after each is joined where the sides match, left where the solid lies
    across it, and filled from the triangles of the ragged blocks otherwise,
    as traverse fills a hole. A solid lies across a gap whose sides are both
    on solid faces, as at an H-mesh blade or cusp or either side of a blade
    inside an O-grid, but for the rows a separate piece spans, as over a
    blade's tip. Told by the faces rather than by where the sides lie: a
    gap left by periodic faces that do not match lies just as a solid's
    would, and is refused rather than dropped.
    The chains are split into sheets at each solid.

    `untwist` slides the rows of a sheet that runs round the pitch, as
    traverse does; one sheet short of a pitch is then refused, and several
    sheets are returned unslid.
    """
    xr_cut = np.asarray(xr_cut, dtype=float)
    xr_ext = ember.cut._extend_ends(xr_cut, ember.cut._CUT_EXTEND)

    # Blade-to-blade: every block crossed once along its span, nothing to fill
    dists = {}
    span = _along_span(grid, xr_ext, dists)
    if span is not None:
        patches, tmpl = span
        pitch = float(tmpl.pitch)
        ix = [tmpl._data_inds[k] for k in ("x", "r", "t")]
        xr_nd = np.ascontiguousarray(xr_ext / tmpl.L_ref)
        chains = stitch(patches, ix, pitch)[0] if len(patches) > 1 else patches
        chains = [_orientation(c, ix, xr_nd, pitch) for c in chains]
        return _short_of_a_pitch(
            [_finish(tmpl, c, ix, pitch, 0) for c in chains], untwist
        )

    # The crossings of every block the cut reaches, and how each is crossed
    touched, cache, statuses = [], {}, []
    for block in grid:
        if not ember.cut._cut_reaches_block(xr_ext, block):
            continue
        _, status, crossings = block_patches(
            block, xr_ext, span_lines=True, dist=dists.get(id(block))
        )
        cache[id(block)] = crossings
        if status != "miss":
            touched.append(block)
            statuses.append(status)
    if not touched:
        raise ValueError("The cut does not cross the grid.")

    # One sheet where traverse makes one; never where every block is crossed
    # along its span lines, as a blade-to-blade cut is
    refused = None
    if any(s != "span" for s in statuses):
        try:
            return [traverse(grid, xr_cut, factor, untwist, cache)]
        except ValueError as exc:
            refused = exc

    # The exact patches again, now marking their nodes on solid faces
    patches, ragged, partial = [], [], []
    for block in touched:
        crossings = cache[id(block)]
        ps, status, _ = block_patches(
            block, xr_ext, solid=True, span_lines=True, crossings=crossings
        )
        patches += ps
        if status == "ragged":
            ragged.append((block, crossings))
            partial += ps
    if not patches:
        raise refused
    tmpl = touched[0]
    pitch = float(tmpl.pitch)
    ix = [tmpl._data_inds[k] for k in ("x", "r", "t")]
    xr_nd = np.ascontiguousarray(xr_ext / tmpl.L_ref)
    sc = patches[0].shape[-1] - 1

    chains, tol = stitch(patches, ix, pitch)
    chains = [orient(c, ix, xr_nd, pitch) for c in chains]
    # With every block crossed cleanly there is nothing to fill: the chains,
    # each exact, are the cut, however they lie
    if not ragged:
        return _short_of_a_pitch(
            [_finish(tmpl, c[0][..., :sc], ix, pitch, 0) for c in chains], untwist
        )
    tri = _triangles(ragged, ix, pitch, xr_nd)

    n_main = max(c[0].shape[0] for c in chains)
    extra = [c[0] for c in chains if c[0].shape[0] != n_main]
    order = _order_chains([c for c in chains if c[0].shape[0] == n_main], ix, pitch)

    # What lies across the gap after each chain
    gaps = []
    for q in range(len(order)):
        L, R = _gap_sides(order, q, ix, pitch)
        if _side_match(L["d"], R["d"], ix, pitch, tol) is not None:
            gaps.append(None)
        elif _across(L["d"], R["d"], extra, sc, ix, pitch, tol):
            gaps.append("solid")
        elif tri is None:
            raise ValueError(
                "A gap between the cut's pieces is neither fluid nor a solid: "
                "are the grid's periodic pairs snapped? See Grid.snap_periodic."
            )
        else:
            L["d"], R["d"] = L["d"][:, :sc], R["d"][:, :sc]
            partial.append(_fill(tri, L, R, factor, ix, pitch))
            fill = partial[-1][:, 1:-1]
            gaps.append(np.concatenate([fill, np.zeros((*fill.shape[:2], 1), F32)], -1))
    _check_covered(tri, partial, ix, pitch, xr_nd)

    # Each sheet runs from one solid to the next, or once round the pitch
    solid = [q for q, g in enumerate(gaps) if isinstance(g, str)]
    sheets, pieces = [], []
    q0 = solid[-1] + 1 if solid else 0
    for s in range(len(order)):
        q = (q0 + s) % len(order)
        wrap = F32(pitch if solid and q < q0 else 0.0)
        for piece in (order[q][0], gaps[q]):
            if piece is None or isinstance(piece, str):
                continue
            piece = piece.copy()
            piece[..., ix[2]] += wrap
            pieces.append(piece)
        if isinstance(gaps[q], str):
            sheets.append(np.concatenate(pieces, axis=1))
            pieces = []
    if not solid:
        first = order[0][0][:, :1].copy()
        first[..., ix[2]] += F32(pitch)
        sheets.append(np.concatenate(pieces + [first], axis=1))
        # The one sheet round the pitch, which can be slid round it
        closed = _finish(tmpl, sheets[0][..., :sc], ix, pitch, untwist)
        return [closed] + [_finish(tmpl, s[..., :sc], ix, pitch, 0) for s in extra]
    return _short_of_a_pitch(
        [_finish(tmpl, s[..., :sc], ix, pitch, 0) for s in sheets + extra], untwist
    )
