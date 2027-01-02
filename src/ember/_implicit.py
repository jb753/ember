"""The linear equations of the implicit solver, on the nodes of a multi-block grid.

:class:`Equations` holds what :class:`~ember.implicit.ImplicitSolver` needs
between steps, and :class:`TransportEquations` the same for fields that the flow
carries. The flow stays in the blocks, whose own kernels give the residual.
Only here are nodes that meet at a join one node, and the compiled code that solves
for the change at every node is ``_implicit_c/implicit.c``, called through ctypes.

Terms used here and in the C:

* a *place* is a node of a block, counted through one block after another, and a
  *node* is all the places that a periodic or block join makes one;
* a *chunk* is up to eight nodes that are solved for at once: regular ones are a
  stretch of a grid line, the others any eight nodes on joins or cusps that are no
  neighbours of each other;
* a *lane* is a position in a chunk, eight times its number plus where it is in it;
* a *link* is the area between two neighbouring nodes, among 26 round each.

The two sides of a cusp stay two nodes, as the flow may slip along it. Each has a
link to the other, of the area that the cusp's faces give the node.
"""

import ctypes
import sysconfig
from pathlib import Path

import numpy as np

import ember.fortran
from ember.grid import _SF2_MAX, DivergenceError

_NAME = "_implicit_kernels" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
_PATH = Path(__file__).with_name(_NAME)
_lib = ctypes.CDLL(str(_PATH)) if _PATH.exists() else None

_path = Path(__file__).with_name(_NAME.replace("implicit", "transport"))
_transport_lib = ctypes.CDLL(str(_path))
for _name in ("block_len", "entries", "reverse"):
    getattr(_transport_lib, _name).restype = ctypes.c_int64
_transport_lib.step.restype = ctypes.c_double

_LONG = "collect merge face project rows number lines apart stretches targets rhs share"
if _lib is not None:
    for _name in (_LONG + " compact places").split():
        getattr(_lib, _name).restype = ctypes.c_int64
    _lib.step.restype = ctypes.c_double

_DROPPED = -(2**31)  # Mark of a link to a node that is in no group
_N_RUN = 256  # Runs of regular chunks that threads take in turns
_N_COLOUR = 500  # Rows from which a coarse level is solved by all threads
_N_COARSEST = 60  # Rows at which no coarser level is made
_N_CYCLE = 2  # Of each step of a transported field, which by one lags the flow where
# cells stretch a lot across a duct
_ORDER = np.array([0, 4, 1, 5, 2, 6, 3, 7])  # When each lane of a chunk is solved

_PTR = ctypes.c_void_p
_INT = ctypes.c_int
_F32 = ctypes.c_float


def _fields(kind, names):
    return [(name, kind) for name in names.split()]


_SWEEPS = ("both", "forward", "backward")  # By number in the C


class _Level(ctypes.Structure):
    """``Lev`` of the C: a coarse level."""

    _fields_ = _fields(_INT, "n") + _fields(_PTR, "st nb M D Di g x b r em")


class _TransportLevel(ctypes.Structure):
    """``Level`` of the C of transport."""

    _fields_ = _fields(ctypes.c_int64, "n ncc") + _fields(
        _PTR, "st up nb g em cc M D Di x b r"
    )


class _TransportFine(ctypes.Structure):
    """``Fine`` of the C of transport."""

    _fields_ = (
        _fields(ctypes.c_int64, "nb N np nl njc")
        + _fields(_PTR, "shp p0 plane kind held g gst gp em rev jst jp tw te jc tm")
        + _fields(_PTR, "m K D Di b x r prog")
    )


class _Halves(ctypes.Structure):
    """``Half`` of the C: the blocks of a coarse level in half precision."""

    _fields_ = _fields(_PTR, "sl nl su nu Ml Mu unit")


class _Fine(ctypes.Structure):
    """``G`` of the C: the finest level."""

    _fields_ = (
        _fields(_INT, "nc")
        + _fields(ctypes.c_int64, "N")
        + _fields(_PTR, "h c off kl S A slot g iw hide ts te tw cs cp proj")
        + _fields(_PTR, "st x b Di wd r Om")
        + _fields(_F32, "ef unitA")
        + _fields(_INT, "nu njc nrt ntn")
        + _fields(_PTR, "ul ls uf jc sec ro rp jo jp cc ncc prog")
        + _fields(ctypes.c_int64, "ep")
        + _fields(_PTR, "jid jpl cpl cid")
        + _fields(ctypes.c_int64, "nj joff ncpl")
        + _fields(_PTR, "xj sj")
    )


_CHUNK = np.dtype(
    [(k, "i4") for k in ("reg", "m", "pl", "la", "lb", "ua", "ub", "off", "kl")]
    + [(k, "f4") for k in ("unit", "ur", "ue", "ug")]
    + [(k, "i4") for k in ("flag", "up1", "up2")]
    + [("e", "i8"), ("eu", "i8")],
    align=True,
)
_BLOCK = np.dtype(
    [(k, "i4") for k in ("ni", "nj", "nk")]
    + [("n0", "i8")]
    + [(k, np.uintp) for k in ["U", "P", "T", "R", "seg", "sp"]],
    align=True,
)
_LINK = np.dtype([("pl", "i4"), ("at", "i4"), ("S", "f4", 3)])


def available():
    """Whether the compiled code is there. See `_implicit_supported` in setup.py."""
    return _lib is not None


def _aligned(shape, dtype="f4", fill=0):
    """New array that starts on a cache line. `fill` of None leaves it as it is."""
    n_byte = int(np.prod(shape)) * np.dtype(dtype).itemsize
    # Zeros come from the system as such, and are not written here on one thread
    raw = (np.zeros if fill == 0 else np.empty)(n_byte + 128, "u1")
    start = -raw.ctypes.data % 64
    out = raw[start : start + n_byte].view(dtype)
    if fill:
        out.fill(fill)
    return out.reshape(shape)


def _guarded(n, guard, fill):
    """New aligned array with at least `guard` more numbers either side, all `fill`.

    The sweeps read eight neighbours at once, also those that a node at the edge of
    a block does not have. These get no weight, but must be there and be finite.
    """
    guard = (guard + 15) // 16 * 16
    return _aligned(n + 2 * guard, fill=fill)[guard : guard + n]


def _address(array, first=0):
    """Address of an array, or of item `first` of it."""
    return array.__array_interface__["data"][0] + int(first) * array.itemsize


def _at(array, first):
    """Pointer to item `first` of an array."""
    return _PTR(_address(array, first))


def _convert(arg):
    if isinstance(arg, np.ndarray):
        return arg.ctypes.data_as(_PTR)
    if isinstance(arg, (bool, int, np.integer)):
        return ctypes.c_int64(int(arg))
    if isinstance(arg, (float, np.floating)):
        return _F32(arg)
    return arg


def _call(name, *args, lib=_lib):
    """Call a function of the C, whose reals are single and whose integers are 64-bit."""
    return getattr(lib, name)(*map(_convert, args))


def _check(ok, what):
    if not ok:
        raise RuntimeError(f"Implicit equations: {what}.")


def _part(array, i):
    """Pointer to a structure of a ctypes array."""
    return ctypes.byref(array, i * ctypes.sizeof(array._type_))


def _kinetic(cons, r):
    """Twice the kinetic energy per volume times density, of rows of the flow."""
    return cons[:, 1] ** 2 + cons[:, 2] ** 2 + (cons[:, 3] / r) ** 2


def _fortran(array):
    return np.asfortranarray(array, "f4")


def merge_nodes(grid):
    """Number the nodes of a grid, one for all places that are joined.

    Returns
    -------
    tuple of array
        Node of each place; first place of each node; places of each node, as how
        many, where they start in the list that is last, and that list.
    """
    start = np.cumsum([0] + [b.size for b in grid])
    comm = grid.connectivity.periodic._get_communicator()

    def flat(i_block, ijk):
        shape = grid[i_block].shape
        ijk = tuple(ijk.T.astype(int) - 1)
        return start[i_block] + np.ravel_multi_index(ijk, shape, order="F")

    one, two = [np.empty(0, "i4")], [np.empty(0, "i4")]
    for (b, i), ((c, o), _) in comm.pairs.items() if comm is not None else ():
        one.append(flat(b, comm.ijk_node_flat[b, i]))
        two.append(flat(c, comm.ijk_node_flat[c, o]))
    one, two = (np.concatenate(x).astype("i4") for x in (one, two))

    n_place = int(start[-1])
    ids, first, many, copies = (np.empty(n_place, "i4") for _ in range(4))
    copies_at = np.empty(n_place + 1, "i8")
    n = _call("merge", n_place, one.size, one, two, ids, first, many, copies_at, copies)
    return (
        ids,
        first[:n].copy(),
        many[:n].copy(),
        copies_at[: n + 1].copy(),
        copies,
    )


def cusp_links(grid, ids, n):
    """The node across a cusp from each, and the area between them.

    Parameters
    ----------
    grid : Grid
    ids : array
        Node of each place.
    n : int
        Number of nodes.

    Returns
    -------
    twin : array (n,)
        A place of the node on the other side, or -1 if off any cusp.
    area : array (n, 3)
        Area of the cusp's faces that is the node's, a quarter of each, into it.
        Both sides take the mean of the two, as what leaves one enters the other.
    """
    twin = np.full(n, -1, "i4")
    area = np.zeros((n, 3), "f4")
    start = 0
    for block in grid:
        place = start + np.arange(block.size).reshape(block.shape, order="F")
        start += block.size
        (i0, i1), (j0, j1) = block.i_cusp, block.j_cusp
        if not i0:
            continue
        dA = block.dAk_nd[:, i0 - 1 : i1 - 1, j0 - 1 : j1 - 1]
        dA = np.moveaxis(0.125 * (dA[..., 0] + dA[..., -1]), 0, -1)
        share = np.zeros((i1 - i0 + 1, j1 - j0 + 1, 3), "f4")
        for i in (slice(None, -1), slice(1, None)):
            for j in (slice(None, -1), slice(1, None)):
                share[i, j] += dA
        lo, hi = (place[i0 - 1 : i1, j0 - 1 : j1, k] for k in (0, -1))
        np.add.at(area, ids[lo], share)
        np.subtract.at(area, ids[hi], share)
        twin[ids[lo]] = hi
        twin[ids[hi]] = lo
    return twin, area


class Equations:
    """Implicit equations for the change of the flow in a step, and their solution.

    Set up once for a grid. A step is then :meth:`update_timestep` and
    :meth:`update_matrix` if the matrix is to be new, :meth:`update_rhs`,
    :meth:`solve` and :meth:`add`.
    """

    def __init__(self, grid, *, inviscid, sf4, sf2, dampin, ef=0.05, slope=2.0):
        """Set up the equations of a grid.

        Parameters
        ----------
        grid : Grid
            Holds the flow, which is left alone but for the part of it through walls.
        inviscid : bool
            Leave viscous terms out of the matrix.
        sf4, sf2 : float
            Smoothing factors, as :meth:`ember.grid.Grid.smooth` has them, a step.
        dampin : float
            Limit on large changes, as :attr:`ember.solver.Solver.dampin`.
        ef : float
            Least speed of the upwinding in the matrix, over the fastest wave's.
        slope : float
            Factor on turbulent viscosity in the matrix, for the change of the
            stress, and not the stress, with shear.
        """
        self.blocks = list(grid)
        self.viscous = not inviscid
        self.sf4, self.sf2, self.dampin, self.slope = sf4, sf2, dampin, slope
        shape = np.array([b.shape for b in self.blocks], "i4")

        self.ids, self.first, self.many, copies_at, copies = merge_nodes(grid)
        self.n = self.first.size
        twin, cusp_area = cusp_links(grid, self.ids, self.n)
        self.off_line = ((self.many > 1) | (twin >= 0)).astype("u1")

        # Numbers by place are padded, for sets of them not to share cache lines
        n_place = self.ids.size
        self.n_stride = (n_place + 64 + 1023) // 1024 * 1024 + 80
        self.node0 = np.cumsum([0] + [b.size for b in self.blocks]).astype("i8")
        self.cell0 = np.cumsum([0] + [b.vol_nd.size for b in self.blocks]).astype("i8")
        self.r_place = _aligned(self.n_stride, fill=1)
        self.r_place[:n_place] = np.concatenate(
            [np.asarray(b.r_nd).ravel(order="F") for b in self.blocks]
        )
        self.r_node = self.r_place[self.first]
        self.Omega = [float(b.Omega_nd) for b in self.blocks]

        self._set_up_walls(shape)
        links = self._set_up_links(shape, copies_at, copies, twin, cusp_area)
        self._set_up_levels(links["st"], links["nb"])
        self._set_up_chunks(shape, links, copies_at, copies)
        self._set_up_targets()
        self._set_up_join_rows()
        self._set_up_threads(shape)
        self._set_up_flow()
        self._set_up_struct(ef)
        self._remove_flow_through_walls()

    def _by_lane(self, values, dtype="f4", fill=0):
        out = _aligned(self.sn.size, dtype, fill)
        used = self.sn >= 0
        out[used] = np.asarray(values)[self.sn[used]]
        return out

    def _remove_flow_through_walls(self):
        for i, block in enumerate(self.blocks):
            node = self.ids[self.node0[i] : self.node0[i + 1]]
            wall = np.flatnonzero(self.i_wall[node] >= 0)
            cons = block.conserved_nd.reshape(-1, 5, order="F")
            old = cons[wall].copy()
            r = self.r_node[node[wall]]
            wheel = self.Omega[i] * old[:, 0] * r
            mom = np.stack([old[:, 1], old[:, 2], old[:, 3] / r - wheel], 1)
            proj = self.proj[self.i_wall[node[wall]]]
            mom = np.einsum("nxy,ny->nx", proj, mom)
            new = old.copy()
            new[:, 1:3] = mom[:, :2]
            new[:, 3] = r * (mom[:, 2] + wheel)

            # Density and internal energy stay
            new[:, 4] += 0.5 * (_kinetic(new, r) - _kinetic(old, r)) / old[:, 0]
            cons[wall] = new  # In place, as `cons` is a view
            block.update_cached_conserved()

    def _set_up_chunks(self, shape, links, copies_at, copies):
        """Put the nodes in chunks and pack what the sweeps read, chunk by chunk."""
        n, ids = self.n, self.ids
        # Taken out of `links`, for the last hold on them to go once they are packed:
        # they are larger than all that is made of them
        st, nb, link, axial = (links.pop(k) for k in ("st", "nb", "link", "axial"))

        # Regular chunks, then those off the lines, by colour
        sn = np.empty(8 * (ids.size + 1), "i4")
        self.line_chunk = np.empty(int((shape[:, 1] * shape[:, 2]).sum()) + 1, "i4")
        n_reg = _call(
            "lines", len(shape), shape, ids, self.off_line, sn, self.line_chunk
        )
        colour = np.empty(n, "i4")
        n_colour = _call("colour", n, st, nb, self.off_line, colour)
        _check(n_colour >= 0, "nodes on joins have too many neighbours to colour")
        self.colour_chunk = np.empty(n_colour + 1, "i4")
        n_off = _call(
            "apart", n, n_colour, colour, _at(sn, 8 * n_reg), self.colour_chunk
        )
        self.colour_chunk += n_reg
        self.n_reg, self.n_chunk = n_reg, n_reg + n_off
        self.sn = sn = sn[: 8 * self.n_chunk].copy()
        used = np.flatnonzero(sn >= 0)
        self.lane = lane = np.empty(n, "i4")
        lane[sn[used]] = used
        rank = lane.copy()
        regular = lane < 8 * n_reg
        rank[regular] = lane[regular] // 8 * 8 + _ORDER[lane[regular] % 8]

        # Once for sizes, then again to fill
        n_cell = int(self.cell0[-1])
        half = bool(_call("half_areas"))
        self.unit = links["most"] / 6e4 if half else 1.0
        size = np.zeros(4, "i8")
        column = np.empty(nb.size, "u1")
        self.chunks = np.empty(self.n_chunk, _CHUNK)
        args = (self.n_chunk, n_reg, sn, rank, self.first, st, nb, link, axial)
        args += (self.way_back, 3 * n_cell, self.i_wall, self.hidden)
        args += (links["ir2"], self.unit, column, self.chunks, size)
        _call("pack", *args, None, None, None, None, None)
        self.S = _aligned(48 * int(size[0]), "i1" if half else "f4", 0)
        self.A = _aligned(8 * int(size[0]), "f2" if half else "f4", None)
        off = np.empty(size[1] + 8, "i4")
        self.cells_of = np.empty(size[2] + 8, "i4")
        self.slot = np.empty(8 * size[0], "u1")
        _call("pack", *args, self.S, self.A, off, self.cells_of, self.slot)
        del args, st, nb, link, axial, self.way_back
        n_index = _call("share", self.n_chunk, n_reg, self.chunks, off, int(size[1]))
        self.off = off[: n_index + 8].copy()
        del off
        self.n_index = n_index

        own = sn[8 * n_reg :]
        self.copy_at = np.empty(own.size + 1, "i4")
        self.copy = np.empty(int(self.many[own[own >= 0]].sum()), "i4")
        _call("copies", own.size, own, copies_at, copies, self.copy_at, self.copy)

        # Stretches of each block with places and lanes both in a row
        self.stretch, self.plane_stretch = [], []
        room = np.empty(3 * (int(shape.prod(1).max()) + 1), "i4")
        for i, b in enumerate(self.blocks):
            k = _call("stretches", b.size, b.ni, _at(ids, self.node0[i]), lane, room)
            self.stretch.append(room[: 3 * k + 3].copy())
            planes = np.arange(b.nk + 1) * b.ni * b.nj
            planes = np.searchsorted(self.stretch[-1][:-3:3], planes)
            self.plane_stretch.append(planes.astype("i4"))

    def _set_up_flow(self):
        """Room for the state, the change and the matrix, and properties of the gas."""
        nc, blocks = self.n_chunk, self.blocks
        # As far as a neighbour can be: a plane, a line and a chunk away
        guard = max(b.ni * (b.nj + 1) for b in blocks) + 16
        self.state = _guarded(11 * self.n_stride, guard, fill=1)
        self.x = _guarded(7 * self.n_stride, guard, fill=0)
        self.b = _aligned(5 * 8 * nc)
        self.Di = _aligned(248 * nc)
        self.drag = _aligned(8 * nc)
        self.dt = _aligned(8 * nc, fill=1)
        self.weight = _aligned(8 * nc)
        n_strength = 3 * int(self.cell0[-1]) + 16
        self.strength = _guarded(n_strength, 16, fill=0) if self.viscous else None
        # Speed of sound, and du/dP and du/drho each with the other held, of one block
        # at a time; and the viscosity by place
        most = max(b.size for b in blocks)
        self.gas = np.empty((3, most), "f4")
        self.mu = _aligned(self.n_stride) if self.viscous else None

        self.table = np.zeros(len(blocks), _BLOCK)
        for i, b in enumerate(blocks):
            row = self.table[i]
            row["ni"], row["nj"], row["nk"] = b.shape
            row["n0"] = self.node0[i]
            row["seg"] = _address(self.stretch[i])
            row["sp"] = _address(self.plane_stretch[i])

        # Planes of all blocks, from the largest, as threads take them
        order = np.argsort([-b.ni * b.nj for b in blocks], kind="stable")
        self.planes = np.array(
            [(i, k) for i in order for k in range(blocks[i].nk)], "i4"
        )
        most = max(b.ni * b.nj for b in blocks)
        self.n_scratch = (5 * most + 127) // 64 * 64
        n_thread = _call("threads")
        self.scratch = _aligned(self.n_scratch * n_thread, fill=None)

    def _set_up_join_rows(self):
        """The nodes that chunks off the lines read, each a row of eight numbers."""
        n_own = 8 * (self.n_chunk - self.n_reg)
        self.join_off = int(self.chunks["off"][self.n_reg]) if n_own else 0
        k = int(self.n_index) - self.join_off if n_own else 0
        self.join_id = np.empty(k + 8, "i4")
        place = np.empty(n_own + min(k, self.n) + 8, "i4")
        self.n_join = _call(
            "compact",
            n_own // 8,
            self.chunks[self.n_reg :],
            k,
            _at(self.off, self.join_off),
            self.ids,
            self.n,
            np.empty(self.n, "i4"),
            self.join_id,
            place,
        )
        self.join_place = place[: self.n_join + 8].copy()
        self.x_join = _aligned(8 * self.n_join + 64)
        self.state_join = _aligned(8 * self.n_join + 64)
        self.own_place, self.own_id = (np.empty(self.copy.size + 1, "i4") for _ in "ab")
        self.n_own_place = _call(
            "places",
            n_own,
            self.copy_at,
            self.copy,
            self.n_stride,
            np.empty(self.n_stride, "i4"),
            self.own_place,
            self.own_id,
        )

    def _set_up_levels(self, st, nb):
        """Groups of nodes and the rows of links between them, level by level.

        From `st` and `nb`, the links of the nodes as rows, down to under 60 rows.
        Large levels are put in the order of their colours, for threads. `order` and
        `entry` have the new number of each row and link of the level in hand.
        """
        n, weight = self.n, np.ones(nb.size, "f4")
        order = entry = None
        st_new, nb_new = st, nb
        self.levels, self.colours = [], []
        while True:
            fine = not self.levels
            level = {"st": st_new, "nb": nb_new}
            if not fine:
                level["M"] = np.zeros(25 * nb.size + 8, "f4")
                level["D"], level["Di"] = (np.zeros(25 * n + 8, "f4") for _ in "ab")
                level["x"], level["b"], level["r"] = (
                    _aligned(8 * n + 8) for _ in "abc"
                )
            self.levels.append(level)
            if n < _N_COARSEST:
                break

            group = np.empty(n, "i4")
            st_open, nb_open = st, nb
            if fine:
                st_open, nb_open = np.empty(n + 1, "i4"), np.empty(nb.size + 1, "i4")
                _call("open_links", n, st, nb, self.hidden, st_open, nb_open)
                nb_open = nb_open[: st_open[-1]]
            ember.fortran.us_group(st_open, nb_open, group)
            m = _call("number", n, self.hidden if fine else None, group)
            if m > 0.8 * n:
                break

            to = np.empty(nb.size, "i4")
            st1, nb1 = np.empty(m + 1, "i4"), np.empty(nb.size, "i4")
            weight1 = np.empty(nb.size, "f4")
            scratch = (np.empty(k, "i4") for k in (m + 1, n, m))
            args = (n, st, nb, weight, group, m, _DROPPED, *scratch)
            n_link = _call("collect", *args, st1, nb1, weight1, to)
            nb1 = nb1[:n_link].copy()

            colour, k = np.zeros(m, "i4"), 0
            if m > _N_COLOUR:
                k = _call("colour", m, st1, nb1, None, colour)
                _check(k >= 0, "a coarse level has too many neighbours to colour")
            count = np.bincount(colour, minlength=k) if k else []
            self.colours.append(np.cumsum(np.r_[0, count]).astype("i4"))
            old = np.argsort(colour, kind="stable").astype("i4")
            order1 = np.empty(m, "i4")
            order1[old] = np.arange(m, dtype="i4")
            st_new, nb_new = np.empty(m + 1, "i4"), np.empty(n_link, "i4")
            entry1, to_new = np.empty(n_link, "i4"), np.empty(nb.size, "i4")
            _call("relabel", m, st1, nb1, order1, old, st_new, nb_new, entry1)
            _call("remap", nb.size, to, entry, entry1, order1, to_new)

            group = np.where(group >= 0, order1[group], -1).astype("i4")
            if order is not None:
                moved = np.empty(n, "i4")
                moved[order] = group
                group = moved
            level["g"], level["em"] = group, to_new
            if fine:
                back = np.empty(n_link, "i4")
                _call("reverse", m, st_new, nb_new, np.empty(m, "i4"), back)
                self.way_back = np.empty(nb.size, "u1")
                args = (nb.size, to_new, n_link, st_new, nb_new, back, self.way_back)
                _check(_call("wayback", *args) < 254, "a group has too many neighbours")
                del args, back
            st, nb, weight, n = st1, nb1, weight1[:n_link].copy(), m
            order, entry = order1, entry1

        _check(len(self.levels) > 1, "the grid is too small to group its nodes")
        # Only the groups of the finest level are read again, not its links
        self.levels[0] = {"st": self.levels[0]["st"], "g": self.levels[0]["g"]}
        self.sizes = [level["st"].size - 1 for level in self.levels]
        self.halves = []
        for level, m in zip(self.levels[1:], self.sizes[1:]):
            lo, up = (np.empty(m + 1, "i4") for _ in "ab")
            nb_lo, nb_up = (np.zeros(level["nb"].size + 8, "i4") for _ in "ab")
            _call("split", m, level["st"], level["nb"], lo, nb_lo, up, nb_up)
            nb_lo, nb_up = nb_lo[: lo[-1] + 8].copy(), nb_up[: up[-1] + 8].copy()
            blocks = (_aligned(25 * int(k[-1]) + 16, "u2") for k in (lo, up))
            self.halves.append((lo, nb_lo, up, nb_up, *blocks, np.zeros(m, "f4")))

    def _set_up_links(self, shape, copies_at, copies, twin, cusp_area):
        """The links of each node, with area and the cells round it if along a line."""
        n, n_cell = self.n, int(self.cell0[-1])
        ir2 = (1 / self.r_node**2).astype("f4")
        room = 26 * n + 38 * int(self.off_line.sum())
        st, nb = np.empty(n + 1, "i4"), np.empty(room, "i4")
        link, axial = np.empty(room, _LINK), np.empty((room, 6), "i4")
        most, n_axial = _F32(), ctypes.c_int64()
        i_block = np.repeat(np.arange(len(shape)), shape.prod(1)).astype("u2")
        args = (n, self.ids, shape, self.node0, self.cell0, self.across)
        args += (self.r_node, ir2, copies_at, copies, i_block, n_cell)
        args += (twin, cusp_area, st, link, nb, axial)
        k = _call("rows", *args, ctypes.byref(n_axial), ctypes.byref(most))
        _check(k > 0, "a node has too many neighbours")
        del self.across
        return {
            "st": st,
            "nb": nb[:k].copy(),
            "link": link[:k],
            "axial": axial,
            "ir2": ir2,
            "most": most.value,
        }

    def _set_up_struct(self, ef):
        """Everything the C reads, by address: the arrays must outlive this."""
        names = ["st", "nb", "M", "D", "Di", "g", "x", "b", "r", "em"]
        levels = self.levels[1:]
        self.c_levels = (_Level * len(levels))(
            *[
                _Level(m, *[_convert(level.get(name)) for name in names])
                for level, m in zip(levels, self.sizes[1:])
            ]
        )
        self.c_halves = (_Halves * len(levels))(
            *[_Halves(*map(_convert, x)) for x in self.halves]
        )
        self.n_colour = np.array([x.size - 1 for x in self.colours] + [0], "i4")
        self.c_colours = (_PTR * (len(self.colours) + 1))(
            *[_address(x) for x in self.colours], None
        )
        arrays = {
            "h": ctypes.addressof(self.c_halves),
            "c": self.chunks,
            "off": self.off,
            "kl": self.cells_of,
            "S": self.S,
            "A": self.A,
            "slot": self.slot,
            "g": self.group,
            "iw": self.wall_lane,
            "hide": self.hidden_lane,
            "ts": self.target_at,
            "te": self.target,
            "tw": self.target_wall,
            "cs": self.copy_at,
            "cp": self.copy,
            "proj": self.proj,
            "st": self.state,
            "x": self.x,
            "b": self.b,
            "Di": self.Di,
            "wd": self.drag,
            "r": self.r_lane,
            "Om": self.Omega_lane,
            "ul": self.plane_line,
            "ls": self.line_chunk,
            "uf": self.plane_first,
            "jc": self.colour_chunk,
            "sec": self.run_chunk,
            "ro": self.run_order,
            "rp": self.run_turn,
            "jo": self.join_order,
            "jp": self.join_turn,
            "cc": ctypes.addressof(self.c_colours),
            "ncc": self.n_colour,
            "prog": self.progress,
            "jid": self.join_id,
            "jpl": self.join_place,
            "cpl": self.own_place,
            "cid": self.own_id,
            "xj": self.x_join,
            "sj": self.state_join,
        }
        self.c_fine = _Fine(
            nc=self.n_chunk,
            N=self.n_stride,
            ef=ef,
            unitA=self.unit,
            nu=self.plane_first.size,
            njc=self.colour_chunk.size - 1,
            nrt=self.n_run_turn,
            ntn=self.n_join_turn,
            nj=self.n_join,
            joff=self.join_off,
            ncpl=self.n_own_place,
            **{
                k: _address(v) if isinstance(v, np.ndarray) else v
                for k, v in arrays.items()
            },
        )

    def _set_up_targets(self):
        """What each lane holds, and the blocks of the coarse matrix it adds to."""
        nc, n = self.n_chunk, self.n
        group = self.levels[0]["g"]
        self.wall_cell_lane = self.lane[self.wall_cell]
        self.wall_cell = self.first[self.wall_cell]
        self.wall_lane = self._by_lane(self.i_wall, "i4", -1)
        self.hidden_lane = self._by_lane(self.hidden, "i4")
        self.group = self._by_lane(group, "i4", -1)
        self.r_lane = self._by_lane(self.r_node, fill=1)
        self.many_lane = self._by_lane(self.many, fill=1)
        self.n_cell_lane = self._by_lane(self.n_cell_round, fill=1)
        Omega = np.empty(n, "f4")
        Omega[self.ids] = np.repeat(
            np.array(self.Omega, "f4"), [b.size for b in self.blocks]
        )
        self.Omega_lane = self._by_lane(Omega)

        self.wall_place = self.i_wall[self.ids]
        self.target_at = np.empty(8 * nc + 1, "i4")
        target, wall = (np.empty(40 * n, "i4") for _ in "ab")
        args = (nc, self.chunks, self.off, self.slot, group[self.ids])
        args += (self.wall_place, self.levels[1]["st"])
        k = _call("targets", *args, self.target_at, target, wall)
        self.target, self.target_wall = target[: k + 1].copy(), wall[: k + 1].copy()

    def _set_up_threads(self, shape):
        """Who does what, so that the result is the same on any number of threads."""
        nj, nk = shape[:, 1], shape[:, 2]
        self.plane_line = np.cumsum(np.r_[0, np.repeat(nj, nk)]).astype("i4")
        self.plane_first = np.concatenate([np.arange(k) == 0 for k in nk]).astype("i4")
        self.progress = np.zeros(16 * self.plane_first.size + 16, "i8")

        m, n_off = self.sizes[1], self.n_chunk - self.n_reg
        self.run_chunk, self.run_order, self.run_turn = (
            np.empty(_N_RUN + 1, "i4") for _ in range(3)
        )
        args = (self.n_reg, _N_RUN, m, self.group)
        self.n_run_turn = _call(
            "runs", *args, self.run_chunk, self.run_order, self.run_turn
        )
        self.join_order, self.join_turn = np.empty(n_off + 1, "i4"), np.empty(129, "i4")
        args = (n_off, m, _at(self.group, 8 * self.n_reg))
        self.n_join_turn = _call("turns", *args, self.join_order, self.join_turn)
        _check(self.n_run_turn > 0 and self.n_join_turn >= 0, "too many turns")

    def _set_up_walls(self, shape):
        """Areas across cells, walls and what they let through, and held nodes."""
        n, n_cell = self.n, int(self.cell0[-1])
        ni, nj, nk = (shape - 1).astype(int).T
        most = int(2 * (ni * nj + nj * nk + nk * ni).sum())
        open_face = np.ones(int((ni * nj * nk).max()), "f4")

        self.across = np.empty((n_cell + 1, 9), "f4")
        self.cell_shape = np.empty((n_cell, 3), "f4")
        self.n_cell_round = np.zeros(n, "i4")
        self.i_wall = np.full(n, -1, "i4")
        normal = np.zeros((min(n, 4 * most), 18))
        self.wall_cell, self.wall_area = (
            np.empty((most, 8), "i4"),
            np.empty((most, 4), "f4"),
        )
        n_wall, k = ctypes.c_int64(0), 0
        for i, b in enumerate(self.blocks):
            node, cell = _at(self.ids, self.node0[i]), int(self.cell0[i])
            dA = [_fortran(x) for x in (b.dAi_nd, b.dAj_nd, b.dAk_nd)]
            vol = _fortran(b.vol_nd)
            out = (self.across[cell:], self.cell_shape[cell:], self.n_cell_round)
            _call("cells", shape[i], *dA, vol, node, *out)
            for side, name in enumerate(("i1", "ni", "j1", "nj", "k1", "nk")):
                slip = _fortran(b.ijk_wall_conv[f"wall{name}"])
                stick = b.ijk_wall_visc[f"wall{name}"]
                stick = _fortran(stick) if self.viscous else open_face
                spin = _fortran(b.Omega_wall_nd[f"omega_wall{name}_nd"])
                args = (shape[i], side, dA[side // 2], vol, node, slip, stick, spin)
                args += (self.Omega[i], self.i_wall, ctypes.byref(n_wall), normal, k)
                k = _call("face", *args, self.wall_cell, self.wall_area)
        self.wall_cell = self.wall_cell[:k].copy()
        self.wall_area = self.wall_area[:k].copy()

        proj = np.empty((n_wall.value, 9), "f4")
        wall_node = np.empty(n_wall.value, "i4")
        k = _call("project", n, 1, normal, self.i_wall, wall_node, proj)
        self.proj = proj[:k].reshape(-1, 3, 3)

        # Nodes whose flow the boundary conditions set, which others see no change of
        self.hidden = np.zeros(n, "i4")
        for i, b in enumerate(self.blocks):
            for patch in (*b.patches.inlet, *b.patches.outlet, *b.patches.mixing):
                ijk = tuple(patch.get_ijk_node().reshape(-1, 3).T)
                place = np.ravel_multi_index(ijk, b.shape, order="F")
                self.hidden[self.ids[self.node0[i] + place]] = 1

    def add(self):
        """Add the change to the flow of every block."""
        args = (self.table, self.planes, len(self.planes))
        _call("add", *args, self.b, 8 * self.n_chunk)

    def damp(self, gain, rate, means):
        """Draw the flow to its running mean, which follows it by `rate` a step."""
        for block, mean in zip(self.blocks, means):
            _call("sfd", mean.size, gain, rate, block.conserved_nd, mean)

    def solve(self, sweep="both"):
        """Find the change of every node, by one multigrid cycle; return its norm.

        With `sweep` as "forward" or "backward" the other sweep of the two finest levels
        is left out, for two thirds of the time. A march is stable only if they
        alternate.
        """
        fine, part = ctypes.byref(self.c_fine), _SWEEPS.index(sweep)
        args = (fine, self.c_levels, len(self.levels), self.n, self.dampin)
        return _call("step", *args, part)

    def update_matrix(self, cfl):
        """Linearise about the flow as it is, for a CFL number."""
        for i, b in enumerate(self.blocks):
            place, cell = int(self.node0[i]), int(self.cell0[i])
            b.update_primitive()
            a, dudP, dudrho = (
                g[: b.size].reshape(b.shape, order="F") for g in self.gas
            )
            rho, u = b._rho_nd_uninit, b.u_nd
            b.fluid.get_a(rho, u, out=a)
            b.fluid.get_dudP_rho(rho, u, out=dudP)
            b.fluid.get_dudrho_P(rho, u, out=dudrho)
            args = (b.size, b.conserved_nd, b.P_nd, u, a, b.r_nd, dudP, dudrho)
            args += (self.n_stride, _at(self.state, place))
            _call("state", *args)
            if self.viscous:
                mu = self.mu[place : place + b.size].reshape(b.shape, order="F")
                b._fill_transport_nd(mu=mu)
                args = (*b.shape, self.cell_shape[cell:], b._mu_turb_cell_nd)
                args += (mu, self.slope, int(self.cell0[-1]), _at(self.strength, cell))
                _call("strength", *args)
        self.drag[:] = 0
        args = (len(self.wall_cell), self.wall_cell, self.wall_cell_lane)
        args += (self.wall_area, self.state, self.r_place, self.n_stride)
        _call("drag", *args, self.mu, self.slope, self.drag)
        args = (ctypes.byref(self.c_fine), self.c_levels, self.dt, float(cfl))
        _call("build", *args, self.strength, self.r_place, self.wall_place)
        n_level = len(self.c_levels)
        for i in range(n_level - 1):
            _call("coarser", _part(self.c_levels, i), _part(self.c_levels, i + 1))
        for i in range(n_level):
            _call("halve", _part(self.c_levels, i), _part(self.c_halves, i))

    def update_rhs(self):
        """Take the residual and the smoothing of the flow to the nodes.

        Returns whether the pressure is above zero at every node, as it is not if the
        density is not a number.
        """
        for i, b in enumerate(self.blocks):
            row = self.table[i]
            fields = (b.conserved_nd, b.P_nd, b.T_nd, b.residual_nd)
            row["U"], row["P"], row["T"], row["R"] = map(_address, fields)
        args = (self.table, self.planes, len(self.planes), self.scratch)
        args += (self.n_scratch, float(self.sf4), float(self.sf2), float(_SF2_MAX))
        args += (self.weight, 8 * self.n_chunk, 8 * self.n_reg, self.b, self.x)
        n_bad = _call("rhs", *args, self.n_stride)
        _call("gather", ctypes.byref(self.c_fine), self.x)
        return n_bad == 0

    def update_timestep(self):
        """Take the least time step of the cells round each node, at a CFL of one."""
        self.dt[self.sn >= 0] = 1e30
        steps = np.array([_address(b.dt_vol_nd) for b in self.blocks], np.uintp)
        args = (self.table, self.planes, len(self.planes), steps, 8 * self.n_reg)
        _call("least", *args, self.dt)
        self.dt /= self.n_cell_lane
        self.weight[:] = 1 / (self.dt * self.many_lane)


class TransportEquations:
    """Implicit equations for the fields of a :class:`~ember.transport.Transport`.

    The unknowns are at the nodes, as for the flow, and the order of the sweeps and the
    groups of the multigrid are those of its :class:`Equations`. The fields are solved for
    one after another, each with a matrix of its own, and they are kept in the blocks.

    Its links are the six along the lines of the mesh, though, and not those with all 26
    nodes round it, in the matrix as in the balance. See ``_transport_c/transport.c`` for why, and for the balance at a node.

    That is upwind to first order, and has the mass flow into the node
    times the field there taken off: the mass balance of a flow is only ever zero with its
    smoothing, and what is left of it would be a source of the field. So a uniform field
    stays so in any flow.
    """

    def __init__(self, grid, equations, model):
        """Set up for the grid and the :class:`Equations` of its flow.

        Parameters
        ----------
        grid : Grid
            Holds the flow, and the fields, whose values at joined nodes are made one.
        equations : Equations
            Those of the flow on `grid`. Its time step is read at each step.
        model : Transport
        """
        self.grid, self.blocks = grid, list(grid)
        self.model, self.equations = model, equations
        eq = equations
        shape = np.array([b.shape for b in self.blocks], "i8")

        # By place, with a gap before each block and after the last
        gap = int((shape[:, 0] * (shape[:, 1] + 1)).max()) + 16
        gap = (gap + 15) // 16 * 16
        size = shape.prod(1)
        self.place0 = gap + np.cumsum(np.r_[0, (size + gap + 15) // 16 * 16])
        self.n_place = n_place = int(self.place0[-1])
        self.place0 = self.place0[:-1]
        self.to_place = np.concatenate(
            [p + np.arange(n) for p, n in zip(self.place0, size)]
        ).astype("i4")
        self.lane = eq.lane[eq.ids]
        self.many = eq.many[eq.ids].astype("f4")
        group = np.full(n_place, -1, "i4")
        group[self.to_place] = eq.levels[0]["g"][eq.ids]
        self._set_up_held(grid)

        # Nodes off the lines, by lane, with empty ones in between
        own = slice(8 * eq.n_reg, None)
        self.join_at, join = eq.copy_at, self.to_place[eq.copy]
        kind = np.zeros(n_place, "u1")
        kind[self.to_place] = 3 * (eq.off_line[eq.ids] == 0)  # Regular, and the first
        kind[join[self.join_at[:-1][eq.sn[own] >= 0]]] = 2
        plane = [(i, k) for i, n in enumerate(shape[:, 2]) for k in range(n)]

        def new(n=1):
            return _aligned(n * n_place, fill=0)

        self.mass, self.diffusion = new(3), new(3)
        self.diag, self.rhs, self.rate, self.field = (new() for _ in range(4))
        arrays = {
            "shp": shape,
            "p0": self.place0.astype("i8"),
            "plane": np.array(plane, "i4"),
            "kind": kind,
            "held": self.held[model.names[0]],  # Then that of the field at hand
            "g": group,
            "em": np.empty(3 * n_place, "i4"),
            "jst": self.join_at,
            "jp": join,
            "jc": (8 * (eq.colour_chunk - eq.n_reg)).astype("i4"),
            "te": np.full(self.join_at.size, np.iinfo("i4").min, "i4"),
            "m": self.mass,
            "K": self.diffusion,
            "D": self.diag,
            "Di": new(),
            "b": self.rhs,
            "x": new(),
            "r": new(),
            "prog": np.zeros(16 * (len(plane) + 1), "i8"),
        }
        # The first place of each node that is in a group, by group
        place = np.flatnonzero((kind & 2 > 0) & (group >= 0))
        arrays["gp"] = place[np.argsort(group[place], kind="stable")].astype("i4")
        count = np.bincount(group[place], minlength=eq.levels[1]["st"].size - 1)
        arrays["gst"] = np.cumsum(np.r_[0, count]).astype("i4")
        self._set_up_cusps(grid, eq, own)
        arrays.update(tw=self.cusp_place, tm=self.cusp_mass)
        self._set_up_shares(shape, eq)
        self._set_up_levels(arrays, len(plane))
        ni, nj = shape[:, 0], shape[:, 1]
        self.n_scratch = max(
            self._call("block_len", int(i), int(j)) for i, j in zip(ni, nj)
        )
        n_thread = self._call("threads")
        self.scratch = _aligned(self.n_scratch * n_thread, fill=None)
        self.versions = {}
        for name in model.names:
            # The functions of the model are to see one value a node, and those of inlets
            self._read(name)
            self._write(name)

    @staticmethod
    def _call(name, *args):
        return _call(name, *args, lib=_transport_lib)

    def _set_up_held(self, grid):
        """Find the nodes of inlets, walls and mixing planes, and where each field is held."""
        eq = self.equations
        self.inlets = []
        at_inlet, at_wall = (np.zeros(eq.n, bool) for _ in range(2))
        for i, block in enumerate(grid):
            ids = eq.ids[eq.node0[i] : eq.node0[i + 1]]
            for patch in block.patches.inlet:
                ijk = tuple(patch.get_ijk_node().reshape(-1, 3).T)
                place = np.ravel_multi_index(ijk, block.shape, order="F")
                self.inlets.append((patch, self.place0[i] + place))
                at_inlet[ids[place]] = True
            at_wall[ids[_wall_nodes(block).ravel(order="F")]] = True
        self.walls = self.to_place[at_wall[eq.ids]]
        self.at_wall = _by_name(self.model.at_wall, self.model.names, "at_wall")
        self.held = {}
        for name in self.model.names:
            held = np.ones(self.n_place, "u1")
            hold = at_inlet | at_wall if name in self.at_wall else at_inlet
            held[self.to_place] = hold[eq.ids]
            self.held[name] = held
        self._set_up_mixing()

    def _set_up_mixing(self):
        """Find the nodes of mixing planes, all of them held only when the flow enters there."""
        names, eq = self.model.names, self.equations
        what = "mix_weights"
        self.mix_weights = _by_name(self.model.mix_weights, names, what)
        for name in self.mix_weights.values():
            if name not in names:
                raise ValueError(
                    f"Transport.{what} has {name!r}, not one of {list(names)}."
                )
        self.mix_node = {}  # Of each side, by span and pitch
        for i, i_patch in self.grid.connectivity.mixing.pair():
            block = self.blocks[i]
            patch = block.patches[i_patch]
            ijk = np.moveaxis(patch.get_ijk_node(), -1, 0)
            place = np.ravel_multi_index(ijk, block.shape, order="F")
            dims = patch.span_dim, patch.pitch_dim
            place = np.moveaxis(place, dims, (0, 1))[..., 0]
            self.mix_node[i, i_patch] = eq.ids[eq.node0[i] + place]
        if not self.mix_node:
            return
        # Every place of those nodes, which may be in blocks that only touch the plane
        nodes = np.unique(np.concatenate([x.ravel() for x in self.mix_node.values()]))
        self.mix_node = {k: np.searchsorted(nodes, x) for k, x in self.mix_node.items()}
        to_mix = np.full(eq.n, -1, "i4")
        to_mix[nodes] = np.arange(nodes.size)
        to_mix = to_mix[eq.ids]
        self.mix_place, self.mix_of = self.to_place[to_mix >= 0], to_mix[to_mix >= 0]
        self.n_mix = nodes.size
        self.mix_held = {name: self.held[name][self.mix_place] for name in names}
        # Nothing enters before the first step
        self.mix_enters = np.zeros(self.mix_place.size, bool)
        self.mix_value = np.zeros((self.mix_place.size, len(names)), "f4")

    def _mix(self):
        """Take what the flow carries over the mixing planes, and hold it where it enters."""
        if not self.mix_node:
            return
        names = self.model.names
        sides = self.grid.connectivity.mixing.exchange_fields(names, self.mix_weights)
        count = np.zeros(self.n_mix)
        total = np.zeros((self.n_mix, len(names)))
        for key, (enters, value) in sides.items():
            node = self.mix_node[key][enters]
            np.add.at(count, node, 1)
            np.add.at(total, node, value[np.nonzero(enters)[0]])
        # A node on two planes has the mean
        value = total / np.maximum(count, 1)[:, None]
        self.mix_enters[:] = count[self.mix_of] > 0
        self.mix_value[:] = value[self.mix_of]
        for name in names:
            self.held[name][self.mix_place] = self.mix_held[name] | self.mix_enters

    def _set_up_cusps(self, grid, eq, own):
        """For each lane off the lines the place over a cusp from it, and the area."""
        twin, area = cusp_links(grid, eq.ids, eq.n)
        node = eq.sn[own]
        # A node at the end of a cusp is on both its sides
        has = (node >= 0) & (twin[node] >= 0) & (eq.ids[twin[node]] != node)
        self.cusp_lane = np.flatnonzero(has)
        node = node[has]
        # That of the flow is a quarter, for one of the four nodes that face each
        self.cusp_area = 4 * area[node]
        self.cusp_ends = self.to_place[eq.first[node]], self.to_place[twin[node]]
        self.cusp_place = np.full(self.join_at.size, -1, "i4")
        self.cusp_place[self.cusp_lane] = self.cusp_ends[1]
        self.cusp_mass = np.zeros(self.join_at.size, "f4")

    def _set_up_shares(self, shape, eq):
        """Links between the same two nodes in more than one block, or end of a block."""
        keys, links = [], []
        for i, s in enumerate(shape):
            node = eq.ids[eq.node0[i] : eq.node0[i + 1]]
            place = np.flatnonzero(eq.many[node] > 1)
            ijk = np.stack(np.unravel_index(place, s, order="F"))
            for h, step in enumerate(np.eye(3, dtype=int)):
                other = ijk + step[:, None]
                inside = ((other >= 0) & (other < s[:, None])).all(0)
                one = place[inside]
                two = np.ravel_multi_index(tuple(other[:, inside]), s, order="F")
                joined = eq.many[node[two]] > 1
                one, two = one[joined], two[joined]
                link = h * self.n_place + self.place0[i] + one
                one, two = node[one].astype("i8"), node[two].astype("i8")
                links.append(np.where(one < two, link, -1 - link))
                keys.append(np.minimum(one, two) * eq.n + np.maximum(one, two))
        links, keys = np.concatenate(links), np.concatenate(keys)
        order = np.argsort(keys, kind="stable")
        _, count = np.unique(keys, return_counts=True)
        shared = np.repeat(count > 1, count)
        self.share = links[order][shared].astype("i4")
        self.share_at = np.cumsum(np.r_[0, count[count > 1]]).astype("i4")

    def _set_up_levels(self, arrays, n_plane):
        """Coarse levels on the rows of those of the flow, and what the C reads.

        With six links to a node and not 26, many of theirs have nothing in them.
        Each field has a matrix of its own there, kept from step to step.
        """
        eq = self.equations

        def fine():
            return _TransportFine(
                nb=len(self.blocks),
                N=self.n_place,
                np=n_plane,
                nl=self.join_at.size - 1,
                njc=eq.colour_chunk.size - 1,
                **{k: _address(v) for k, v in arrays.items()},
            )

        rows = [
            {k: old.get(k) for k in ("st", "nb", "g", "em")} for old in eq.levels[1:]
        ]
        st, nb = rows[0]["st"], rows[0]["nb"]
        n = st.size - 1
        rev = np.empty(nb.size, "i4")
        lost = self._call("reverse", n, st, nb, rev)
        _check(lost == 0, "a link between groups is one way")
        first = _TransportLevel(n, 0, st=_address(st), nb=_address(nb))
        args = (ctypes.byref(fine()), ctypes.byref(first), arrays["em"], arrays["te"])
        _check(self._call("entries", *args) == 0, "groups that meet have no link")
        arrays["rev"] = _drop_empty(rows, [arrays["em"], arrays["te"]], rev)

        levels = []
        for row, colour in zip(rows, eq.colours):
            n, n_link = row["st"].size - 1, row["nb"].size
            level = row | {"cc": colour, "up": np.empty(n, "i4")}
            self._call("ahead", n, row["st"], row["nb"], level["up"])
            level |= {k: _aligned(n + 8) for k in ("x", "b", "r")}
            matrices = {
                name: {"M": _aligned(n_link + 8), "D": _aligned(n + 8)}
                | {"Di": _aligned(n + 8)}
                for name in self.model.names
            }
            levels.append((n, colour.size - 1, level, matrices))
        self.arrays, self.levels = arrays, levels  # For what the C has to outlive it
        self.c_levels = {
            name: (_TransportLevel * len(levels))(
                *[
                    _TransportLevel(
                        n,
                        n_colour,
                        **{k: _convert(v) for k, v in (level | matrices[name]).items()},
                    )
                    for n, n_colour, level, matrices in levels
                ]
            )
            for name in self.model.names
        }
        self.c_fine = fine()

    def _place(self, array, i):
        """What is of block `i` in an array by place."""
        block, start = self.blocks[i], int(self.place0[i])
        out = array[start : start + block.size]
        return out.reshape(block.shape, order="F")

    def _read(self, name):
        """Take the field from the blocks, and put the values of the inlets in."""
        for i, block in enumerate(self.blocks):
            self._place(self.field, i)[...] = block._get_data_by_keys((name,))
        versions = [b._get_version(name) for b in self.blocks]
        if versions != self.versions.get(name):
            # It was set from outside, and may differ between places of a node
            ids, n = self.equations.ids, self.equations.n
            total = np.bincount(ids, self.field[self.to_place], n)
            joined = self.many > 1
            mean = total[ids[joined]] / self.many[joined]
            self.field[self.to_place[joined]] = mean
        for patch, place in self.inlets:
            self.field[place] = patch.fields[name].ravel()
        if self.mix_node:
            i, here = self.model.names.index(name), self.mix_enters
            self.field[self.mix_place[here]] = self.mix_value[here, i]
        if name in self.at_wall:
            self.field[self.walls] = self.at_wall[name]

    def _write(self, name):
        for i, block in enumerate(self.blocks):
            block._set_data_by_keys((name,), self._place(self.field, i))
        self.versions[name] = [b._get_version(name) for b in self.blocks]

    def _cusp_flow(self):
        """Mass flow over the cusp into each node on one, of the mean of both sides."""
        if not self.cusp_lane.size:
            return
        flux = np.empty((self.n_place, 3), "f4")
        for i, b in enumerate(self.blocks):
            U, r = b.conserved_nd, b.r_nd
            turn = U[..., 3] / r - b.Omega_nd * r * U[..., 0]
            for d, x in enumerate((U[..., 1], U[..., 2], turn)):
                self._place(flux[:, d], i)[...] = x
        one, two = self.cusp_ends
        mass = 0.5 * ((flux[one] + flux[two]) * self.cusp_area).sum(1)
        self.cusp_mass[self.cusp_lane] = mass

    def _coefficients(self, block):
        """Of each field on the cells of a block, in the units of the equations."""
        names, cells = self.model.names, block.shape_cell
        mass_rate = block.fluid.rhoV_ref / block.L_ref  # Per volume

        def take(values, what, scale, least=None):
            values = np.asarray(values, "f4")
            _check_values(values, what, cells, least)
            return np.asfortranarray(np.broadcast_to(values / scale, cells))

        diffusivity = _by_name(self.model.diffusivity(block), names, "diffusivity")
        source = _by_name(self.model.source(block), names, "source")
        out = {}
        for name in names:
            mu = S = D = None
            if name in diffusivity:
                what = f"The diffusivity of {name!r}"
                mu = take(diffusivity[name], what, block._mu_ref, 0)
            if name in source:
                S, D = source[name]
                S = take(S, f"The source of {name!r}", mass_rate)
                D = take(D, f"The sink rate of {name!r}", mass_rate, 0)
            out[name] = mu, S, D
        return out

    def _assemble(self, name, coefs, first):
        """The matrices and right-hand side of one field. The mass flows are for all.

        Those of the coarse levels are made again each time too, unlike those of the flow. A
        field can grow a hundredfold in a few steps, and its diffusivity with it, and coarse
        levels from before that have too little, so their changes are far too large.
        """
        eq = self.equations
        for i, b in enumerate(self.blocks):
            mu, S, D = coefs[i][name]
            at, cell = int(self.place0[i]), int(eq.cell0[i])
            args = (*b.shape, b.conserved_nd, b.r_nd, b.dAi_nd, b.dAj_nd, b.dAk_nd)
            args += (float(b.Omega_nd), eq.cell_shape[cell:], b.vol_nd, mu, S, D)
            args += (_at(self.field, at), _at(self.rate, at), first, self.n_place)
            out = (self.mass, self.diffusion, self.diag, self.rhs)
            args += tuple(_at(x, at) for x in out)
            self._call("block", *args, self.scratch, self.n_scratch)
        if first:
            args = (self.share_at.size - 1, self.share_at, self.share, self.mass)
            self._call("share", *args)
            self._cusp_flow()
        self.c_fine.held = _address(self.held[name])
        args = (ctypes.byref(self.c_fine), self.c_levels[name], len(self.levels))
        args += (self.field,)
        self._call("build", *args)

    def step(self, cfl, new_matrix):
        """Move each field towards a steady balance with the flow as it is.

        With `new_matrix` the time step is made again, as is needed at the first step.

        Raises :class:`~ember.grid.DivergenceError` if that gives one that is not finite.
        """
        eq = self.equations
        if new_matrix:
            # The flow has a new time step only then
            self.rate[self.to_place] = 1 / (cfl * eq.dt[self.lane] * self.many)
        try:
            coefs = [self._coefficients(b) for b in self.blocks]
        except ValueError:
            # It is the model that is wrong only if what it was given is not
            for b in self.blocks:
                given = [b.conserved_nd, *(b.fields[x] for x in self.model.names)]
                if not all(np.isfinite(x).all() for x in given):
                    raise DivergenceError(
                        "The flow or a field is not finite."
                    ) from None
            raise
        self._mix()
        for i_name, name in enumerate(self.model.names):
            self._read(name)
            self._assemble(name, coefs, i_name == 0)
            args = (ctypes.byref(self.c_fine), self.c_levels[name], len(self.levels))
            size = self._call("step", *args, _N_CYCLE, self.field)
            if not np.isfinite(size):
                raise DivergenceError(f"Transported field {name!r} is not finite.")
            self._write(name)


def _drop_empty(rows, finest, rev):
    """Leave out the links of coarse levels that no finer one adds to.

    `rows` has the levels, and `finest` which link of the first of them each of the finest
    level adds to. Both are changed in place. `rev` is the way back along each link of the
    first level, and is returned for those that are left.
    """
    for i, row in enumerate(rows):
        used = np.zeros(row["nb"].size, bool)
        for to in finest:
            used[to[to >= 0]] = True
        if i == 0:
            used[rev[used]] = True
        new = np.cumsum(used, dtype="i4") - 1
        for to in finest:
            to[to >= 0] = new[to[to >= 0]]
        if i == 0:
            rev = new[rev[used]]
        row["st"] = np.r_[0, np.cumsum(used)].astype("i4")[row["st"]]
        row["nb"] = row["nb"][used]
        if row["em"] is not None:
            row["em"] = row["em"][used]
            finest = [row["em"]]
    return rev


def _wall_nodes(block):
    """Nodes of a block on a wall that the flow sticks to, as a mask."""
    out = np.zeros(block.shape, bool)
    for axis, letter in enumerate("ijk"):
        nodes = np.moveaxis(out, axis, 0)
        for end, name in ((0, f"wall{letter}1"), (-1, f"walln{letter}")):
            wall = np.moveaxis(block.ijk_wall_visc[name], axis, 0)[0] == 0
            # The four corners of each face
            nodes[end, :-1, :-1] |= wall
            nodes[end, 1:, :-1] |= wall
            nodes[end, :-1, 1:] |= wall
            nodes[end, 1:, 1:] |= wall
    return out


def _by_name(values, names, what):
    """What a function of a model returned, with nothing in it that is not asked for."""
    if not isinstance(values, dict) or not set(values) <= set(names):
        given = list(values) if isinstance(values, dict) else type(values).__name__
        raise ValueError(
            f"Transport.{what} should return a dict by name, of {list(names)}, not {given}."
        )
    return values


def _check_values(values, what, shape, least):
    try:
        np.broadcast_to(values, shape)
    except ValueError:
        raise ValueError(
            f"{what} has shape {values.shape}, but the block has cells {shape}."
        ) from None
    # Both are false of a NaN
    if not values.max() < np.inf or not values.min() > (
        -np.inf if least is None else -1e-30
    ):
        raise ValueError(
            f"{what} should be finite{'' if least is None else ' and not below zero'}."
        )
