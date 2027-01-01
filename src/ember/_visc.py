"""The viscous force on a block, in ``_visc_c/visc.c``.

The compiled code is a library of its own, called through ctypes. :func:`shell` finds the
stress in the cells at the ends of a block, for its neighbours, and :func:`force` the force
on all cells and their turbulent viscosity. :func:`yplus` reports the wall function that the
force applies, and :func:`friction` is its friction factor alone.

Arrays are single precision in Fortran order, which is checked, as ctypes does not.
"""

import ctypes
import sysconfig
from pathlib import Path

import numpy as np

from ember._march import _call, _scratch

_NAME = "_visc_kernels" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
_lib = ctypes.CDLL(str(Path(__file__).with_name(_NAME)))
_lib.force_len.restype = ctypes.c_int64
for _name in ("shell", "force", "yplus", "friction"):
    getattr(_lib, _name).restype = None


def _ends(shape):
    """Shapes of the arrays on the faces at each end along i, j and k."""
    ni, nj, nk = (n - 1 for n in shape)
    return [(nj, nk)] * 2 + [(ni, nk)] * 2 + [(ni, nj)] * 2


def _on_ends(arrays, name, shape):
    """Pairs for the arrays of a dict, which have an axis of length one along the grid."""
    names = [name.format(end) for end in ("i1", "ni", "j1", "nj", "k1", "nk")]
    axes = (0, 0, 1, 1, 2, 2)
    return [
        (arrays[key], (*n[:axis], 1, *n[axis:]))
        for key, n, axis in zip(names, _ends(shape), axes)
    ]


def _fields(block, transport, Pr_turb):
    """What all the C functions take of a block, in order."""
    ni, nj, nk = nodes = block.shape
    mu, kappa, cp = transport
    return (
        *nodes,
        (block.conserved_nd, (*nodes, 5)),
        *((x, nodes) for x in (block.T_nd, block.r_nd, mu, cp, kappa)),
        *((x, nodes) for x in (block.wdist_nd, block.fac_lam)),
        (block.vol_nd, (ni - 1, nj - 1, nk - 1)),
        (block.dAi_nd, (3, ni, nj - 1, nk - 1)),
        (block.dAj_nd, (3, ni - 1, nj, nk - 1)),
        (block.dAk_nd, (3, ni - 1, nj - 1, nk)),
        block.Omega_nd,
        Pr_turb,
        *_on_ends(block.ijk_wall_visc, "wall{}", nodes),
        *_on_ends(block.ijk_wall_conv, "wall{}", nodes),
    )


def _halo(faces, shape):
    return [(x, (n[0], 9, n[1], 2)) for x, n in zip(faces, _ends(shape))]


def scratch_len(shape):
    """Numbers of scratch that :func:`force` needs for a block."""
    return _call("force_len", *shape, lib=_lib)


def shell(block, transport, Pr_turb, faces, mu_turb=None):
    """Find tau and q in the cells at the ends of a block, for its neighbours.

    Parameters
    ----------
    block : Block
    transport : tuple of Array
        Viscosity, conductivity and specific heat at the nodes.
    Pr_turb : float
        Turbulent Prandtl number.
    faces : sequence of Array or None
        As :attr:`ember.block.Block.tau_q_faces`, which this fills. None for an end
        that no neighbour needs.
    mu_turb : Array, optional
        Nondimensional turbulent viscosity of the cells, by default that of the mixing length.
    """
    fields = _fields(block, transport, Pr_turb)
    cells = tuple(n - 1 for n in block.shape)
    _call("shell", *fields, *_halo(faces, block.shape), (mu_turb, cells), lib=_lib)


def force(
    block,
    transport,
    Pr_turb,
    faces,
    out,
    mu_turb,
    law=0,
    cusp=None,
    rows=0,
    scratch=None,
    given=False,
):
    """Find the viscous force on all cells, and their turbulent viscosity.

    Parameters
    ----------
    block, transport, Pr_turb
        As for :func:`shell`.
    faces : sequence of Array or None
        From :func:`shell`, with what is beyond the block then replaced by the cells of
        the neighbours. None for an end that has none, except those of a cusp.
    out : Array
        Force on the cells, of shape ``(ni-1, nj-1, nk-1, 4)``, written over.
    mu_turb : Array
        Nondimensional turbulent viscosity of the cells, written over unless it is `given`.
    law : int
        Of the wall: 0 for the curve fit and 1 for that of Reichardt.
    cusp : tuple of int, optional
        First and last nodes of the cusp along i, then j, from 1, by default the block's.
    rows : int
        Most rows of cells in a panel, by default as many as suit the cache.
    scratch : Array, optional
        Memory of :func:`scratch_len` numbers.
    given : bool
        Take `mu_turb` as it is, and not the mixing length. Give it to :func:`shell` too.
    """
    cells = tuple(n - 1 for n in block.shape)
    if cusp is None:
        cusp = (*block.i_cusp, *block.j_cusp)
    if cusp[0] and (faces[4] is None or faces[5] is None):
        raise ValueError("A cusp needs the stress at both ends along k.")
    _call(
        "force",
        *_fields(block, transport, Pr_turb),
        *_on_ends(block.Omega_wall_nd, "omega_wall{}_nd", block.shape),
        *_halo(faces, block.shape),
        *cusp,
        law,
        rows,
        int(given),
        (mu_turb, cells),
        (out, (*cells, 4)),
        *_scratch(scratch, scratch_len(block.shape)),
        lib=_lib,
    )


def yplus(block, transport, law=0):
    """Return y+ at the first nodes off each wall, by end, and zero where there is none."""
    out = [np.empty(n, np.float32, order="F") for n in _ends(block.shape)]
    fields = _fields(block, transport, 1.0)
    pairs = [(x, x.shape) for x in out]
    spin = _on_ends(block.Omega_wall_nd, "omega_wall{}_nd", block.shape)
    _call("yplus", *fields, *spin, law, *pairs, lib=_lib)
    return out


def friction(Re, law=0):
    """Return the friction factor at Reynolds numbers of the first cells off a wall."""
    Re = np.atleast_1d(np.asarray(Re, np.float32))
    out = np.empty_like(Re)
    _call("friction", law, Re.size, (Re, Re.shape), (out, Re.shape), lib=_lib)
    return out
