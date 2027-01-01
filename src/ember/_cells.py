"""Values and gradients at the cells of a block, in ``_cells_c/cells.c``.

The compiled code is a library of its own, called through ctypes. :func:`average` and
:func:`flow` give the values of :attr:`ember.block.Block.cells`, :func:`gradient` is for
:meth:`ember.block.Block.grad`, and :func:`rates` for the vorticity and the strain rate.
:func:`spalart`, :func:`spalart_visc` and :func:`spalart_wall` are for :class:`ember.transport.SpalartAllmaras`.

Every function writes to an array that it is given, in single precision and Fortran order.
What they read may be in any order, as in a view of a block, and is copied if it has to be.
"""

import ctypes
import sysconfig
from pathlib import Path

import numpy as np

from ember import _march

_NAME = "_cells_kernels" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
_lib = ctypes.CDLL(str(Path(__file__).with_name(_NAME)))
for _name in (
    "average",
    "flow",
    "gradient",
    "internal",
    "rates",
    "spalart",
    "spalart_visc",
    "spalart_wall",
):
    getattr(_lib, _name).restype = None


def _call(name, shape, *args):
    # The arrays are held here until the C is done with them
    _march._call(name, *shape, *args, lib=_lib)


def _nodal(array, shape):
    """Pair for an input of the C and its shape."""
    return np.asarray(array, np.float32, order="F"), shape


def _cells(shape):
    return tuple(n - 1 for n in shape)


def _geometry(block):
    """Volumes and areas, as the C takes them."""
    ni, nj, nk = block.shape
    return (
        (block.vol_nd, (ni - 1, nj - 1, nk - 1)),
        (block.dAi_nd, (3, ni, nj - 1, nk - 1)),
        (block.dAj_nd, (3, ni - 1, nj, nk - 1)),
        (block.dAk_nd, (3, ni - 1, nj - 1, nk)),
    )


def average(x, out):
    """Mean of a nodal array over the corners of each cell."""
    _call("average", x.shape, _nodal(x, x.shape), (out, _cells(x.shape)))


def flow(cons, u, r, out):
    """Conserved variables of the cells, of which the internal energy is an average.

    Parameters
    ----------
    cons, u, r : Array
        Conserved variables, internal energy per mass and radius at the nodes.
    out : Array
        As `cons`, on the cells. The kinetic energy in it is that of its own momentum.
    """
    shape = r.shape
    fields = (_nodal(cons, (*shape, 5)), _nodal(u, shape), _nodal(r, shape))
    _call("flow", shape, *fields, (out, (*_cells(shape), 5)))


def gradient(block, x, scale, out):
    """Gradient of a nodal array in each cell, along x, r and theta, times `scale`."""
    shape = block.shape
    fields = (_nodal(x, shape), *_geometry(block))
    _call("gradient", shape, *fields, scale, (out, (*_cells(shape), 3)))


def internal(cons, r, out):
    """Internal energy per mass, from conserved variables and radius at the same points."""
    shape = r.shape
    _call(
        "internal", (r.size,), _nodal(cons, (*shape, 5)), _nodal(r, shape), (out, shape)
    )


def rates(block, scale, curl=None, rate=None):
    """Vorticity and magnitude of the strain rate in each cell, times `scale`.

    Each goes to an array, with three components in the first, or is left out.
    """
    shape = block.shape
    fields = (_nodal(block.conserved_nd, (*shape, 5)), _nodal(block.r_nd, shape))
    out = ((curl, (*_cells(shape), 3)), (rate, _cells(shape)))
    _call("rates", shape, *fields, *_geometry(block), scale, *out)


def _units(block):
    """What the field of the model is over, and the units of its terms for the C to give."""
    unit = block.L_ref * block.fluid.V_ref
    rate = block.fluid.rhoV_ref / block.L_ref
    return 1 / unit, rate * unit, rate


def _on_walls(shape, yplus):
    """What is on the faces at each end, with its shape."""
    ni, nj, nk = _cells(shape)
    return zip(yplus, [(nj, nk)] * 2 + [(ni, nk)] * 2 + [(ni, nj)] * 2)


def spalart(block, field, yplus):
    """Source and sink rate of the model of Spalart and Allmaras, as its class gives them.

    Parameters
    ----------
    block : Block
    field : Array
        That of the model at the nodes [m^2/s].
    yplus : sequence of Array
        From :func:`ember._visc.yplus`.
    """
    shape = block.shape
    nodal = (block.r_nd, block.mu_nd, block.fac_lam, block.wdist_nd, field)
    out = [np.empty(_cells(shape), np.float32, order="F") for _ in range(2)]
    _call(
        "spalart",
        shape,
        _nodal(block.conserved_nd, (*shape, 5)),
        *(_nodal(x, shape) for x in nodal),
        *_geometry(block),
        *_on_walls(shape, yplus),
        *_units(block),
        *((x, x.shape) for x in out),
    )
    return out


def spalart_visc(block, field, diffusivity=False):
    """Turbulent viscosity at the cells for the field of the model, or its diffusivity."""
    shape = block.shape
    nodal = (block.conserved_nd[..., 0], block.mu_nd, block.fac_lam, field)
    out = np.empty(_cells(shape), np.float32, order="F"), _cells(shape)
    none = None, _cells(shape)
    both = (out, none) if diffusivity else (none, out)
    unit, scale = _units(block)[0], block._mu_ref
    _call(
        "spalart_visc",
        shape,
        *(_nodal(x, shape) for x in nodal),
        unit,
        scale,
        both[0],
        scale,
        both[1],
    )
    return out[0]


def spalart_wall(block, yplus, mu_turb):
    """Set the turbulent viscosity of cells on walls so that their stress is that of the wall.

    Parameters
    ----------
    block : Block
    yplus : sequence of Array
        From :func:`ember._visc.yplus`.
    mu_turb : Array
        From :func:`spalart_visc`. Changed in place.
    """
    shape = block.shape
    nodal = (block.r_nd, block.mu_nd, block.fac_lam, block.wdist_nd)
    _call(
        "spalart_wall",
        shape,
        _nodal(block.conserved_nd, (*shape, 5)),
        *(_nodal(x, shape) for x in nodal),
        *_geometry(block),
        *_on_walls(shape, yplus),
        block._mu_ref,
        (mu_turb, mu_turb.shape),
    )
