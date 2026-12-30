"""The residual of a block and the march of its flow, in ``_march_c/march.c``.

The compiled code is a library of its own, called through ctypes. It covers all that a
time step does with the residual: the sum of the flows and its implicit smoothing in
:func:`residual`, the multigrid and the change of the nodes in :func:`march`, the
lagged correction of the multigrid in :func:`capture`, and the smoothing of the flow in
:func:`smooth`. As one piece it hands on what is
in cache from each part to the next.

Arrays are single precision in Fortran order. ctypes checks nothing, so :func:`_call` does.
"""

import ctypes
import math
import sysconfig
from pathlib import Path

import numpy as np

from ember import _buffers

_NAME = "_march_kernels" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
_lib = ctypes.CDLL(str(Path(__file__).with_name(_NAME)))
for _name in ("residual_len", "march_len", "smooth_len"):
    getattr(_lib, _name).restype = ctypes.c_int64
for _name in ("residual", "march", "coarse_dt", "capture", "smooth"):
    getattr(_lib, _name).restype = None


def _address(array, shape):
    """Pointer to an array, which must be as the C takes it, or to nothing for None."""
    if array is None:
        return ctypes.c_void_p(None)
    if array.dtype != np.float32 or not array.flags.f_contiguous:
        raise TypeError("The kernels need single precision arrays in Fortran order.")
    if array.shape != shape:
        raise ValueError(
            f"The kernels need an array of shape {shape}, not {array.shape}."
        )
    return ctypes.c_void_p(array.__array_interface__["data"][0])


def _call(name, *args, lib=_lib):
    """Call a function of the C. Arrays come as pairs with the shape they must have."""
    out = []
    for arg in args:
        if isinstance(arg, tuple):
            out.append(_address(*arg))
        elif isinstance(arg, (bool, int, np.integer)):
            out.append(ctypes.c_int64(int(arg)))
        else:
            out.append(ctypes.c_float(float(arg)))
    return getattr(lib, name)(*out)


def _scratch(scratch, n):
    """What the C takes for `n` numbers of scratch a thread: its own, then the others'."""
    if scratch is None:
        scratch = np.empty(n, np.float32)
    if scratch.size < n:
        raise ValueError(
            f"The kernels need {n} numbers of scratch, not {scratch.size}."
        )
    pool = _buffers.omp_pool(n)
    others = pool[:, 1:]  # The first column is for kernels that use it for this thread
    return (
        (scratch, scratch.shape),
        (others, others.shape),
        pool.shape[0],
        others.shape[1],
    )


def _cells(shape, step=1):
    return tuple((n - 1) // step for n in shape)


def scratch_len(shape):
    """Numbers of scratch that the kernels need for a block."""
    n_coarse = math.prod(_cells(shape, 2))
    kernels = [_call(name, *shape) for name in ("residual_len", "march_len")]
    return max(*kernels, _call("smooth_len", *shape, 5), 2 * n_coarse)


def coarse_len(shape, n_levels):
    """Numbers that :class:`Coarse` needs for a block."""
    n_block = sum(math.prod(_cells(shape, 2**i)) for i in range(1, n_levels + 1))
    return 6 * n_block + 5 * math.prod(_cells(shape, 2))


class Coarse:
    """What the coarse levels of a block keep from one call to the next.

    Carved from `buffer`, of :func:`coarse_len` numbers for the most levels there may be.

    Attributes
    ----------
    change : Array
        Five numbers for each block of cells of every level, coarsest level first. The
        sums of the residual go in, and the change of the flow comes out.
    sums : Array
        The last part of `change`, that of the first level.
    dt : Array
        Time step of each block of cells of every level.
    sums_before : Array
        `sums` of the residual of the step before, for the scree march.
    """

    def __init__(self, buffer, shape, n_levels):
        first = _cells(shape, 2) + (5,)
        n_block = sum(math.prod(_cells(shape, 2**i)) for i in range(1, n_levels + 1))
        n_first = math.prod(first)
        # From the end, so that `sums` is in one place at any number of levels
        end = buffer.size
        self.n_levels = n_levels
        self.sums_before = buffer[end - n_first : end].reshape(first, order="F")
        end -= n_first
        self.change = buffer[end - 5 * n_block : end]
        self.sums = self.change[-n_first:].reshape(first, order="F")
        self.dt = buffer[end - 6 * n_block : end - 5 * n_block]


def residual(
    cons,
    P,
    P_offset,
    r,
    Omega,
    dA,
    F_body,
    walls,
    cusp,
    sf,
    out,
    sums=None,
    scratch=None,
):
    """Net flow into each cell and the body force on it, smoothed if `sf` is not zero.

    Parameters
    ----------
    cons, P, r : Array
        At the nodes.
    dA : tuple of Array
        Areas of the i, j and k faces, components first.
    walls : tuple of Array
        Weights of the mass flow through the faces of the first and last i, j and k.
    cusp : tuple of int
        First and last node of the cusp along i, then j, counted from one, or zeros.
    out : Array
        Gets the result.
    sums : Array, optional
        Gets the sums of the result over blocks of eight cells.
    scratch : Array, optional
        At least :func:`scratch_len` numbers.
    """
    ni, nj, nk = shape = P.shape
    ci, cj, ck = cells = _cells(shape)
    faces = ((3, ni, cj, ck), (3, ci, nj, ck), (3, ci, cj, nk))
    ends = ((1, cj, ck),) * 2 + ((ci, 1, ck),) * 2 + ((ci, cj, 1),) * 2
    _call(
        "residual",
        *shape,
        (cons, shape + (5,)),
        (P, shape),
        P_offset,
        (r, shape),
        Omega,
        *zip(dA, faces, strict=True),
        (F_body, cells + (5,)),
        *zip(walls, ends, strict=True),
        *cusp,
        float(sf),
        (out, cells + (5,)),
        (sums, _cells(shape, 2) + (5,)),
        *_scratch(scratch, _call("residual_len", *shape)),
    )


def coarse_dt(coarse, dt_vol, vol, scratch=None):
    """Fill the time steps of the coarse levels, the mean of `dt_vol` for stability."""
    cells = dt_vol.shape
    n = 2 * math.prod(m // 2 for m in cells)
    if scratch is None:
        scratch = np.empty(n, np.float32)
    if scratch.size < n:
        raise ValueError(
            f"The kernels need {n} numbers of scratch, not {scratch.size}."
        )
    _call(
        "coarse_dt",
        *(m + 1 for m in cells),
        coarse.n_levels,
        (dt_vol, cells),
        (vol, cells),
        (coarse.dt, coarse.dt.shape),
        (scratch, scratch.shape),
    )


def march(
    cons,
    base,
    residual,
    dt_vol,
    scale,
    rfac,
    dampin=0.0,
    history=None,
    coarse=None,
    summed=False,
    summed_before=False,
    fac=0.0,
    expon=1.0,
    sf=0.0,
    lag=None,
    rf_lag=1.0,
    start_lag=False,
    state_lag=None,
    scratch=None,
):
    """Set `cons` to `base` plus the change of the nodes: a stage, or a scree step.

    Parameters
    ----------
    cons, base : Array
        May be the same.
    scale : float
        What multiplies the time step `dt_vol` of the cells.
    rfac : Array
        State of the limiter that `dampin` is the setting of, updated here.
    history : Array, optional
        Residual of the step before. Makes this a scree step, and gets `residual`.
    coarse : Coarse, optional
        Turns on the multigrid. Its time steps must be there.
    summed, summed_before : bool
        Whether the sums of the residual, and of `history`, are there already.
    fac, expon, sf : float
        Of the multigrid: its factor, how much less each level gets than that below
        it, and the smoothing of its residuals.
    lag : tuple of Array, optional
        For the lagged correction: the result of :func:`capture`, and what it keeps.
    rf_lag : float
        Relaxation factor of the lagged correction.
    start_lag : bool
        Only start the record of the lagged correction, and do not correct.
    state_lag : Array, optional
        Gets `base` and the part of the change from the coarse levels. May be `base`.
    """
    shape = dt_vol.shape
    nodes = tuple(n + 1 for n in shape)
    first = tuple(n // 2 for n in shape) + (5,)
    n_levels, change, dt, before = 0, None, None, None
    if coarse is not None:
        n_levels, change, dt = coarse.n_levels, coarse.change, coarse.dt
        before = coarse.sums_before if history is not None else None
    realised, kept = (None, None) if lag is None else lag
    _call(
        "march",
        *nodes,
        (cons, nodes + (5,)),
        (base, nodes + (5,)),
        (residual, shape + (5,)),
        (history, shape + (5,)),
        (dt_vol, shape),
        float(scale),
        n_levels,
        float(fac),
        float(expon),
        float(sf),
        (change, None if change is None else change.shape),
        bool(summed),
        (dt, None if dt is None else dt.shape),
        (before, first),
        bool(summed_before),
        (realised, first),
        (kept, first),
        0 if lag is None else 1 if start_lag else 2,
        float(rf_lag),
        (state_lag, nodes + (5,)),
        (rfac, (5,)),
        float(dampin),
        *_scratch(scratch, _call("march_len", *nodes)),
    )


def capture(cons, state, dt_vol, scale, out, copy):
    """Change of the nodes since `state` as sums of a residual over blocks of eight cells.

    With `copy`, `state` then gets `cons`.
    """
    shape = cons.shape[:3]
    _call(
        "capture",
        *shape,
        (cons, shape + (5,)),
        (state, shape + (5,)),
        (dt_vol, _cells(shape)),
        float(scale),
        (out, _cells(shape, 2) + (5,)),
        bool(copy),
    )


def smooth(x, sf4, sf2, P=None, T=None, sf2_T=None, sf2_max=math.inf, scratch=None):
    """Blended second and fourth differences of each component of `x`, in place.

    Parameters
    ----------
    x : Array
        At the nodes, of which there must be five or more in every direction, with
        components last.
    sf4, sf2 : float
        Fourth and second-order factors.
    P, T : Array, optional
        Positive fields to sense shocks and contacts by. `sf2` and `sf2_T` are then the
        weights of the two sensors, which give the second-order factor at each node and
        direction. The fourth-order factor is `sf4` less that, or zero.
    sf2_max : float
        Most that a second-order factor from the sensors may be.
    scratch : Array, optional
        At least :func:`scratch_len` numbers.
    """
    shape = x.shape[:3]
    if min(shape) < 5:
        raise ValueError(f"Smoothing needs 5 nodes in every direction, not {shape}.")
    if (P is None) != (T is None):
        raise ValueError(
            "Smoothing senses on both pressure and temperature, or neither."
        )
    _call(
        "smooth",
        *x.shape,
        (x, x.shape),
        (P, shape),
        (T, shape),
        float(sf4),
        float(sf2),
        float(sf2 if sf2_T is None else sf2_T),
        float(sf2_max),
        *_scratch(scratch, _call("smooth_len", *x.shape)),
    )
