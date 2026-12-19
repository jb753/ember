"""Memory for the Fortran kernels: scratch views, per-thread pools, threaded fills.

Anything that calls a threaded kernel must import this module first, as it is what
holds ember to one thread when the user has not asked for more.
"""

import os

import numpy as np

import ember.fortran

# One thread unless the user asks for more. The kernels are built with OpenMP,
# and left to itself libgomp would start one thread per core in EVERY ember
# process -- oversubscribing the machine as soon as several run side by side
# (a sweep, a batch of jobs). OMP_NUM_THREADS, when set, is respected as is.
# Set here rather than in the environment because libgomp has already read
# the environment by the time ember.fortran is imported. It applies to
# regions started from the importing thread; ember called from another Python
# thread falls back to libgomp's own default.
if not os.environ.get("OMP_NUM_THREADS", "").strip():
    ember.fortran.omp_pool.pool_set_nthreads(1)


_OMP_POOL = None


def omp_pool(n):
    """Per-thread scratch for the threaded (EXPERIMENTAL OpenMP) kernels.

    The rolling-buffer kernels walk one tile per thread, and each thread past
    the first needs its own copy of the scratch the caller hands thread 0.
    This returns a float32 ``(n, nt)`` Fortran-ordered array for that, one
    per process and grow-only, so after the first step nothing is allocated.
    Never zeroed: pages are first touched by the thread that owns a column,
    which places them on its own NUMA node. In a serial build (or at one
    thread) it is a ``(n, 1)`` dummy the kernels never read.
    """
    global _OMP_POOL
    nt = ember.fortran.omp_pool.pool_nthreads()
    # One column per thread: most kernels give thread 0 the caller's own
    # buffer and use columns 1.., but smooth3d_const's threaded path needs
    # one for every thread.
    ncol = nt
    if nt == 1:
        n = 1
    if _OMP_POOL is None or _OMP_POOL.shape[0] < n or _OMP_POOL.shape[1] < ncol:
        _OMP_POOL = np.empty((n, ncol), dtype=np.float32, order="F")
    return _OMP_POOL


def _flat_f32(a):
    """``a`` as a 1-D float32 view if it is one contiguous block, else None."""
    if a.dtype != np.float32 or not (a.flags.f_contiguous or a.flags.c_contiguous):
        return None
    return a.reshape(-1, order="F" if a.flags.f_contiguous else "C")


def par_fill(a, value):
    """``a[...] = value``, threaded when ``a`` is contiguous float32.

    EXPERIMENTAL (OpenMP): the full-volume fills of a timestep are memory
    bound, and numpy runs them on one core. Exact, so identical to numpy.
    """
    flat = _flat_f32(a)
    if flat is None or np.ndim(value) != 0:
        a[...] = value
    else:
        ember.fortran.omp_pool.omp_fill(flat, value)


def par_copy(dst, src):
    """``dst[...] = src`` for same-layout contiguous float32, threaded.

    EXPERIMENTAL (OpenMP); see :func:`par_fill`. Falls back to numpy for
    anything else, broadcasting included.
    """
    fd, fs = _flat_f32(dst), _flat_f32(src)
    if (
        fd is None
        or fs is None
        or dst.shape != src.shape
        or dst.flags.f_contiguous != src.flags.f_contiguous
    ):
        dst[...] = src
    else:
        ember.fortran.omp_pool.omp_copy(fs, fd)


def carve_view(buf, *shapes):
    """Carve one or more zero-copy Fortran-order views from a buffer of any shape.

    Reinterprets successive spans of a Fortran-contiguous `buf` as arrays of the
    requested `shapes`, packing them end-to-end (view ``k`` starts where view
    ``k-1`` ends) so every returned view aliases distinct storage and all may be
    held live simultaneously. Used to borrow differently-shaped scratch arrays
    out of one oversized solver buffer without allocating.

    The offsets are computed internally, so a caller carving several coexisting
    slots cannot accidentally overlap or gap them. ``buf.reshape(-1,
    order="F")`` on such a buffer is itself a free view, so repeated calls stay
    zero-copy and there is no need to hoist a shared flat view at the call
    site.

    Parameters
    ----------
    buf : Array
        Fortran-contiguous source buffer to reinterpret. Must be large enough to
        hold the concatenation of all `shapes` (``sum(prod(shape))`` elements).
    *shapes : tuple
        One shape per view, in packing order. Passing a single shape returns a
        single view; passing several returns a list, one per shape.

    Returns
    -------
    Array or list of Array
        A single F-order view when one shape is given, else a list of them, each
        aliasing a disjoint span of `buf`.

    Raises
    ------
    ValueError
        If the packed views would not fit within `buf`.
    """
    flat = buf.reshape(-1, order="F")
    counts = [int(np.prod(shape)) for shape in shapes]
    if sum(counts) > flat.size:
        raise ValueError(
            f"carve_view: {sum(counts)} elements requested "
            f"({shapes}) exceed buffer capacity {flat.size}"
        )
    views = []
    start = 0
    for shape, count in zip(shapes, counts):
        views.append(flat[start : start + count].reshape(shape, order="F"))
        start += count
    return views[0] if len(shapes) == 1 else views
