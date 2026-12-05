r"""Array functions shared across the codebase.

Each function below is a standalone operation on plain NumPy arrays. This
module acts a a place to collect common conventions, patterns, and conversions
so that they can be used consistently across the code.

Flow angle and coordinate conversions
======================================

Paired functions convert between the native ember data representation
and and other conventions, each the inverse of its partner. There are utilities
for conversion between flow angles and velocity components, between Cartesian
and polar coordinates, and between polar and pseudo-Cartesian coordinates.

.. autosummary::

   angles_to_components
   components_to_angles
   cart_to_pol
   pol_to_cart
   pol_to_pseudocart

Vector and matrix operations
=============================

These functions are intended for use batches of vectors or matrices stacked
along leading axes, with the last one or two axes holding the vector or matrix
components. Some are thin wrappers around :obj:`numpy.einsum`, but for
operations on the hot path of a solver loop they are implemented in Fortran for
better performance.

.. autosummary::

   dot
   vecnorm
   matmat
   matvec

Grid construction
=================

The below functions are used to build coordinate arrays for the solver. For
simple duct geometries, they allow convenient construction of uniform or
clustered :attr:`~ember.block.Block.xrt` arrays. :func:`resample_factor` and
:func:`resample_count` coarsen or refine the distribution of an existing grid.

.. autosummary::

   meshgrid3
   linmesh3
   cosine_cluster
   cluster
   cluster_symmetric
   resample_factor
   resample_count

Array allocation and buffers
============================

Many of these functions are are thin wrappers around their :mod:`numpy`
namesakes that fix the dtype and memory layout that weember standardises on:
Fortran order and single-precision ``float32``. Calling these rather than the
bare NumPy functions signals intent and keeps that convention in one place --
use them for any new array creation. There are also functions for memory
management: allocation, or buffer creation and reuse.

.. autosummary::

   zeros
   array
   empty
   full
   allocate_or_reuse
   bcast_if_needed
   carve_view
   rss_bytes

Miscellaneous geometry
========================

Assorted utilities for working with coordinates and bounding boxes.

.. autosummary::

   extent
   bounding_box
   apply_perm_flip
   unwrap_meridional

Curves and integrals
====================

Cumulative quantities along curves. Each cumulative function starts from an
explicit zero, so its result is as long as its input and the two index
together.

.. autosummary::

   cumsum0
   cumtrapz0
   arc_length
   cum_arc_length

Interpolation
=============

A natural cubic spline, with a choice of how it continues beyond the data.

.. autosummary::

   interp1d
"""

import os
import re

import numpy as np

import ember.fortran

try:
    from line_profiler import profile
except ImportError:

    def profile(func):
        return func


f32 = np.float32


def dot(a, b):
    """Dot product of two arrays along the last axis.

    Parameters
    ----------
    a : Array, shape (..., n)
        First input array.
    b : Array, shape (..., n)
        Second input array.

    Returns
    -------
    prod : Array, shape (...)
        Dot product of the input arrays, components summed along the last axis.

    """
    return np.einsum("...i,...i", a, b)


def angles_to_components(V, Alpha, Beta):
    """Resolve velocity magnitude into polar components.

    Uses numerically stable trigonometry for all angles including 90 degrees.

    Flow angle conventions:

    - Alpha = 0°: No swirl (Vt = 0)
    - Beta = 0°: Pure axial flow (Vr = 0)
    - Beta = ±90°: Pure radial flow (Vx = 0)

    Parameters
    ----------
    V_rel : Array
        Relative velocity magnitude [m/s]
    Alpha : Array
        Relative yaw angle (tangential flow direction) [degrees]
    Beta : Array
        Pitch angle (radial flow direction) [degrees]

    Returns
    -------
    Vx : Array
        Axial velocity component [m/s]
    Vr : Array
        Radial velocity component [m/s]
    Vt : Array
        Tangential velocity component [m/s]

    """
    # Convert to consistent dtype and radians
    V = np.asarray(V, dtype=f32)
    alpha_rad = np.radians(np.asarray(Alpha, dtype=f32))
    beta_rad = np.radians(np.asarray(Beta, dtype=f32))

    # Use pure trigonometry for numerical stability
    cos_alpha = np.cos(alpha_rad)
    sin_alpha = np.sin(alpha_rad)
    cos_beta = np.cos(beta_rad)
    sin_beta = np.sin(beta_rad)

    # Alpha decomposition: meridional and tangential components
    Vm = V * cos_alpha  # Meridional velocity magnitude
    Vt = V * sin_alpha  # Tangential relative velocity

    # Beta decomposition: axial and radial components
    Vx = Vm * cos_beta  # Axial velocity
    Vr = Vm * sin_beta  # Radial velocity

    return Vx, Vr, Vt


def components_to_angles(Vx, Vr, Vt):
    """Convert velocity components to velocity magnitude and flow angles.

    This is the inverse of :func:`angles_to_components`, obeying the conventions:

    - Alpha = 0°: No swirl (Vt_rel = 0)
    - Beta = 0°: Pure axial flow (Vr = 0)
    - Beta = ±90°: Pure radial flow (Vx = 0)

    For velocity components with very small magnitudes, angles may be
    numerically unstable. Zero velocity returns (0, 0, 0).

    Parameters
    ----------
    Vx : Array
        Axial velocity component [m/s]
    Vr : Array
        Radial velocity component [m/s]
    Vt : Array
        Tangential velocity component [m/s]

    Returns
    -------
    V : Array
        Velocity magnitude [m/s]
    Alpha : Array
        Yaw angle (tangential flow direction) [degrees]
    Beta : Array
        Pitch angle (radial flow direction) [degrees]

    """
    # Convert to consistent dtype
    Vx = np.asarray(Vx, dtype=f32)
    Vr = np.asarray(Vr, dtype=f32)
    Vt = np.asarray(Vt, dtype=f32)

    # Calculate meridional velocity magnitude
    Vm = np.sqrt(Vx**2 + Vr**2)

    # Calculate total relative velocity magnitude
    V = np.sqrt(Vm**2 + Vt**2)

    # Handle zero velocity case
    zero_velocity = V < 1e-12

    # Calculate Alpha_rel (yaw angle from meridional vs tangential)
    # atan2(Vt, V_rel_m) but handle zero meridional velocity
    Alpha_rad = np.where(zero_velocity, 0.0, np.arctan2(Vt, Vm))

    # Calculate Beta (pitch angle from axial vs radial)
    # atan2(Vr, Vx) but handle zero meridional velocity
    Beta_rad = np.where(
        Vm < 1e-12,  # Pure tangential flow or zero velocity
        0.0,
        np.arctan2(Vr, Vx),
    )

    # Convert to degrees
    Alpha_deg = np.degrees(Alpha_rad)
    Beta_deg = np.degrees(Beta_rad)

    return V, Alpha_deg, Beta_deg


def vecnorm(x):
    """Calculate the norm of a vector array along the last axis.

    Parameters
    ----------
    x : Array, shape (..., n)
        Input array with last dimension as vector components.

    Returns
    -------
    norm : Array, shape (...)
        Norm of the input vector array.

    """
    return np.sqrt(np.einsum("...i,...i", x, x))


def zeros(shape, dtype=np.float32):
    """Zero-filled array in standard layout and dtype.

    Equivalent to :obj:`numpy.zeros`, but defaulting to ``dtype=float32``
    and always ``order="F"``.

    Parameters
    ----------
    shape : int or tuple of int
        Shape of the new array.
    dtype : numpy dtype, optional
        Data type for the new array. Default is ``np.float32``.

    Returns
    -------
    Array
        Fortran-ordered array of the given shape and dtype, filled with 0.
    """
    return np.zeros(shape, dtype=dtype, order="F")


def array(x, dtype=np.float32):
    """Copy array data into standard layout and dtype.

    Equivalent to :obj:`numpy.array`, but defaulting to ``dtype=float32``
    and always ``order="F"``.

    Parameters
    ----------
    x : array_like
        Data to copy into the new array.
    dtype : numpy dtype, optional
        Data type for the new array. Default is ``np.float32``.

    Returns
    -------
    Array
        Fortran-ordered array of the given dtype, holding a copy of ``x``.
    """
    return np.array(x, dtype=dtype, order="F")


def empty(shape):
    """Uninitialised array in standard layout and dtype.

    Equivalent to :obj:`numpy.empty`, but always ``dtype=float32`` and
    ``order="F"``. As with :obj:`numpy.empty`, contents are arbitrary until
    written -- use this only where every element will be set before being
    read.

    Parameters
    ----------
    shape : int or tuple of int
        Shape of the new array.

    Returns
    -------
    Array
        Fortran-ordered, float32 array of the given shape with
        uninitialised contents.
    """
    return np.empty(shape, dtype=np.float32, order="F")


def full(shape, fill_value):
    """Constant-filled array in standard layout and dtype.

    Equivalent to :obj:`numpy.full`, but always ``dtype=float32`` and
    ``order="F"``.

    Parameters
    ----------
    shape : int or tuple of int
        Shape of the new array.
    fill_value : scalar
        Value to fill every element with.

    Returns
    -------
    Array
        Fortran-ordered, float32 array of the given shape, filled with
        ``fill_value``.
    """
    return np.full(shape, fill_value, dtype=np.float32, order="F")


def allocate_or_reuse(out, shape, dtype=np.float32):
    """Allocate output array if not provided, otherwise reuse existing array.

    Helper function for functions that accept an optional `out` parameter.
    If ``out is None``, allocates a new F-contiguous zero array with the
    specified shape and dtype. Otherwise returns the provided array.

    Parameters
    ----------
    out : Array or None
        Pre-allocated output array, or None to allocate new array.
    shape : tuple
        Shape of array to allocate if out is None.
    dtype : numpy dtype, optional
        Data type for new array. Default is np.float32.

    Returns
    -------
    Array
        Either the provided `out` array or a newly allocated zero array.

    Examples
    --------
    >>> def my_function(x, out=None):
    ...     out = allocate_or_reuse(out, x.shape)
    ...     # ... compute results into out ...
    ...     return out
    """
    if out is None:
        return np.zeros(shape, dtype=dtype, order="F")
    else:
        return out


def bcast_if_needed(a, shape):
    """Broadcast ``a`` to ``shape`` only if it doesn't already have it.

    A shape-tuple comparison is far cheaper than :func:`numpy.broadcast_to`
    itself, so this is a near-zero-cost no-op on the common path where
    ``a`` is already ``shape`` -- e.g. a hot-path setter that documents its
    inputs as "must broadcast to X" for callers that need it, but whose
    actual callers already pass exactly ``X``-shaped arrays.

    Parameters
    ----------
    a : array_like
        Candidate array; may already have ``shape`` or be broadcastable to it.
    shape : tuple
        Target shape.

    Returns
    -------
    Array
        ``a`` unchanged if ``a.shape == shape``, otherwise
        ``np.broadcast_to(a, shape)``.
    """
    if getattr(a, "shape", None) == shape:
        return a
    return np.broadcast_to(a, shape)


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


def rss_bytes():
    """Resident and peak-resident memory of this process, in bytes.

    Reads ``VmRSS``/``VmHWM`` from ``/proc/self/status``, so the peak is the
    kernel's own high-water mark: it covers transients that came and went
    between two calls, which sampling ``VmRSS`` alone would miss. Where
    ``/proc`` is unavailable (non-Linux) both come back as ``0``, so callers on
    a debug-logging path never have to branch.

    Returns
    -------
    tuple of int
        ``(rss, peak_rss)`` in bytes.
    """
    try:
        with open("/proc/self/status") as f:
            status = f.read()
    except OSError:
        return 0, 0
    out = []
    for field in ("VmRSS", "VmHWM"):
        match = re.search(rf"^{field}:\s+(\d+) kB", status, re.MULTILINE)
        out.append(int(match.group(1)) * 1024 if match else 0)
    return tuple(out)


def meshgrid3(xv, rv, tv):
    """Create 3D coordinate rectangular meshgrid.

    This function combines the common pattern of creating a 3D meshgrid
    and stacking the results into a single coordinate array. It preserves
    the input dtype unless the inputs have mixed dtypes.

    Parameters
    ----------
    xv : array_like
        X-coordinate vector.
    rv : array_like
        R-coordinate vector.
    tv : array_like
        Theta-coordinate vector.

    Returns
    -------
    Array, shape (len(xv), len(rv), len(tv), 3)
        Coordinate array with [x, r, t] components.

    Examples
    --------
    >>> xv = np.linspace(0, 1, 3)
    >>> rv = np.linspace(1, 2, 4)
    >>> tv = np.linspace(0, np.pi, 5)
    >>> xrt = meshgrid3(xv, rv, tv)
    >>> xrt.shape
    (3, 4, 5, 3)
    """
    xm, rm, tm = np.meshgrid(xv, rv, tv, indexing="ij")
    return np.stack([xm, rm, tm], axis=-1)


def linmesh3(x, r, t, shape):
    """Create 3D coordinate meshgrid from ranges and shape.

    This function creates linearly spaced vectors from coordinate ranges and
    then generates a 3D meshgrid using :func:`meshgrid3`. It combines the
    common pattern of creating linspace vectors and then meshing them.

    Parameters
    ----------
    x : tuple or array_like
        Axial coordinate range [x_min, x_max].
    r : tuple or array_like
        Radial coordinate range [r_min, r_max].
    t : tuple or array_like
        Angular coordinate range [t_min, t_max].
    shape : tuple
        Shape of the grid (ni, nj, nk).

    Returns
    -------
    Array, shape (ni, nj, nk, 3)
        Coordinate array with (x, r, t) components, dtype=float32.

    Examples
    --------
    >>> xrt = linmesh3([0, 1], [1, 2], [0, np.pi], (3, 4, 5))
    >>> xrt.shape
    (3, 4, 5, 3)
    >>> xrt.dtype
    dtype('float32')
    """
    ni, nj, nk = shape
    xv = np.linspace(x[0], x[1], ni, dtype=np.float32)
    rv = np.linspace(r[0], r[1], nj, dtype=np.float32)
    tv = np.linspace(t[0], t[1], nk, dtype=np.float32)
    return meshgrid3(xv, rv, tv)


def pol_to_pseudocart(xrt, inplace=False):
    """Convert (x, r, θ) coordinates to pseudo-Cartesian (x, r, rθ).

    In the pseudo-Cartesian system, the theta coordinate is multiplied by
    the radial coordinate to give rθ, which behaves like a Cartesian
    coordinate for distance calculations in cylindrical coordinates.

    Parameters
    ----------
    xrt : array_like
        Input coordinates with shape (..., 3) where the last dimension
        contains [x, r, θ] coordinates.
    inplace : bool, optional
        If True, modify the input array in-place. If False (default),
        return a copy with the conversion applied.

    Returns
    -------
    Array
        Coordinates with shape (..., 3) containing [x, r, rθ].
        If inplace=True, returns the modified input array.
        If inplace=False, returns a new array.
    """
    if inplace:
        xrt[..., 2] *= xrt[..., 1]
        return xrt
    else:
        result = xrt.copy()
        result[..., 2] *= result[..., 1]
        return result


def extent(*args):
    """Calculate per-component min and max values.

    Parameters
    ----------
    *args : array_like
        Arrays to compute the extent of, must have same number of
        dimensions, and same trailing dimension if ndim > 1.

    Returns
    -------
    Array, shape (2, ...)
        Extent array where extent[0, ...] contains minimum values and
        extent[1, ...] contains maximum values.
    """

    # Check all args have same ndim
    arrays = [np.asarray(arg) for arg in args]
    ndims = [arr.ndim for arr in arrays]
    ndim = ndims[0]
    assert all(nd == ndim for nd in ndims), "All arguments must have same ndim"

    # Determine axes to take min/max over
    axes = tuple(range(ndim - 1)) if ndim > 1 else (0,)

    # Find extent over axes of all arrays
    min_vals = np.stack([np.min(arr, axis=axes) for arr in arrays]).min(axis=0)
    max_vals = np.stack([np.max(arr, axis=axes) for arr in arrays]).max(axis=0)

    return np.stack([min_vals, max_vals])


def bounding_box(xyz):
    """Calculate bounding box vertices from Cartesian coordinates.

    Parameters
    ----------
    xyz : array_like, shape (N, 3)
        Cartesian coordinates [x, y, z] with components on last axis

    Returns
    -------
    Array, shape (8, 3)
        Eight vertices of the bounding box representing all combinations
        of (min/max x, min/max y, min/max z)
    """
    xyz = np.asarray(xyz)
    assert xyz.shape[-1] == 3, "xyz must have 3 components on last axis"

    # Get the per-component extent (min/max) of the coordinates
    xyz_extent = extent(xyz)  # Shape (2, 3)

    # Generate all 8 combinations using meshgrid
    meshes = np.meshgrid(*xyz_extent.T, indexing="ij")
    vertices = np.stack([mesh.ravel() for mesh in meshes], axis=1)

    return vertices


def cumsum0(x, axis=None):
    """Cumulative sum of `x`, starting from an explicit zero.

    Unlike :func:`numpy.cumsum`, the result is one longer than the input along
    `axis`, so a cumulative quantity built from the differences of an array
    indexes alongside that array rather than one short of it.

    Parameters
    ----------
    x : array_like
        Values to sum.
    axis : int, optional
        Axis to sum along. If None, `x` is flattened first, as for
        :func:`numpy.cumsum`.

    Returns
    -------
    Array
        Cumulative sum with a leading zero along `axis`, in the dtype
        :func:`numpy.cumsum` gives.

    Examples
    --------
    >>> cumsum0([1.0, 2.0, 3.0])
    array([0., 1., 3., 6.])
    """
    x = np.asarray(x)
    if axis is None:
        x, axis = x.ravel(), 0
    c = np.cumsum(x, axis=axis)
    # Into a preallocated array, which `np.insert` takes several times as long
    shape = list(c.shape)
    shape[axis] += 1
    out = np.empty(shape, dtype=c.dtype)
    head = (slice(None),) * (axis % c.ndim)
    out[head + (slice(0, 1),)] = 0
    out[head + (slice(1, None),)] = c
    return out


def cumtrapz0(y, x, axis=-1):
    """Cumulative trapezoidal integral of `y` over `x`, starting from zero.

    The same sum as ``scipy.integrate.cumulative_trapezoid``, but one
    longer along `axis`, with an explicit zero first, so the integral indexes
    alongside the integrand.

    Parameters
    ----------
    y : array_like
        Integrand.
    x : array_like
        Sample points, either the same shape as `y` or one-dimensional and as
        long as `y` is along `axis`.
    axis : int
        Axis to integrate along.

    Returns
    -------
    Array
        Cumulative integral, the same shape as `y`.

    Examples
    --------
    >>> cumtrapz0([1.0, 1.0, 1.0], [0.0, 1.0, 3.0])
    array([0., 1., 3.])
    """
    y = np.asarray(y)
    x = np.asarray(x)
    axis = axis % y.ndim
    if x.ndim == 1:
        dx = np.diff(x)
        dx = dx.reshape((-1,) + (1,) * (y.ndim - 1 - axis))
    else:
        dx = np.diff(x, axis=axis)
    head = (slice(None),) * axis
    lo = y[head + (slice(None, -1),)]
    hi = y[head + (slice(1, None),)]
    return cumsum0(dx * (hi + lo) / 2.0, axis=axis)


def arc_length(xr):
    """Total arc length of a curve.

    Parameters
    ----------
    xr : array_like, shape (npts, ..., n)
        Points along the curve, the first axis running along it and the last
        holding their components.

    Returns
    -------
    Array, shape (...)
        Length of each curve.
    """
    dxr = np.diff(xr, n=1, axis=0) ** 2.0
    return np.sum(np.sqrt(np.sum(dxr, axis=-1)), axis=0)


def cum_arc_length(xr):
    """Arc length to each point of a curve, starting from zero.

    Parameters
    ----------
    xr : array_like, shape (npts, ..., n)
        Points along the curve, the first axis running along it and the last
        holding their components.

    Returns
    -------
    Array, shape (npts, ...)
        Distance along the curve to each point, zero at the first.
    """
    dxr = np.diff(xr, n=1, axis=0) ** 2.0
    return cumsum0(np.sqrt(np.sum(dxr, axis=-1)), axis=0)


def interp1d(x, y, extrapolate="linear", axis=0, kind="natural"):
    r"""Cubic interpolant through `x, y`, with a choice of extrapolation.

    Inside the data, `kind` picks the curve:

    ``"natural"``
        The natural cubic spline, twice continuously differentiable with zero
        second derivative at both ends.
    ``"pchip"``
        The monotone piecewise cubic Hermite interpolant of Fritsch and
        Carlson, as ``scipy.interpolate.PchipInterpolator``. Only once
        differentiable, but it never overshoots: between any two points the
        curve stays within their values, and a local extremum of the data is
        flat in the curve.

    Beyond the data, `extrapolate` decides:

    ``"linear"``
        Straight lines continuing the end slopes. Unlike the end cubics, these
        never turn away from what the data implies.
    ``"const"``
        The end values held.
    ``"cubic"``
        The end intervals' cubics continued, as ``scipy.interpolate``
        extrapolates.

    One point is a constant everywhere and two points a straight line, for
    either `kind`, so ``"cubic"`` and ``"linear"`` agree there; ``"const"``
    still holds the end values beyond them.

    Parameters
    ----------
    x : array_like, shape (n,)
        Strictly increasing sample points, at least one.
    y : array_like
        Values, `n` long along `axis`.
    extrapolate : {"linear", "const", "cubic"}
        How the curve continues beyond the outermost points.
    axis : int
        Axis of `y` that runs along `x`.
    kind : {"natural", "pchip"}
        Which cubic joins the points.

    Returns
    -------
    callable
        Takes query points `xq` of any shape and returns float64 values
        shaped as `y` with `axis` replaced by the shape of `xq`.

    Examples
    --------
    >>> f = interp1d([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], extrapolate="const")
    >>> f([-1.0, 1.0, 3.0])
    array([0., 1., 0.])
    """
    if extrapolate not in ("linear", "const", "cubic"):
        raise ValueError(
            "extrapolate must be one of 'linear', 'const' or 'cubic', "
            f"got {extrapolate!r}."
        )
    if kind not in ("natural", "pchip"):
        raise ValueError(f"kind must be one of 'natural' or 'pchip', got {kind!r}.")

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    axis = axis % y.ndim
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"x must be one-dimensional and not empty, got {x.shape}.")
    if y.shape[axis] != x.size:
        raise ValueError(
            f"y has {y.shape[axis]} points along axis {axis} against {x.size} in x."
        )
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("x must be strictly increasing.")

    # Points along the first axis from here on, put back on evaluation
    y = np.moveaxis(y, axis, 0)
    n = x.size

    def reshape(values, xq):
        values = values.reshape(xq.shape + y.shape[1:])
        return np.moveaxis(values, range(xq.ndim), range(axis, axis + xq.ndim))

    if n == 1:

        def constant(xq):
            xq = np.asarray(xq, dtype=np.float64)
            return reshape(np.broadcast_to(y, (xq.size,) + y.shape[1:]).copy(), xq)

        return constant

    h = np.diff(x).reshape((-1,) + (1,) * (y.ndim - 1))
    d = np.diff(y, axis=0) / h

    if kind == "natural":
        # Second derivatives, zero at the ends, from the tridiagonal system
        # for the interior ones, solved by the Thomas algorithm over all
        # columns
        M = np.zeros_like(y)
        if n > 2:
            sub, diag, sup = h[:-1], 2.0 * (h[:-1] + h[1:]), h[1:]
            rhs = 6.0 * (d[1:] - d[:-1])
            c_prime = np.empty_like(diag)
            r_prime = np.empty_like(rhs)
            c_prime[0] = sup[0] / diag[0]
            r_prime[0] = rhs[0] / diag[0]
            for i in range(1, n - 2):
                denom = diag[i] - sub[i] * c_prime[i - 1]
                c_prime[i] = sup[i] / denom
                r_prime[i] = (rhs[i] - sub[i] * r_prime[i - 1]) / denom
            M[n - 2] = r_prime[n - 3]
            for i in range(n - 4, -1, -1):
                M[i + 1] = r_prime[i] - c_prime[i] * M[i + 2]

        # Each interval as a cubic in the distance from its left end, so the
        # curve passes through every point exactly
        b = d - h * (2.0 * M[:-1] + M[1:]) / 6.0
        c = M[:-1] / 2.0
        e = (M[1:] - M[:-1]) / (6.0 * h)
        slope_hi = d[-1] + h[-1] * (M[-2] + 2.0 * M[-1]) / 6.0

    else:
        # Slopes at the points: zero at a local extremum of the data, else a
        # weighted harmonic mean of the secants either side
        m = np.empty_like(y)
        if n == 2:
            m[:] = d
        else:
            w1 = 2.0 * h[1:] + h[:-1]
            w2 = h[1:] + 2.0 * h[:-1]
            same = np.sign(d[:-1]) * np.sign(d[1:]) > 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = (w1 / d[:-1] + w2 / d[1:]) / (w1 + w2)
                m[1:-1] = np.where(same, 1.0 / inv, 0.0)
            m[0] = _pchip_end_slope(h[0], h[1], d[0], d[1])
            m[-1] = _pchip_end_slope(h[-1], h[-2], d[-1], d[-2])

        # Each interval as the cubic Hermite in the distance from its left
        # end with those slopes
        b = m[:-1]
        c = (3.0 * d - 2.0 * m[:-1] - m[1:]) / h
        e = (m[:-1] + m[1:] - 2.0 * d) / h**2
        slope_hi = m[-1]

    def spline(xq):
        xq = np.asarray(xq, dtype=np.float64)
        xf = xq.ravel()
        i = np.clip(np.searchsorted(x, xf, side="right") - 1, 0, n - 2)
        dx = (xf - x[i]).reshape((-1,) + (1,) * (y.ndim - 1))
        out = y[i] + dx * (b[i] + dx * (c[i] + dx * e[i]))

        if extrapolate != "cubic":
            lo, hi = xf < x[0], xf > x[-1]
            if extrapolate == "const":
                out[lo] = y[0]
                out[hi] = y[-1]
            else:
                out[lo] = y[0] + (xf[lo] - x[0]).reshape(dx[lo].shape) * b[0]
                out[hi] = y[-1] + (xf[hi] - x[-1]).reshape(dx[hi].shape) * slope_hi

        return reshape(out, xq)

    return spline


def _pchip_end_slope(h0, h1, d0, d1):
    """End slope of a PCHIP from a one-sided three-point estimate.

    Zeroed if it opposes the end secant `d0`, and limited to three times it
    if the data turn over at the next point, which keeps the end interval
    monotone.
    """
    m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    m = np.where(np.sign(m) != np.sign(d0), 0.0, m)
    clip = (np.sign(d0) != np.sign(d1)) & (np.abs(m) > np.abs(3.0 * d0))
    return np.where(clip, 3.0 * d0, m)


def _segment_conformal(ds, r0, r1):
    r"""Conformal distance along straight meridional segments.

    With :math:`r` varying linearly from `r0` to `r1` over a segment of
    meridional length `ds`, the integral has a closed form,

    .. math::

        \Delta m' = \int_0^1 \frac{\mathrm{d}s\,\mathrm{d}t}
                              {r_0 + t(r_1 - r_0)}
                  = \frac{\mathrm{d}s}{r_1 - r_0} \ln \frac{r_1}{r_0},

    tending to :math:`\mathrm{d}s / r_0` as :math:`r_1 \to r_0`. Evaluating it
    rather than quadrating leaves no discretisation error of its own: a
    polyline's conformal distance is exact for that polyline.
    """
    dr = r1 - r0

    # The logarithmic form loses all its significant figures as dr -> 0, where
    # it is a ratio of two vanishing quantities, so the cylindrical limit is
    # taken directly. The switch is on a relative tolerance because dr and r
    # are both lengths and only their ratio says whether the segment is
    # conical or cylindrical.
    conical = np.abs(dr) > 1e-6 * np.abs(r0 + r1)
    dr_safe = np.where(conical, dr, 1.0)
    r_mid = 0.5 * (r0 + r1)

    return np.where(
        conical,
        ds / dr_safe * np.log(np.where(conical, r1 / r0, 1.0)),
        ds / r_mid,
    )


def unwrap_meridional(xr_curve, xr_query):
    r"""Unwrap meridional coordinates onto conformal distance along a curve.

    Returns the conformal (or "blade-to-blade") meridional coordinate

    .. math::

        m' = \int \frac{\mathrm{d}m}{r},
        \qquad \mathrm{d}m = \sqrt{\mathrm{d}x^2 + \mathrm{d}r^2},

    integrated along `xr_curve` from its first point. Paired with
    :math:`\theta` in radians, :math:`m'` spans a conformal plane: angles and
    aspect ratios are preserved, so an aerofoil section drawn on
    :math:`(m', \theta)` axes keeps its shape at any radius.

    The coordinate is a property of the *curve*, not of any grid: every query
    point is referred to one datum by one integration, so points from
    different blocks --- or from different cuts of the same machine --- come
    back on a common scale with nothing to match up afterwards. Where the
    curve is the same one passed to :func:`ember.cut.structured_multiblock`,
    the coordinate and the surface it describes are exactly consistent.

    Query points are projected onto the curve and their perpendicular offset
    discarded, so points lying near it rather than exactly on it --- the
    vertices of an unstructured cut from :func:`ember.cut.unstructured`, say, or a blade
    surface --- are handled without special-casing. A point beyond either end
    clamps to that end.

    Parameters
    ----------
    xr_curve : array_like, shape (n_point, 2)
        Meridional :math:`(x, r)` polyline defining the curve, in order.
        Must not touch the axis, where :math:`m'` diverges.
    xr_query : array_like, shape (..., 2)
        Meridional :math:`(x, r)` coordinates to evaluate.

    Returns
    -------
    Array, shape (...)
        Conformal distance :math:`m'` [-] at each query point, zero at the
        first point of the curve.

    Raises
    ------
    ValueError
        If the curve has fewer than two points, or reaches the axis.

    Examples
    --------
    >>> curve = np.array([[0.0, 2.0], [1.0, 2.0]])  # cylindrical, r = 2
    >>> float(unwrap_meridional(curve, np.array([1.0, 2.0])))  # m' = m / r
    0.5
    """
    xr_curve = np.asarray(xr_curve, dtype=np.float64)
    xr_query = np.asarray(xr_query, dtype=np.float64)

    if xr_curve.ndim != 2 or xr_curve.shape[-1] != 2:
        raise ValueError(f"Expected xr_curve shape (n_point, 2), got {xr_curve.shape}")
    if len(xr_curve) < 2:
        raise ValueError("A meridional curve needs at least two points")
    if xr_query.shape[-1] != 2:
        raise ValueError(f"Expected xr_query shape (..., 2), got {xr_query.shape}")
    if np.any(xr_curve[:, 1] <= 0.0):
        raise ValueError("Conformal distance diverges on the axis, so r must be > 0")

    start, end = xr_curve[:-1], xr_curve[1:]
    delta = end - start
    ds = np.sqrt(np.sum(delta**2, axis=-1))

    # Cumulative conformal distance at each vertex, zero at the first.
    mp_start = np.concatenate(
        [[0.0], np.cumsum(_segment_conformal(ds, start[:, 1], end[:, 1]))]
    )[:-1]

    query = xr_query.reshape(-1, 2)
    mp = np.zeros(len(query))
    nearest = np.full(len(query), np.inf)

    # Looped over segments rather than broadcast against them: a curve is
    # short and a grid is not, so this costs one pass per segment but never
    # materialises an (n_query, n_segment) array.
    for i, (p0, d, length) in enumerate(zip(start, delta, ds)):
        if length == 0.0:
            continue

        # Position along this segment of the closest point on it, clamped to
        # the segment so the ends extrapolate flat rather than off the curve.
        offset = query - p0
        t = np.clip(offset @ d / (length**2), 0.0, 1.0)

        distance = np.sqrt(np.sum((offset - t[:, None] * d) ** 2, axis=-1))
        closer = distance < nearest

        # The same closed form as the whole segment, stopped at the projected
        # point, so a query at t = 1 gives exactly the next vertex's value.
        r_projected = p0[1] + t * d[1]
        mp_partial = _segment_conformal(t * length, p0[1], r_projected)

        nearest = np.where(closer, distance, nearest)
        mp = np.where(closer, mp_start[i] + mp_partial, mp)

    return array(mp.reshape(xr_query.shape[:-1]))


def cart_to_pol(xyz, Vxyz, perm=(0, 1, 2), signs=(1, 1, 1)):
    r"""Convert Cartesian coordinates and velocities to polar form.

    Inverts the ember :math:`(x, r, \theta)` convention described at
    :ref:`coordinate-system`, i.e. the map implemented by :func:`pol_to_cart`:

    .. math::

        y = r \cos\theta, \qquad z = -r \sin\theta

    This function takes Cartesian data stacked on the last axis, and returns
    polar data of the same shape, e.g. for setting a block's raw coordinates
    and velocities :attr:`~ember.block.Block.xrt` and
    :attr:`~ember.block.Block.Vxrt` after reading a Cartesian solution.

    ``perm`` and ``signs`` arguments, when supplied, reorient the input before
    conversion, for source data that doesn't already follow our
    Cartesian axis order or sense. ``perm=(1, 0, 2)`` swaps :math:`x` and :math:`y`
    values at every point. ``signs[i] = -1`` negates the (already permuted)
    component ``i``. A mesh authored with :math:`z` pointing the opposite
    way to our convention should be read with ``signs=(1, 1, -1)``, for example.

    Parameters
    ----------
    xyz : array_like, shape (..., 3)
        Cartesian coordinates (x, y, z) with components on last axis
    Vxyz : array_like, shape (..., 3)
        Cartesian velocity components (Vx, Vy, Vz) with components on last axis
    perm : tuple of int, optional
        Coordinate permutation (0, 1, 2) -> reordered indices. Default: (0, 1, 2)
    signs : tuple of int, optional
        Coordinate signs (-1 or 1 for each axis). Default: (1, 1, 1)

    Returns
    -------
    xrt : Array, shape (..., 3)
        Polar coordinates (x, r, t) with components on last axis
    Vxrt : Array, shape (..., 3)
        Polar velocity components (Vx, Vr, Vt) with components on last axis
    """
    # Use double precision for intermediate calculations
    xyz = np.asarray(xyz, dtype=np.float64)
    Vxyz = np.asarray(Vxyz, dtype=np.float64)
    signs = np.array(signs, dtype=np.float64)

    # Apply coordinate transformation
    xyz_transformed = xyz[..., perm] * signs
    Vxyz_transformed = Vxyz[..., perm] * signs

    # Extract transformed coordinates
    x = xyz_transformed[..., 0]
    y = xyz_transformed[..., 1]
    z = xyz_transformed[..., 2]

    # Convert to polar coordinates
    r = np.sqrt(y**2 + z**2)
    t = np.arctan2(-z, y)

    # Handle angle wrapping: ensure t is in [0, 2π] to match typical CFD convention
    t = np.where(t < 0, t + 2 * np.pi, t)

    # Compute trigonometric functions from coordinates (more accurate than cos/sin of arctan2)
    cos_t = y / r
    sin_t = -z / r

    # Extract transformed velocities
    Vx = Vxyz_transformed[..., 0]
    Vy = Vxyz_transformed[..., 1]
    Vz = Vxyz_transformed[..., 2]

    # Convert to polar velocities (reuse cos_t, sin_t)
    Vr = Vy * cos_t - Vz * sin_t
    Vt = -Vy * sin_t - Vz * cos_t

    # Assemble results
    xrt = np.stack([x, r, t], axis=-1)
    Vxrt = np.stack([Vx, Vr, Vt], axis=-1)

    # Convert back to float32
    xrt = xrt.astype(np.float32)
    Vxrt = Vxrt.astype(np.float32)

    return xrt, Vxrt


def pol_to_cart(xrt, Vxrt, perm=(0, 1, 2), signs=(1, 1, 1)):
    r"""Convert polar coordinates and velocities to Cartesian form.

    The reverse of :func:`cart_to_pol`. Implements the ember :math:`(x, r,
    \theta)` convention described at :ref:`coordinate-system`:

    .. math::

        y = r \cos\theta, \qquad z = -r \sin\theta

    The inputs are typically read from :attr:`~ember.block.Block.xrt` and
    :attr:`~ember.block.Block.Vxrt`; the returned arrays are
    Cartesian data of the same shape.

    ``perm`` and ``signs`` reorient the output after conversion, for a target
    convention that isn't ember's own axis order or sense.
    ``perm[i]`` says which converted component
    supplies output component ``i``, and then ``signs[i] = -1`` negates the
    (already permuted) component ``i``.

    Note that reorientation is applied on the way in by :func:`cart_to_pol` but
    on the way out here, so the two are not simply symmetric for general
    ``perm`` and ``signs``. :meth:`ember.grid.Grid.align_cart_unstr` detects
    the correct orientation to align with a destination grid automatically when
    given Cartesian data.

    Parameters
    ----------
    xrt : array_like, shape (..., 3)
        Polar coordinates (x, r, t) with components on last axis
    Vxrt : array_like, shape (..., 3)
        Polar velocity components (Vx, Vr, Vt) with components on last axis
    perm : tuple of int, optional
        Coordinate permutation (0, 1, 2) -> reordered indices. Default: (0, 1, 2)
    signs : tuple of int, optional
        Coordinate signs (-1 or 1 for each axis). Default: (1, 1, 1)

    Returns
    -------
    xyz : Array, shape (..., 3)
        Cartesian coordinates (x, y, z) with components on last axis
    Vxyz : Array, shape (..., 3)
        Cartesian velocity components (Vx, Vy, Vz) with components on last axis
    """
    # Use double precision for intermediate calculations
    xrt = np.asarray(xrt, dtype=np.float64)
    Vxrt = np.asarray(Vxrt, dtype=np.float64)
    signs = np.array(signs, dtype=np.float64)

    # Extract polar coordinates
    x = xrt[..., 0]
    r = xrt[..., 1]
    t = xrt[..., 2]

    # Compute trigonometric functions once
    cos_t = np.cos(t)
    sin_t = np.sin(t)

    # Convert to Cartesian coordinates
    y = r * cos_t
    z = -r * sin_t

    # Extract polar velocities
    Vx = Vxrt[..., 0]
    Vr = Vxrt[..., 1]
    Vt = Vxrt[..., 2]

    # Convert to Cartesian velocities (reuse cos_t, sin_t)
    Vy = Vr * cos_t - Vt * sin_t
    Vz = -Vr * sin_t - Vt * cos_t

    # Assemble Cartesian coordinates and velocities
    xyz = np.stack([x, y, z], axis=-1)
    Vxyz = np.stack([Vx, Vy, Vz], axis=-1)

    # Apply permutation and signs
    xyz = xyz[..., perm] * signs
    Vxyz = Vxyz[..., perm] * signs

    # Convert back to float32
    xyz = xyz.astype(np.float32)
    Vxyz = Vxyz.astype(np.float32)

    return xyz, Vxyz


def matmat(A, B):
    """Matrix-matrix multiplication over trailing dimensions.

    Performs matrix multiplication on stacks of matrices where the matrices
    are stored in the trailing dimensions. This is optimized for arrays with
    matrix data in the last two dimensions and arbitrary leading dimensions.

    Parameters
    ----------
    A : Array, shape (..., m, k)
        First input array with matrices in trailing dimensions.
    B : Array, shape (..., k, n)
        Second input array with matrices in trailing dimensions.

    Returns
    -------
    Array, shape (..., m, n)
        Result of matrix multiplication A @ B for each corresponding pair
        of matrices in the trailing dimensions. Uses f32 precision and
        Fortran ordering for optimal performance.

    Examples
    --------
    >>> # Stack of 2x2 matrices
    >>> A = np.random.randn(10, 5, 2, 2).astype(np.float32, order='F')
    >>> B = np.random.randn(10, 5, 2, 2).astype(np.float32, order='F')
    >>> C = matmat(A, B)  # Shape: (10, 5, 2, 2)

    >>> # Single matrix multiplication
    >>> A = np.eye(3, dtype=np.float32, order='F')
    >>> B = np.ones((3, 3), dtype=np.float32, order='F')
    >>> C = matmat(A, B)  # C = B
    """
    result = np.einsum("...ik,...kj->...ij", A, B)
    return np.asfortranarray(result.astype(f32))


def rotation_matrices(chi):
    r"""Build a paired 2x2 rotation matrix and its inverse from a meridional-plane angle.

    Both :class:`~ember.patch.RevolutionPatch`'s interface frame and
    :func:`~ember.block_util.resolve_to_interface` rotate a velocity pair
    :math:`(V_x, V_r)` by the same convention, so this is the one place that
    convention is written down:

    .. math::

        V_n &= \cos\chi\, V_x + \sin\chi\, V_r \\
        V_s &= -\sin\chi\, V_x + \cos\chi\, V_r

    ``rot_from`` is the transpose of ``rot_to`` -- the rotation is
    orthogonal -- so it undoes exactly this and nothing has to be re-derived
    to invert it.

    Parameters
    ----------
    chi : float or Array
        Angle [rad] of the frame axis from :math:`+x`, any shape.

    Returns
    -------
    rot_to, rot_from : Array, shape ``chi.shape + (2, 2)``
        ``rot_to`` turns :math:`(V_x, V_r)` into :math:`(V_n, V_s)`;
        ``rot_from`` turns :math:`(V_n, V_s)` back into :math:`(V_x, V_r)`.
    """
    chi = np.asarray(chi)
    c = np.cos(chi).astype(f32)
    s = np.sin(chi).astype(f32)
    rot_to = np.empty(c.shape + (2, 2), dtype=f32, order="F")
    rot_to[..., 0, 0] = c
    rot_to[..., 0, 1] = s
    rot_to[..., 1, 0] = -s
    rot_to[..., 1, 1] = c
    rot_from = np.empty_like(rot_to)
    rot_from[..., 0, 0] = c
    rot_from[..., 0, 1] = -s
    rot_from[..., 1, 0] = s
    rot_from[..., 1, 1] = c
    return rot_to, rot_from


def matvec(A, b, out=None):
    """Matrix-vector multiplication using einsum over trailing dimensions.

    Parameters
    ----------
    A : Array, shape (..., n, m)
        Input matrices with matrix dimensions in the last two axes.
    b : Array, shape (..., m)
        Input vectors with vector dimension in the last axis.
    out : Array, shape (..., n), optional
        Preallocated array to write the result into, sparing a new
        allocation.

    Returns
    -------
    Array, shape (..., n)
        Result of matrix-vector multiplication A @ b for each corresponding
        matrix and vector in the trailing dimensions. Uses f32 precision and
        Fortran ordering for optimal performance.

    Notes
    -----
    When ``out`` is given, ``A`` and ``b`` are checked against two specific
    hot-path shapes -- the per-grid-point 5x5 Jacobian contractions the
    solver runs every iteration -- and dispatched to a specialised Fortran
    kernel if they match. Any other shape combination falls back to
    ``numpy.matmul(..., out=...)``, which is still correct but without the
    specialised kernel. Either way ``out`` is updated in place and returned
    by identity.

    The two fast-path shapes, with ``b.shape[-1]`` fixed at 5 in every case:

    - **Single batch axis**: ``b.shape == (N, 5)`` and ``A.shape == (N, 5, 5)`` -- one matrix per vector, no broadcasting.
    - **Three-dimensional grid with one broadcast**: ``b.shape === (ni, nj, nk, 5)``,
      and ``A.shape`` one of:

      - ``(ni, nj, 1, 5, 5)`` -- one matrix per :math:`(i,j)`, shared
        across :math:`k`
      - ``(1, 1, nk, 5, 5)`` -- one matrix per :math:`k`, shared across
        :math:`(i,j)`
      - ``(ni, 1, 1, 5, 5)`` -- one matrix per :math:`i`, shared across
        :math:`(j,k)`

      A parallel set of kernels handles the same three broadcast patterns
      for ``b.shape[-1] == 2`` instead of 5.
      Any other broadcast pattern within the 3-grid-axis case,  including
      a full ``A`` shape ``(ni, nj, nk, n, m)`` with no broadcast axis at
      all, falls back to :obj:`numpy.matmul`.

    Examples
    --------
    >>> # Stack of 3x3 matrices with 3-element vectors
    >>> A = np.random.randn(10, 5, 3, 3).astype(np.float32, order='F')
    >>> b = np.random.randn(10, 5, 3).astype(np.float32, order='F')
    >>> y = matvec(A, b)  # Shape: (10, 5, 3)

    >>> # Single matrix-vector multiplication
    >>> A = np.eye(3, dtype=np.float32, order='F')
    >>> b = np.array([1, 2, 3], dtype=np.float32, order='F')
    >>> y = matvec(A, b)  # y = b

    >>> # Write into a preallocated buffer instead of allocating
    >>> A = np.random.randn(4, 5, 5).astype(np.float32, order='F')
    >>> b = np.random.randn(4, 5).astype(np.float32, order='F')
    >>> out = np.empty((4, 5), dtype=np.float32, order='F')
    >>> matvec(A, b, out=out) is out
    True
    """
    if out is not None:
        ndim = b.ndim - 1
        if ndim == 1:
            ember.fortran.matvec5(A, b, out)
        elif ndim == 3:
            # The two-axis broadcasts are tested before the one-axis one: an
            # (ni, 1, 1) matrix also satisfies the A.shape[2] == 1 test that
            # selects _bcast_j, so checking _bcast_j first would make _bcast_i
            # unreachable and hand the j kernel an nj it cannot use.
            if A.shape[-1] == 2:
                if A.shape[0] == 1 and A.shape[1] == 1:
                    ember.fortran.matvec2_bcast_k(A, b, out)
                elif A.shape[1] == 1 and A.shape[2] == 1:
                    ember.fortran.matvec2_bcast_i(A, b, out)
                elif A.shape[2] == 1:
                    ember.fortran.matvec2_bcast_j(A, b, out)
                else:
                    np.matmul(A, b[..., np.newaxis], out=out[..., np.newaxis])
            elif A.shape[0] == 1 and A.shape[1] == 1:
                ember.fortran.matvec5_bcast_k(A, b, out)
            elif A.shape[1] == 1 and A.shape[2] == 1:
                ember.fortran.matvec5_bcast_i(A, b, out)
            elif A.shape[2] == 1:
                ember.fortran.matvec5_bcast_j(A, b, out)
            else:
                np.matmul(A, b[..., np.newaxis], out=out[..., np.newaxis])
        else:
            np.matmul(A, b[..., np.newaxis], out=out[..., np.newaxis])
        return out
    result = np.matmul(A, b[..., np.newaxis]).squeeze(-1)
    return np.asfortranarray(result.astype(f32))


def resample_factor(vector, factor, mult=1):
    """Resample a vector to `factor` times as many cells, keeping its spacing.

    Values between the old nodes come from a monotone piecewise cubic in index
    space (PCHIP, Fritsch-Butland slopes), the rule
    :func:`ember.block_util.resample` uses for coordinates, so a stretched
    distribution stays smoothly stretched. The ends, and any old node that
    lands on a new one, are copied exactly.

    Parameters
    ----------
    vector : array_like, shape (n,)
        Values to resample, usually a monotonic grid distribution.
    factor : float
        Factor on the number of cells, positive. Above one refines.
    mult : int
        Round the new cell count to the nearest multiple of this, and at least
        `mult`, so that a multigrid level can halve it however the factor
        divides: eight keeps three levels. One, the default, rounds to the
        nearest cell.

    Returns
    -------
    Array, shape (m,)
        Resampled values, float32.

    See Also
    --------
    resample_count : the same, to an exact number of points.

    Examples
    --------
    >>> x = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
    >>> len(resample_factor(x, 2.0))
    9
    >>> len(resample_factor(x, 2.0, mult=8))
    9
    """
    vector = np.asarray(vector, dtype=np.float64)
    if len(vector) < 2:
        return vector.astype(np.float32)
    i_crit = np.array([0, len(vector) - 1])
    idx, _ = _resample_indices(len(vector), factor, i_crit, mult)
    return _pchip_segments(vector, i_crit, idx).astype(np.float32)


def resample_count(vector, npts):
    """Resample a vector to exactly `npts` points, keeping its spacing.

    As :func:`resample_factor`, by monotone cubics in index space with the ends
    exact, for a direction whose count is decided elsewhere: one piece of a
    span making up a multigrid count, or matching a neighbour.

    Parameters
    ----------
    vector : array_like, shape (n,)
        Values to resample, at least two.
    npts : int
        Number of points wanted, at least two.

    Returns
    -------
    Array, shape (npts,)
        Resampled values, float32.

    Examples
    --------
    >>> resample_count(np.array([0.0, 1.0, 4.0]), 5)
    array([0.    , 0.3125, 1.    , 2.1875, 4.    ], dtype=float32)
    """
    vector = np.asarray(vector, dtype=np.float64)
    if len(vector) < 2 or int(npts) != npts or npts < 2:
        raise ValueError(
            f"Need at least two points in and out, got {len(vector)} and {npts!r}."
        )
    i_crit = np.array([0, len(vector) - 1])
    idx = np.linspace(0.0, len(vector) - 1.0, int(npts))
    return _pchip_segments(vector, i_crit, idx).astype(np.float32)


def _resample_indices(n, factor, i_crit, mult=1):
    """Fractional old indices of the nodes of a resampled line, and where its
    critical indices land.

    Each segment between consecutive critical indices gets its own span times
    the factor in cells, rounded half up to a multiple of `mult` and at least
    `mult`: a count of the segment alone, not of its place or the other
    segments, so two blocks cut into the same segments across a matched
    interface (see :meth:`ember.grid.Grid.resample`) agree whichever way their
    indices run. Largest remainder on a fixed total would not. The total can
    be off ``round((n - 1) * factor)`` where segments do not divide.

    Parameters
    ----------
    n : int
        Number of old nodes, at least two.
    factor : float
        Factor on the number of cells, positive.
    i_crit : array_like of int
        Strictly increasing old indices to keep, the first zero and the last
        ``n - 1``.
    mult : int
        Cells in each segment a multiple of this.

    Returns
    -------
    ndarray of float64
        Fractional old index of each new node, whole at the critical ones.
    dict
        ``{old critical index: its new index}``.
    """
    if factor <= 0:
        raise ValueError("factor must be positive")
    if int(mult) != mult or mult < 1:
        raise ValueError(f"mult must be a positive integer, got {mult!r}")
    mult = int(mult)
    i_crit = np.asarray(i_crit, dtype=int)
    if len(i_crit) < 2:
        raise ValueError("i_crit must have at least 2 elements")
    if not np.all(np.diff(i_crit) > 0):
        raise ValueError("i_crit must be strictly increasing")
    if i_crit[0] < 0 or i_crit[-1] >= n:
        raise ValueError(f"i_crit must be in range [0, {n - 1}]")

    spans = np.diff(i_crit)
    cells = mult * np.maximum(np.floor(spans * factor / mult + 0.5).astype(int), 1)
    pieces = [
        np.linspace(a, b, c + 1)[:-1] for a, b, c in zip(i_crit[:-1], i_crit[1:], cells)
    ]
    idx = np.concatenate(pieces + [[float(i_crit[-1])]])
    new = np.concatenate(([0], np.cumsum(cells)))
    return idx, {int(ic): int(k) for ic, k in zip(i_crit, new)}


def _pchip_slopes(y):
    """Monotone cubic slopes at the nodes of `y`, on unit index spacing.

    The harmonic mean of the secants either side, zero at an extremum; a
    three-point slope at the ends, kept to the shape of the data; the secant
    when there are only two nodes. The same rule as the Fortran
    ``pchip_resample_3d``.
    """
    n = len(y)
    d = np.diff(y)
    if n == 2:
        return np.array([d[0], d[0]])
    s = np.zeros(n)
    d0, d1 = d[:-1], d[1:]
    same = d0 * d1 > 0.0
    s[1:-1][same] = 2.0 * d0[same] * d1[same] / (d0[same] + d1[same])
    for i, e0, e1 in ((0, d[0], d[1]), (-1, d[-1], d[-2])):
        end = 0.5 * (3.0 * e0 - e1)
        if end * e0 <= 0.0:
            end = 0.0
        elif e0 * e1 < 0.0 and abs(end) > abs(3.0 * e0):
            end = 3.0 * e0
        s[i] = end
    return s


def _pchip_segments(y, i_crit, idx):
    """Values of `y` at fractional indices `idx`, by monotone cubics fitted to
    each segment between consecutive critical indices on its own."""
    n = len(y)
    # Slopes into each interval at its two ends, from its own segment
    m0 = np.empty(n - 1)
    m1 = np.empty(n - 1)
    for a, b in zip(i_crit[:-1], i_crit[1:]):
        s = _pchip_slopes(y[a : b + 1])
        m0[a:b] = s[:-1]
        m1[a:b] = s[1:]

    i0 = np.clip(np.floor(idx).astype(int), 0, n - 2)
    t = np.clip(idx - i0, 0.0, 1.0)
    y0, y1 = y[i0], y[i0 + 1]
    out = (
        y0
        + t * t * (3.0 - 2.0 * t) * (y1 - y0)
        + t * (1.0 - t) ** 2 * m0[i0]
        + t * t * (t - 1.0) * m1[i0]
    )
    # Old nodes exactly, not as the cubic rounds them
    out = np.where(t == 0.0, y0, out)
    return np.where(t == 1.0, y1, out)


def apply_perm_flip(array, perm, flip=()):
    """Apply permutation and flipping to array while preserving coordinate dimension.

    This function applies a permutation and optional flipping to the spatial dimensions
    of an array, while preserving the last dimension (typically coordinates). This is
    commonly used in patch operations for coordinate transformations.

    Parameters
    ----------
    array : Array
        Input array to transform, typically with shape (..., 3) where the last
        dimension contains coordinate components.
    perm : tuple
        Permutation to apply to spatial dimensions (0, 1, 2).
    flip : tuple, optional
        Dimensions to flip after permutation. Default is () (no flipping).

    Returns
    -------
    Array
        Transformed array with permutation and flipping applied to spatial
        dimensions, last dimension preserved.

    Examples
    --------
    >>> coords = np.random.randn(5, 4, 3).astype(np.float32, order='F')
    >>> # Swap i and j dimensions
    >>> transformed = apply_perm_flip(coords, perm=(1, 0, 2))
    >>> transformed.shape == (4, 5, 3)  # i,j swapped, coordinates preserved
    True

    >>> # Swap dimensions and flip along first dimension
    >>> transformed = apply_perm_flip(coords, perm=(1, 0, 2), flip=(0,))
    """
    # Apply permutation to spatial dimensions, keep coordinate index (last dim)
    array_transformed = array.transpose(tuple(perm) + (3,))
    if flip:
        array_transformed = np.flip(array_transformed, axis=flip)
    return array_transformed


def cosine_cluster(n, dtype=np.float32):
    r"""Generate cosine-clustered points from 0 to 1, dense at both ends.

    Produces ``n`` points on the unit interval following a half-cosine
    distribution, which clusters nodes near both endpoints (``zeta = 0`` and
    ``zeta = 1``) and spaces them most coarsely in the middle:

    .. math::

        \zeta_k = \tfrac{1}{2}\left(1 - \cos\frac{\pi k}{n - 1}\right),
        \quad k = 0, \ldots, n - 1.

    The result is symmetric about 0.5 with exact endpoints 0 and 1.

    Parameters
    ----------
    n : int
        Number of points to generate (must be >= 2).
    dtype : data-type
        Precision of the result. Single by default, as for the solver's
        coordinates; double where the points are a parameter to evaluate
        geometry at, since single precision cannot tell the closely spaced
        points near 1 apart: two thousand points put the last cell under a
        millionth, a few single-precision steps.

    Returns
    -------
    Array, shape (n,)
        Cosine-clustered vector from 0 to 1, of `dtype`.

    Examples
    --------
    >>> z = cosine_cluster(5)
    >>> z[0], z[-1]  # exact endpoints
    (0.0, 1.0)
    >>> np.allclose(z + z[::-1], 1.0)  # symmetric
    True
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    return (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n)))).astype(dtype)


def cluster(ni, ER, dmax):
    """Generate geometrically spaced points from 0 to 1 with expansion ratio and max spacing.

    Creates a vector from 0 to 1 with geometrically spaced points, where the spacing
    expands at ratio ER but is capped to maximum size dmax. The algorithm creates an
    initial geometric dx vector, then iteratively adjusts the scaling to achieve
    unit total length while respecting dmax after capping.

    Parameters
    ----------
    ni : int
        Number of points to generate (must be >= 2)
    ER : float
        Expansion ratio for geometric spacing (must be > 0)
    dmax : float
        Maximum allowed spacing between consecutive points (must be > 0)

    Returns
    -------
    Array, shape (ni,)
        Vector from 0 to 1 with clustered spacing, dtype=float32

    Examples
    --------
    >>> # Basic clustering with expansion ratio 1.2
    >>> x = cluster(10, 1.2, 0.5)
    >>> x[0], x[-1]  # Should be (0.0, 1.0)

    >>> # Uniform spacing when ER=1.0
    >>> x = cluster(5, 1.0, 1.0)
    >>> np.allclose(x, np.linspace(0, 1, 5))
    True
    """
    if ni < 2:
        raise ValueError("ni must be >= 2")
    if ER <= 0:
        raise ValueError("ER must be > 0")
    if dmax <= 0:
        raise ValueError("dmax must be > 0")

    # Handle uniform spacing case
    if ER == 1.0:
        return np.linspace(0, 1, ni, dtype=f32)

    # Create initial geometric spacing
    dx_geom = np.ones(ni - 1, dtype=f32)
    for i in range(1, ni - 1):
        dx_geom[i] = dx_geom[i - 1] * ER

    # Check if dmax is too restrictive
    min_uniform_spacing = 1.0 / (ni - 1)
    if dmax < min_uniform_spacing:
        # dmax is too restrictive, fall back to uniform spacing
        return np.linspace(0, 1, ni, dtype=f32)

    # Scale the geometric spacing to achieve unit length after capping
    max_iterations = 100
    tolerance = 1e-8
    scale = 1.0

    for _ in range(max_iterations):
        # Apply scaling and cap
        dx_scaled = dx_geom * scale
        dx_capped = np.minimum(dx_scaled, dmax)
        current_length = np.sum(dx_capped)

        if abs(current_length - 1.0) < tolerance:
            break

        # Check if we've hit the cap limit
        if np.allclose(dx_capped, dmax, rtol=1e-6) and current_length < 1.0:
            # All spacings are at dmax but total length < 1, impossible to satisfy
            # Fall back to uniform spacing
            return np.linspace(0, 1, ni, dtype=f32)

        # Adjust scaling to get closer to unit length
        scale *= 1.0 / current_length

    # Final spacing with scaling and capping
    dx = np.minimum(dx_geom * scale, dmax)

    # Rescale dx to ensure exact unit total length
    dx_sum = np.sum(dx)
    if dx_sum > 0:
        dx *= 1.0 / dx_sum

    # Construct coordinate vector by cumulative sum
    x = np.zeros(ni, dtype=f32)
    x[1:] = np.cumsum(dx)

    # Ensure exact endpoints (should already be correct now)
    x[0] = 0.0
    x[-1] = 1.0

    return x


def cluster_symmetric(n, ER, dmax=1.0):
    """Generate geometrically spaced points from 0 to 1, dense at both ends.

    Where :func:`cluster` expands away from a single end, this mirrors a
    half-width :func:`cluster` vector about the centreline, so the spacing
    grows at expansion ratio ``ER`` away from *both* endpoints and is coarsest
    in the middle. Unlike :func:`cosine_cluster`, which is also symmetric, the
    growth rate is controlled rather than fixed by the distribution.

    Parameters
    ----------
    n : int
        Number of points to generate. Must be odd and >= 3, so that the two
        mirrored halves share their midpoint.
    ER : float
        Expansion ratio for geometric spacing (must be > 0).
    dmax : float
        Maximum allowed spacing in the returned vector (must be > 0).

    Returns
    -------
    Array, shape (n,)
        Vector from 0 to 1 with spacing clustered at both ends, dtype=float32.

    Examples
    --------
    >>> z = cluster_symmetric(9, 1.2, 1.0)
    >>> z[0], z[-1]  # exact endpoints
    (0.0, 1.0)
    >>> np.allclose(z + z[::-1], 1.0)  # symmetric about 0.5
    True

    >>> # Uniform spacing when ER=1.0
    >>> np.allclose(cluster_symmetric(5, 1.0, 1.0), np.linspace(0, 1, 5))
    True
    """
    if n < 3 or n % 2 == 0:
        raise ValueError(f"n must be odd and >= 3 to mirror a half-width, got {n}")

    # The half-vector spans 0 to 1 and is then scaled onto 0 to 0.5, so a cap
    # of dmax on the result corresponds to 2*dmax on the half.
    half = cluster((n + 1) // 2, ER, 2.0 * dmax)
    x = np.concatenate([0.5 * half, 1.0 - 0.5 * half[-2::-1]]).astype(f32)

    # Guard the endpoints and midpoint against round-off in the mirror
    x[0] = 0.0
    x[n // 2] = 0.5
    x[-1] = 1.0

    return x
