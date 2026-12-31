"""The nearest neighbour search of pykdtree.

There is no pykdtree for Pyodide, which runs Python in a web browser, so ember's wheel for
that has the C of pykdtree 1.4.3, in ``_kdtree_c``, called here through ctypes.
"""

import sys

import numpy as np

if sys.platform == "emscripten":
    import ctypes
    import sysconfig
    from pathlib import Path

    _NAME = "_kdtree_kernels" + sysconfig.get_config_var("EXT_SUFFIX")
    _lib = ctypes.CDLL(str(Path(__file__).with_name(_NAME)))
    _LEAFSIZE = 16  # That of pykdtree

    # The kernels for each precision, by the name that pykdtree gives it. Those with 32-bit
    # indices, as many as a 32-bit address space has room for.
    _KERNELS = {}
    for _dtype, _name, _real in (
        (np.float32, "float", ctypes.c_float),
        (np.float64, "double", ctypes.c_double),
    ):
        _construct, _search, _delete = (
            getattr(_lib, f"{_verb}_tree_{_name}_int32_t")
            for _verb in ("construct", "search", "delete")
        )
        _ptr, _int = ctypes.c_void_p, ctypes.c_uint32
        _construct.restype = _ptr
        _construct.argtypes = [_ptr, ctypes.c_int8, _int, _int]
        _search.restype = None
        _search.argtypes = [_ptr] * 3 + [_int, _int, _real, _real] + [_ptr] * 3
        _delete.restype = None
        _delete.argtypes = [_ptr]
        _KERNELS[np.dtype(_dtype)] = _construct, _search, _delete

    class KDTree:
        """What ember uses of pykdtree's class, with the same results."""

        _tree = None

        def __init__(self, data_pts):
            dtype = np.float32 if data_pts.dtype == np.float32 else np.float64
            # The tree has only the order of the points, so keep them
            self._data = np.ascontiguousarray(data_pts, dtype)
            if self._data.ndim != 2 or not self._data.size:
                raise ValueError("data_pts must have two dimensions and not be empty.")
            if self._data.shape[1] > 127:
                raise ValueError("No more than 127 dimensions are allowed.")
            construct, self._search, self._delete = _KERNELS[self._data.dtype]
            n, ndim = self._data.shape
            self._tree = construct(self._data.ctypes.data, ndim, n, _LEAFSIZE)

        def __del__(self):
            if self._tree is not None:
                self._delete(self._tree)

        def query(self, query_pts, k=1, distance_upper_bound=None):
            """Distances to the `k` nearest points and their indices, nearest first.

            Where fewer are nearer than `distance_upper_bound`, the rest are infinity
            and the number of points.
            """
            dtype, (n, ndim) = self._data.dtype, self._data.shape
            if query_pts.ndim != 2 or query_pts.shape[1] != ndim:
                raise ValueError(f"query_pts must have a shape of (m, {ndim}).")
            if dtype == np.float32 and query_pts.dtype != np.float32:
                raise TypeError("query_pts must be single precision, as data_pts are.")
            if k < 1:
                raise ValueError("k must be at least 1.")
            query = np.ascontiguousarray(query_pts, dtype)
            shape = (len(query), k) if k > 1 else (len(query),)
            dist, idx = np.empty(shape, dtype), np.empty(shape, np.uint32)

            # Distances are squared until the end
            bound = np.finfo(dtype).max
            if distance_upper_bound is not None:
                bound = dtype.type(distance_upper_bound**2)
            address = (a.ctypes.data for a in (self._data, query))
            results = (a.ctypes.data for a in (idx, dist))
            self._search(
                self._tree, *address, len(query), k, bound, 0.0, None, *results
            )
            if distance_upper_bound is not None:
                out = dist >= bound
                dist[out], idx[out] = np.inf, n
            return np.sqrt(dist), idx

else:
    from pykdtree.kdtree import KDTree

__all__ = ["KDTree"]
