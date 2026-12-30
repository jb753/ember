"""The nearest neighbour search: pykdtree's, or scipy's where there is no pykdtree.

Pyodide, which runs Python in a web browser, has scipy but not pykdtree.
"""

import sys

import numpy as np

if sys.platform == "emscripten":
    from scipy.spatial import cKDTree

    class KDTree:
        """What ember uses of pykdtree's class, with the same types in the results."""

        def __init__(self, data_pts):
            self._dtype = np.asarray(data_pts).dtype
            self._tree = cKDTree(data_pts)

        def query(self, query_pts, k=1, distance_upper_bound=None):
            """Distances to the `k` nearest points and their indices, nearest first."""
            bound = np.inf if distance_upper_bound is None else distance_upper_bound
            dist, idx = self._tree.query(query_pts, k=k, distance_upper_bound=bound)
            return np.asarray(dist, self._dtype), np.asarray(idx, np.uint32)

else:
    from pykdtree.kdtree import KDTree

__all__ = ["KDTree"]
