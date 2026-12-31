"""The nearest neighbour search, which is pykdtree or in Pyodide ember's build of its C.

Test cases, in single and double precision, against distances to every point:
- the nearest point and the nearest few, in order
- neighbours past a bound, or more than there are points in reach of it
- points that coincide, and fewer points than a leaf of the tree holds
- what comes back has the types that callers count on
"""

import numpy as np
import pytest

from ember._kdtree import KDTree

DTYPES = [np.float32, np.float64]


def _points(n, ndim, dtype, seed=0):
    return np.random.default_rng(seed).random((n, ndim)).astype(dtype)


def _all_distances(data, query):
    offset = query[:, None].astype(float) - data[None].astype(float)
    return np.sqrt((offset**2).sum(axis=2))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ndim", [2, 3, 5])
@pytest.mark.parametrize("n, k", [(3000, 1), (3000, 8), (5, 3)])
def test_the_nearest_points_are_found_in_order(dtype, ndim, n, k):
    data, query = _points(n, ndim, dtype), _points(400, ndim, dtype, seed=1)
    dist, idx = KDTree(data).query(query, k=k)
    assert dist.dtype == dtype and idx.dtype == np.uint32
    assert dist.shape == idx.shape == ((400, k) if k > 1 else (400,))

    every = _all_distances(data, query)
    tol = 10 * np.finfo(dtype).eps
    nearest = np.sort(every, axis=1)[:, :k]
    np.testing.assert_allclose(dist.reshape(400, k), nearest, rtol=0, atol=tol)
    of_index = np.take_along_axis(every, idx.reshape(400, k).astype(int), axis=1)
    np.testing.assert_allclose(of_index, nearest, rtol=0, atol=tol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_neighbours_past_a_bound_are_marked(dtype):
    data, query = _points(500, 3, dtype), _points(300, 3, dtype, seed=1)
    bound, k = 0.12, 6
    dist, idx = KDTree(data).query(query, k=k, distance_upper_bound=bound)
    near = np.sort(_all_distances(data, query), axis=1)[:, :k]
    inside = near < bound
    assert 0 < inside.sum() < inside.size
    np.testing.assert_array_equal(np.isfinite(dist), inside)
    np.testing.assert_allclose(dist[inside], near[inside], rtol=1e-5)
    assert (idx[~inside] == len(data)).all()
    assert (idx[inside] < len(data)).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_copy_of_a_point_is_found(dtype):
    data = np.repeat(_points(200, 3, dtype), 3, axis=0)
    dist, idx = KDTree(data).query(data, k=3, distance_upper_bound=1e-5)
    assert (dist == 0).all()
    copies = np.arange(len(data)).reshape(-1, 3).repeat(3, axis=0)
    np.testing.assert_array_equal(np.sort(idx, axis=1), copies)


def test_points_need_not_be_contiguous():
    data = _points(1000, 3, np.float32)
    query = _points(100, 3, np.float32, seed=1)
    expected = KDTree(data).query(query)
    strided = KDTree(np.asfortranarray(data)).query(np.repeat(query, 2, axis=0)[::2])
    np.testing.assert_array_equal(strided, expected)


def test_double_precision_queries_of_single_precision_points_are_refused():
    tree = KDTree(_points(10, 3, np.float32))
    with pytest.raises(TypeError):
        tree.query(_points(10, 3, np.float64))
