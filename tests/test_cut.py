"""Tests for cutting and visualization functions (ember.cut).

Module tested: ember.cut

Test cases:
- test_vijk: _vijk function for vertex indexing
- test_eijk: _eijk function for edge indexing
- test_no_cut: Case where no cut occurs
- test_simple_cut: Simple cutting case
- test_multiple_variables: Marching cubes with multiple data variables
- test_simple_horizontal_cut: Unstructured cut with simple horizontal line
- test_vertical_cut: Unstructured cut with vertical line
- test_diagonal_cut: Unstructured cut with diagonal line
- test_no_intersection: Case where cut line doesn't intersect the grid
- test_multi_block_cut: Unstructured cut across multiple blocks
- test_edge_case_tangent_cut: Cut that just touches the edge of the domain
- test_cut_consistency: Similar cuts produce consistent results
- test_data_interpolation: Data is correctly interpolated at cut surface
- test_empty_grid_boolean_behavior: Empty Grid objects are bool falsey
- test_empty_grid: Unstructured with empty grid
- test_single_point_cut: Cut defined by single point
- test_invalid_cut_line: Invalid cut line format
- test_all_negative_distance: All distance values are negative
- test_all_positive_distance: All distance values are positive
- test_zero_distance_vertices: Some vertices have exactly zero distance
- test_minimum_size_data: Minimum possible data size
- test_interpolation_accuracy: Linear interpolation is accurate
- test_data_preservation: Data values are preserved through cutting
- test_triangle_validity: Generated triangles are valid
- test_block_inheritance: Result inherits properties from source block
- test_unstructured_sets_triangulated_flag: Verify unstructured() returns an UnstructuredBlock
- test_unstructured_multiblock_triangulated_flag: Same, for multi-block
- test_large_grid_handling: Unstructured function with larger grid
- test_unstructured_no_intersection_definitive: Unstructured with cuts that definitely don't intersect
- test_edge_tangent_cases: Cuts that just touch the boundary
- test_unstructured_cut_ending_on_sloped_wall: A cut ending on a sloped endwall keeps its wall vertices on the line
- test_triangulate_simple_2d_block: Triangulation of simple 2D block
- test_triangulate_data_preservation: Triangulation preserves original data values
- test_triangulate_vertex_connectivity: Triangles share vertices correctly
- test_triangulate_larger_grid: Triangulation on larger 2D grid
- test_triangulate_invalid_input: Triangulate with invalid inputs
- test_triangulate_minimal_grid: Triangulation on minimal 2x2 grid
- test_triangulate_sets_triangulated_property: Verify the result is an UnstructuredBlock
- test_triangulate_shape_calculation: Verify n_face follows the (ni-1)*(nj-1)*2 formula
- TestCutField: the narrow-band field the cutting kernels take a polyline from
"""

import numpy as np
import pytest
import ember.average
import ember.grid
import ember.block
import ember.fluid
from ember import util
from ember.unstructured import UnstructuredBlock
from ember.cut import (
    _marching_cubes,
    _TRITABLE,
    unstructured,
    triangulate_to_unstructured,
    _vijk,
    _eijk,
    _cut_reaches_block,
    _line_distance,
    _line_normal,
    _cut_field,
)


@pytest.fixture
def simple_block():
    """Create a simple 3x3x3 block for testing."""
    shape = (3, 3, 3)
    block = ember.block.Block(shape=shape)

    # Set up simple coordinates
    xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 0.2], shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])

    # Set up fluid
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)

    # Set simple conserved variables
    conserved = np.ones((*shape, 5))
    conserved[..., 0] = 1.0  # rho
    conserved[..., 1] = 100.0  # rhoVx
    conserved[..., 2] = 50.0  # rhoVr
    conserved[..., 3] = 25.0  # rhorVt
    conserved[..., 4] = 250000.0  # rhoe
    block.set_conserved(conserved)

    return block


@pytest.fixture
def multi_block_grid():
    """Create a two-block grid for testing."""
    shape = (3, 3, 3)

    # Block 1
    block1 = ember.block.Block(shape=shape)
    xrt1 = util.linmesh3([0.0, 0.5], [0.5, 1.0], [0.0, 0.1], shape)
    block1.set_x(xrt1[..., 0])
    block1.set_r(xrt1[..., 1])
    block1.set_t(xrt1[..., 2])

    # Block 2
    block2 = ember.block.Block(shape=shape)
    xrt2 = util.linmesh3([0.5, 1.0], [0.5, 1.0], [0.0, 0.1], shape)
    block2.set_x(xrt2[..., 0])
    block2.set_r(xrt2[..., 1])
    block2.set_t(xrt2[..., 2])

    # Set up fluid for both blocks
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    for block in [block1, block2]:
        block.set_fluid(fluid)
        conserved = np.ones((*shape, 5))
        conserved[..., 0] = 1.2
        conserved[..., 1] = 120.0
        conserved[..., 2] = 60.0
        conserved[..., 3] = 30.0
        conserved[..., 4] = 300000.0
        block.set_conserved(conserved)

    return ember.grid.Grid([block1, block2])


class TestMarchingCubesHelper:
    """Test helper functions for marching cubes."""

    def test_vijk(self):
        """Test _vijk function for vertex indexing."""
        shape = (3, 4, 5)

        # Test each vertex
        v0 = _vijk(shape, 0)
        assert v0 == (slice(0, 2), slice(0, 3), slice(0, 4))

        v1 = _vijk(shape, 1)
        assert v1 == (slice(1, 3), slice(0, 3), slice(0, 4))

        v7 = _vijk(shape, 7)
        assert v7 == (slice(0, 2), slice(1, 4), slice(1, 5))

    def test_eijk(self):
        """Test _eijk function for edge indexing."""
        i, j, k = 1, 2, 3

        # Test edge 0 (horizontal bottom front)
        start, end = _eijk(i, j, k, 0)
        assert start == (1, 2, 3)
        assert end == (2, 2, 3)

        # Test edge 8 (vertical front left)
        start, end = _eijk(i, j, k, 8)
        assert start == (1, 2, 3)
        assert end == (1, 2, 4)


class TestMarchingCubes:
    """Test marching_cubes function."""

    def test_no_cut(self):
        """Test case where no cut occurs."""
        # All positive distance - no cut
        data = np.ones((3, 3, 3, 2))
        dist = np.ones((3, 3, 3))

        result = _marching_cubes(data, dist)
        assert result is None

    def test_simple_cut(self):
        """Test simple cutting case."""
        # Create a 2x2x2 data array
        data = np.ones((2, 2, 2, 1))

        # Create distance field that cuts through the middle
        dist = np.array([[[-1.0, -1.0], [-1.0, -1.0]], [[1.0, 1.0], [1.0, 1.0]]])

        result = _marching_cubes(data, dist)
        assert result is not None
        verts, faces = result
        assert faces.shape[1] == 3  # triangles with 3 vertices
        assert verts.shape[1] == 1  # 1 variable

    def test_multiple_variables(self):
        """Test marching cubes with multiple data variables."""
        # 2x2x2 with 3 variables
        data = np.ones((2, 2, 2, 3))
        data[..., 0] = 1.0  # First variable
        data[..., 1] = 2.0  # Second variable
        data[..., 2] = 3.0  # Third variable

        # Simple cut
        dist = np.array([[[-1.0, -1.0], [-1.0, -1.0]], [[1.0, 1.0], [1.0, 1.0]]])

        result = _marching_cubes(data, dist)
        assert result is not None
        assert result[0].shape[1] == 3  # Should preserve all 3 variables


class TestUnstructured:
    """Test unstructured function."""

    def test_simple_horizontal_cut(self, simple_block):
        """Test unstructured cut with simple horizontal line."""
        grid = ember.grid.Grid([simple_block])

        # Create horizontal cut line at x=0.5
        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            # Check result shape
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3  # 3 vertices per triangle
            # Check that we have valid data (ignoring possible NaN in unused components)
            valid_data = result.nodes._data[
                ..., :8
            ]  # First 8 components should be valid
            assert not np.any(np.isnan(valid_data))

    def test_vertical_cut(self, simple_block):
        """Test unstructured cut with vertical line."""
        grid = ember.grid.Grid([simple_block])

        # Create vertical cut line at r=1.0
        xr_cut = np.array([[0.0, 1.0], [1.0, 1.0]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3
            valid_data = result.nodes._data[..., :8]
            assert not np.any(np.isnan(valid_data))

    def test_diagonal_cut(self, simple_block):
        """Test unstructured cut with diagonal line."""
        grid = ember.grid.Grid([simple_block])

        # Create diagonal cut line
        xr_cut = np.array([[0.0, 0.5], [1.0, 1.5]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3

    def test_no_intersection(self, simple_block):
        """Test case where cut line doesn't intersect the grid."""
        grid = ember.grid.Grid([simple_block])

        # Cut line completely outside the grid
        xr_cut = np.array([[2.0, 2.0], [3.0, 3.0]])

        result = unstructured(grid, xr_cut)
        # May return None or empty result when no intersection
        if result is not None:
            # If not None, should be empty or very small
            assert result.n_face < 5

    def test_multi_block_cut(self, multi_block_grid):
        """Test unstructured cut across multiple blocks."""
        # Cut that intersects both blocks
        xr_cut = np.array([[0.25, 0.6], [0.75, 0.9]])

        result = unstructured(multi_block_grid, xr_cut)

        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3
            # Should have triangles from potentially both blocks
            valid_data = result.nodes._data[..., :8]
            assert not np.any(np.isnan(valid_data))

    def test_edge_case_tangent_cut(self, simple_block):
        """Test cut that just touches the edge of the domain."""
        grid = ember.grid.Grid([simple_block])

        # Cut line at the boundary
        xr_cut = np.array([[0.0, 0.5], [0.0, 1.5]])

        result = unstructured(grid, xr_cut)
        # May or may not return triangles depending on numerical precision
        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3
            valid_data = result.nodes._data[..., :8]
            assert not np.any(np.isnan(valid_data))

    def test_cut_consistency(self, simple_block):
        """Test that similar cuts produce consistent results."""
        grid = ember.grid.Grid([simple_block])

        # Two very similar horizontal cuts
        xr_cut1 = np.array([[0.5, 0.5], [0.5, 1.5]])
        xr_cut2 = np.array([[0.500001, 0.5], [0.500001, 1.5]])

        result1 = unstructured(grid, xr_cut1)
        result2 = unstructured(grid, xr_cut2)

        # Both should either be None or have similar structure
        if result1 is None:
            assert result2 is None or result2.n_face == 0
        elif result2 is None:
            assert result1.n_face == 0
        else:
            # If both have results, they should have similar number of triangles
            assert abs(result1.n_face - result2.n_face) <= 2

    def test_data_interpolation(self, simple_block):
        """Test that data is correctly interpolated at cut surface."""
        grid = ember.grid.Grid([simple_block])

        # Set up a gradient in the data
        for i in range(simple_block.shape[0]):
            for j in range(simple_block.shape[1]):
                for k in range(simple_block.shape[2]):
                    # Create gradient in x-direction for first variable
                    simple_block._data[i, j, k, 0] = i * 0.5 + 1.0

        # Cut at x=0.5 (middle)
        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            # Check that interpolated values are reasonable
            # At x=0.5, the first variable should be around 1.25
            first_var_values = result.nodes._data[..., 0]
            assert np.all(first_var_values >= 1.0)
            assert np.all(first_var_values <= 1.5)


class TestUnstructuredEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_grid_boolean_behavior(self):
        """Test that empty Grid objects are bool falsey."""
        empty_grid = ember.grid.Grid([])

        # Empty grid should be falsey
        assert not empty_grid
        assert bool(empty_grid) is False

        # Non-empty grid should be truthy
        shape = (3, 3, 3)
        block = ember.block.Block(shape=shape)
        non_empty_grid = ember.grid.Grid([block])
        assert bool(non_empty_grid) is True

    def test_empty_grid(self):
        """Test unstructured with empty grid."""
        grid = ember.grid.Grid([])
        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        result = unstructured(grid, xr_cut)
        assert result is None

    def test_single_point_cut(self, simple_block):
        """Test cut defined by single point (degenerate case)."""
        grid = ember.grid.Grid([simple_block])

        # Single point - should handle gracefully
        xr_cut = np.array([[0.5, 1.0]])

        # This may raise an error or return None, both are acceptable
        try:
            result = unstructured(grid, xr_cut)
            if result is not None:
                assert isinstance(result, UnstructuredBlock)
        except (ValueError, IndexError, AssertionError):
            # Acceptable for degenerate input
            pass

    def test_invalid_cut_line(self, simple_block):
        """Test with invalid cut line format."""
        grid = ember.grid.Grid([simple_block])

        # Wrong shape for cut line
        xr_cut = np.array([0.5, 1.0])  # Should be 2D

        # Function should handle gracefully and return None
        with pytest.raises(AssertionError):
            unstructured(grid, xr_cut)


class TestMarchingCubesEdgeCases:
    """Test edge cases for marching_cubes function."""

    def test_all_negative_distance(self):
        """Test when all distance values are negative."""
        data = np.ones((2, 2, 2, 1))
        dist = -np.ones((2, 2, 2))

        result = _marching_cubes(data, dist)
        assert result is None

    def test_all_positive_distance(self):
        """Test when all distance values are positive."""
        data = np.ones((2, 2, 2, 1))
        dist = np.ones((2, 2, 2))

        result = _marching_cubes(data, dist)
        assert result is None

    def test_zero_distance_vertices(self):
        """Test case where some vertices have exactly zero distance."""
        data = np.ones((2, 2, 2, 1))
        dist = np.array([[[0.0, -1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]])

        # Should handle zero distance gracefully
        result = _marching_cubes(data, dist)
        if result is not None:
            verts, faces = result
            assert faces.shape[1] == 3
            assert verts.shape[1] == 1

    def test_minimum_size_data(self):
        """Test with minimum possible data size."""
        # Smallest possible grid that can generate triangles
        data = np.ones((2, 2, 2, 1))
        dist = np.array([[[-1.0, -1.0], [-1.0, -1.0]], [[1.0, 1.0], [1.0, 1.0]]])

        result = _marching_cubes(data, dist)
        if result is not None:
            verts, faces = result
            assert faces.shape[1] == 3
            assert verts.shape[1] == 1

    def test_interpolation_accuracy(self):
        """Test that linear interpolation is accurate."""
        # Create data with known linear variation
        data = np.zeros((2, 2, 2, 1))
        data[0, :, :, 0] = 0.0  # x=0 plane
        data[1, :, :, 0] = 1.0  # x=1 plane

        # Distance field that cuts at x=0.3
        dist = np.zeros((2, 2, 2))
        dist[0, :, :] = -0.3  # x=0, dist = -0.3
        dist[1, :, :] = 0.7  # x=1, dist = 0.7

        result = _marching_cubes(data, dist)

        if result is not None:
            # All interpolated values should be 0.3 (linear interpolation)
            expected_value = 0.3
            np.testing.assert_allclose(result[0][..., 0], expected_value, atol=1e-10)


class TestUnstructuredIntegration:
    """Integration tests for unstructured function."""

    def test_data_preservation(self, simple_block):
        """Test that data values are preserved through cutting."""
        grid = ember.grid.Grid([simple_block])

        # Get original data values (only need valid ones for comparison)

        # Simple horizontal cut
        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            # Cut values should be within range of original data (ignoring NaN)
            valid_data = result.nodes._data[..., :8]
            cut_min = np.min(valid_data)
            cut_max = np.max(valid_data)

            # Note: original_min/max include NaN, so use nanmin/nanmax
            original_min_valid = np.nanmin(simple_block._data)
            original_max_valid = np.nanmax(simple_block._data)

            assert cut_min >= original_min_valid
            assert cut_max <= original_max_valid

    def test_triangle_validity(self, multi_block_grid):
        """Test that generated triangles are valid."""
        # Cut that should intersect the grid
        xr_cut = np.array([[0.25, 0.7], [0.75, 0.8]])

        result = unstructured(multi_block_grid, xr_cut)

        if result is not None:
            # Each triangle should have 3 vertices
            assert result.i_face.shape[1] == 3

            # All valid data should be finite
            valid_data = result.nodes._data[..., :8]
            assert np.all(np.isfinite(valid_data))

            # Should have positive number of triangles
            assert result.nodes.shape[0] > 0

    def test_block_inheritance(self, simple_block):
        """Test that result inherits properties from source block."""
        grid = ember.grid.Grid([simple_block])

        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            # Result should be a StructuredData-like object
            assert hasattr(result.nodes, "_data")
            assert hasattr(result.nodes, "shape")
            # Check that it has the expected number of variables (9 total, 8 valid)
            assert result.nodes._data.shape[1] == simple_block.nvar


class TestUnstructuredTriangulatedProperty:
    """Test that unstructured cuts return an UnstructuredBlock."""

    def test_unstructured_sets_triangulated_flag(self):
        """Test that unstructured() returns an UnstructuredBlock from a 3D block."""
        # Create 3D block
        shape = (4, 5, 6)
        block = ember.block.Block(shape=shape)

        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 0.2], shape)
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)

        conserved = np.ones((*shape, 5))
        conserved[..., 0] = 1.2  # rho
        conserved[..., 1] = 120.0  # rhoVx
        conserved[..., 2] = 60.0  # rhoVr
        conserved[..., 3] = 30.0  # rhorVt
        conserved[..., 4] = 300000.0  # rhoe
        block.set_conserved(conserved)

        grid = ember.grid.Grid([block])

        # Create cut line that should intersect the grid
        xr_cut = np.array([[0.3, 0.8], [0.7, 1.2]])

        # Perform unstructured cut
        result = unstructured(grid, xr_cut)

        # Verify result is not None
        assert result is not None, "Unstructured cut should produce a result"

        # Verify the result is an unstructured block of triangles
        assert isinstance(result, UnstructuredBlock)
        assert result.i_face.shape[1] == 3

        # Verify data has finite values
        valid_data = result.nodes._data[..., :8]
        assert np.all(np.isfinite(valid_data)), "Triangulated data should be finite"

    def test_unstructured_multiblock_triangulated_flag(self):
        """Test that unstructured() returns an UnstructuredBlock for multi-block grids."""
        # Create two 3D blocks
        shape = (3, 4, 5)

        block1 = ember.block.Block(shape=shape)
        xrt1 = util.linmesh3([0.0, 0.5], [0.5, 1.0], [0.0, 0.1], shape)
        block1.set_x(xrt1[..., 0])
        block1.set_r(xrt1[..., 1])
        block1.set_t(xrt1[..., 2])

        block2 = ember.block.Block(shape=shape)
        xrt2 = util.linmesh3([0.5, 1.0], [0.5, 1.0], [0.0, 0.1], shape)
        block2.set_x(xrt2[..., 0])
        block2.set_r(xrt2[..., 1])
        block2.set_t(xrt2[..., 2])

        # Set up fluid for both blocks
        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        for block in [block1, block2]:
            block.set_fluid(fluid)
            conserved = np.ones((*shape, 5))
            conserved[..., 0] = 1.2
            conserved[..., 1] = 120.0
            conserved[..., 2] = 60.0
            conserved[..., 3] = 30.0
            conserved[..., 4] = 300000.0
            block.set_conserved(conserved)

        grid = ember.grid.Grid([block1, block2])

        # Cut that intersects both blocks
        xr_cut = np.array([[0.25, 0.6], [0.75, 0.9]])

        result = unstructured(grid, xr_cut)

        # Verify the result is an unstructured block of triangles
        assert isinstance(result, UnstructuredBlock)
        assert result.i_face.shape[1] == 3

        # Verify data is finite
        valid_data = result.nodes._data[..., :8]
        assert np.all(np.isfinite(valid_data))


class TestUnstructuredPerformance:
    """Test performance-related aspects."""

    def test_large_grid_handling(self):
        """Test unstructured function with larger grid."""
        # Create larger block
        shape = (10, 10, 10)
        block = ember.block.Block(shape=shape)

        xrt = util.linmesh3([0.0, 2.0], [0.5, 2.5], [0.0, 0.4], shape)
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)

        conserved = np.random.rand(*shape, 5)
        conserved[..., 0] = np.abs(conserved[..., 0]) + 0.1  # Ensure positive density
        block.set_conserved(conserved)

        grid = ember.grid.Grid([block])

        # Cut that intersects the grid
        xr_cut = np.array([[1.0, 1.0], [1.0, 2.0]])

        result = unstructured(grid, xr_cut)

        if result is not None:
            assert result.i_face.shape[1] == 3
            assert result.nodes._data.shape[1] == block.nvar
            valid_data = result.nodes._data[..., :8]
            assert np.all(np.isfinite(valid_data))


class TestNonIntersectionBehavior:
    """Specific tests to verify None return for non-intersecting cuts."""

    def test_unstructured_no_intersection_definitive(self, simple_block):
        """Test unstructured with cuts that definitely don't intersect."""
        grid = ember.grid.Grid([simple_block])

        # Get grid bounds
        x_min, x_max = (
            np.min(simple_block.xrt[..., 0]),
            np.max(simple_block.xrt[..., 0]),
        )
        r_min, r_max = (
            np.min(simple_block.xrt[..., 1]),
            np.max(simple_block.xrt[..., 1]),
        )

        # Test cuts that are clearly outside and should return None
        non_intersecting_cuts = [
            # Completely to the left
            np.array([[x_min - 2.0, r_min], [x_min - 2.0, r_max]]),
            # Completely to the right
            np.array([[x_max + 2.0, r_min], [x_max + 2.0, r_max]]),
            # Completely below
            np.array([[x_min, r_min - 2.0], [x_max, r_min - 2.0]]),
            # Completely above
            np.array([[x_min, r_max + 2.0], [x_max, r_max + 2.0]]),
        ]

        for i, xr_cut in enumerate(non_intersecting_cuts):
            result = unstructured(grid, xr_cut)
            # Check if result is None or effectively empty
            if result is not None:
                # If not None, should have no triangles or all NaN data
                if result.n_face > 0:
                    # Check if all interpolated coordinates are outside the domain
                    coords = result.nodes._data[..., :3]  # x, r, t coordinates
                    x_coords, r_coords = coords[..., 0], coords[..., 1]

                    # Allow some tolerance for interpolation
                    x_in_bounds = np.logical_and(
                        x_coords >= x_min - 0.1, x_coords <= x_max + 0.1
                    )
                    r_in_bounds = np.logical_and(
                        r_coords >= r_min - 0.1, r_coords <= r_max + 0.1
                    )
                    coords_in_domain = np.logical_and(x_in_bounds, r_in_bounds)

                    # Most coordinates should be outside domain for non-intersecting cut
                    assert np.sum(coords_in_domain) <= result.n_node * 0.1

    def test_edge_tangent_cases(self, simple_block):
        """Test cuts that just touch the boundary."""
        grid = ember.grid.Grid([simple_block])

        # Get exact grid bounds
        x_min, x_max = (
            np.min(simple_block.xrt[..., 0]),
            np.max(simple_block.xrt[..., 0]),
        )
        r_min, r_max = (
            np.min(simple_block.xrt[..., 1]),
            np.max(simple_block.xrt[..., 1]),
        )

        # Cuts exactly at boundaries
        boundary_cuts = [
            # At left edge
            np.array([[x_min, r_min], [x_min, r_max]]),
            # At right edge
            np.array([[x_max, r_min], [x_max, r_max]]),
            # At bottom edge
            np.array([[x_min, r_min], [x_max, r_min]]),
            # At top edge
            np.array([[x_min, r_max], [x_max, r_max]]),
        ]

        for i, xr_cut in enumerate(boundary_cuts):
            result_unstr = unstructured(grid, xr_cut)

            # Boundary cuts may or may not return results depending on numerics
            # Both functions should handle these gracefully
            if result_unstr is not None:
                assert result_unstr.i_face.shape[1] == 3


def _part_pitch_block(t_lo, t_hi):
    """Return a block of axial flow covering theta from `t_lo` to `t_hi(r)`.

    Eight blades, so a pitch of pi/4, of which the block covers only part: the
    rest is solid, as a blade or a trailing edge cusp is.
    """
    shape = (5, 9, 17)
    xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 1.0], shape)
    r = xrt[..., 1]
    block = ember.block.Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(r)
    block.set_t(t_lo + xrt[..., 2] * (t_hi(r) - t_lo))
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    block.set_P_T(1e5, 300.0)
    block.set_Vxrt(np.stack([50.0 + 20.0 * r, 0.0 * r, 10.0 * r], axis=-1))
    block.set_Nb(8)
    return block


def test_unstructured_cut_ending_on_sloped_wall():
    """A cut ending on a sloped endwall keeps its wall vertices on the line.

    The wall cells straddling the line have nodes past the end of the
    curve, as at a fan inlet cut on a spinner. Measured to the end point
    rather than across the line, their distances would put the cut's wall
    vertices off the line, by an amount varying with theta.
    """
    block = _part_pitch_block(0.0, lambda r: np.pi / 4)
    xrt = util.linmesh3([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], block.shape)
    hub = 0.5 + 0.4 * xrt[..., 0] + 0.05 * xrt[..., 2]
    block.set_r(hub + xrt[..., 1] * (1.5 - hub))

    x_cut = 0.55
    raw = unstructured(block, np.array([[x_cut, 0.72], [x_cut, 1.5]]))

    np.testing.assert_allclose(raw.nodes.x, x_cut, atol=1e-6)


class TestTriangulate:
    """Test triangulate function."""

    def test_triangulate_simple_2d_block(self):
        """Test triangulation of simple 2D block."""
        # Create simple 2D block
        shape = (3, 3)
        block = ember.block.Block(shape=shape)

        # Set up coordinates
        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 0.0], (*shape, 1))[..., 0, :]
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        # Set up fluid and conserved variables
        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)
        conserved = np.ones((*shape, 5))
        conserved[..., 0] = 1.0  # rho
        conserved[..., 1] = 100.0  # rhoVx
        conserved[..., 2] = 50.0  # rhoVr
        conserved[..., 3] = 25.0  # rhorVt
        conserved[..., 4] = 250000.0  # rhoe
        block.set_conserved(conserved)

        # Triangulate
        result = triangulate_to_unstructured(block)

        # Check output shape - (ni-1)*(nj-1)*2 triangles, 3 vertices each
        expected_ntri = (shape[0] - 1) * (shape[1] - 1) * 2
        assert result.n_face == expected_ntri
        assert result.nodes._data.shape == (shape[0] * shape[1], block.nvar)

        # Check that all data is finite (no NaN in coordinates/variables)
        valid_data = result.nodes._data[..., :8]  # Exclude potential NaN component
        assert np.all(np.isfinite(valid_data))

    def test_triangulate_data_preservation(self):
        """Test that triangulation preserves original data values."""
        # Create 2D block with gradient
        shape = (4, 3)
        block = ember.block.Block(shape=shape)

        # Set coordinates
        xrt = util.linmesh3([0.0, 2.0], [1.0, 2.0], [0.0, 0.0], (*shape, 1))[..., 0, :]
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        # Set fluid
        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)

        # Create conserved data with spatial variation
        conserved = np.ones((*shape, 5))
        for i in range(shape[0]):
            for j in range(shape[1]):
                conserved[i, j, 0] = 1.0 + 0.1 * i  # rho varies with i
                conserved[i, j, 1] = 100.0 + 10.0 * j  # rhoVx varies with j
        conserved[..., 2] = 50.0  # rhoVr constant
        conserved[..., 3] = 25.0  # rhorVt constant
        conserved[..., 4] = 250000.0  # rhoe constant
        block.set_conserved(conserved)

        # Get original conserved variable range
        orig_min = np.min(block.conserved)
        orig_max = np.max(block.conserved)

        # Triangulate
        result = triangulate_to_unstructured(block)

        # Check that triangulated data is within original range
        tri_data = result.nodes._data[..., 3:8]  # Only conserved variables
        tri_min = np.min(tri_data)
        tri_max = np.max(tri_data)

        assert tri_min >= orig_min
        assert tri_max <= orig_max

    def test_triangulate_vertex_connectivity(self):
        """Test that triangles share vertices correctly."""
        # Simple 2x2 block
        shape = (2, 2)
        block = ember.block.Block(shape=shape)

        xrt = util.linmesh3([0.0, 1.0], [0.1, 1.0], [0.0, 0.0], (*shape, 1))[..., 0, :]
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)
        conserved = np.ones((*shape, 5))
        block.set_conserved(conserved)

        result = triangulate_to_unstructured(block)

        # Should have (2-1)*(2-1)*2 = 2 triangles on the 4 nodes
        assert result.n_face == 2
        assert result.n_node == 4

        # The two triangles share the diagonal (i,j)-(i+1,j+1)
        shared = set(result.i_face[0]) & set(result.i_face[1])
        assert len(shared) == 2

        # Check that vertices have correct coordinates
        coords = result.nodes._data[..., :2]  # x, r coordinates

        # All x coordinates should be 0 or 1
        x_coords = coords[..., 0]
        assert np.all(
            np.logical_or(np.isclose(x_coords, 0.0), np.isclose(x_coords, 1.0))
        )

        # All r coordinates should be 0.1 or 1.0
        r_coords = coords[..., 1]
        assert np.all(
            np.logical_or(np.isclose(r_coords, 0.1), np.isclose(r_coords, 1.0))
        )

    def test_triangulate_larger_grid(self):
        """Test triangulation on larger 2D grid."""
        shape = (5, 4)
        block = ember.block.Block(shape=shape)

        xrt = util.linmesh3([0.0, 4.0], [1.0, 3.0], [0.1, 0.1], (*shape, 1))[..., 0, :]
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)
        conserved = np.random.rand(*shape, 5)
        conserved[..., 0] = np.abs(conserved[..., 0]) + 0.1  # Ensure positive density
        block.set_conserved(conserved)

        result = triangulate_to_unstructured(block)

        # Check triangle count: (5-1)*(4-1)*2 = 24 triangles
        expected_ntri = (shape[0] - 1) * (shape[1] - 1) * 2
        assert result.n_face == expected_ntri
        assert result.nodes._data.shape == (shape[0] * shape[1], block.nvar)

        # All data should be finite
        valid_data = result.nodes._data[..., :8]
        assert np.all(np.isfinite(valid_data))

    def test_triangulate_invalid_input(self):
        """Test triangulate with invalid inputs."""
        # Test with 3D block (should fail)
        shape_3d = (3, 3, 3)
        block_3d = ember.block.Block(shape=shape_3d)

        with pytest.raises(AssertionError):
            triangulate_to_unstructured(block_3d)

    def test_triangulate_minimal_grid(self):
        """Test triangulation on minimal 2x2 grid."""
        shape = (2, 2)
        block = ember.block.Block(shape=shape)

        xrt = util.linmesh3([0.0, 1.0], [0.1, 1.0], [0.0, 0.0], (*shape, 1))[..., 0, :]
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)
        conserved = np.ones((*shape, 5))
        block.set_conserved(conserved)

        result = triangulate_to_unstructured(block)

        # Should have exactly 2 triangles for 2x2 grid
        assert result.n_face == 2
        assert result.nodes._data.shape == (4, block.nvar)

    def test_triangulate_sets_triangulated_property(self):
        """Test that triangulate_to_unstructured sets the triangulated property correctly."""
        # Create 2D block
        shape = (3, 4)
        block = ember.block.Block(shape=shape)

        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 0.0], (*shape, 1))[..., 0, :]
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block.set_fluid(fluid)
        conserved = np.ones((*shape, 5))
        conserved[..., 0] = 1.2  # rho
        conserved[..., 1] = 120.0  # rhoVx
        conserved[..., 2] = 60.0  # rhoVr
        conserved[..., 3] = 30.0  # rhorVt
        conserved[..., 4] = 300000.0  # rhoe
        block.set_conserved(conserved)

        # Triangulate the block
        result = triangulate_to_unstructured(block)
        assert isinstance(result, UnstructuredBlock)

        # n_face = (ni-1)*(nj-1)*2 on the ni*nj nodes
        expected_ntri = (shape[0] - 1) * (shape[1] - 1) * 2
        assert result.n_face == expected_ntri
        assert result.i_face.shape == (expected_ntri, 3)
        assert result.nodes.shape == (shape[0] * shape[1],)
        assert result.nodes._data.shape == (shape[0] * shape[1], block.nvar)

        # Verify all data is finite
        valid_data = result.nodes._data[..., :8]
        assert np.all(np.isfinite(valid_data)), "All triangulated data should be finite"

    def test_triangulate_shape_calculation(self):
        """Test that triangulated shape follows the formula (ni-1)*(nj-1)*2."""
        # Test various input shapes
        test_shapes = [(2, 2), (3, 3), (4, 5), (6, 3), (10, 8)]

        for input_shape in test_shapes:
            block = ember.block.Block(shape=input_shape)

            xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 0.0], (*input_shape, 1))[
                ..., 0, :
            ]
            block.set_x(xrt[..., 0])
            block.set_r(xrt[..., 1])
            block.set_t(xrt[..., 2])

            fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
            block.set_fluid(fluid)
            conserved = np.ones((*input_shape, 5))
            block.set_conserved(conserved)

            # Triangulate
            result = triangulate_to_unstructured(block)

            # Expected number of triangles
            expected_ntri = (input_shape[0] - 1) * (input_shape[1] - 1) * 2

            # Verify face count
            assert result.n_face == expected_ntri, (
                f"For input shape {input_shape}, expected {expected_ntri} faces, "
                f"got {result.n_face}"
            )


class TestSingleBlockAcceptance:
    """Test that unstructured accepts a single Block."""

    def test_unstructured_single_block(self, simple_block):
        """Test that unstructured() accepts a single Block."""
        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        # Call with single Block instead of Grid
        result = unstructured(simple_block, xr_cut)

        # Should work and return valid result or None
        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3

    def test_unstructured_single_block_equivalence(self, simple_block):
        """Test that single Block gives same result as Grid with one Block."""
        xr_cut = np.array([[0.5, 0.5], [0.5, 1.5]])

        # Result with Grid
        grid = ember.grid.Grid([simple_block])
        result_grid = unstructured(grid, xr_cut)

        # Result with single Block
        result_block = unstructured(simple_block, xr_cut)

        # Both should be None or both should produce results
        if result_grid is None:
            assert result_block is None
        else:
            assert result_block is not None
            # Should have same shape
            assert result_block.nodes.shape == result_grid.nodes.shape
            # Should have same data (approximately, allowing for small numerical differences)
            np.testing.assert_allclose(
                result_block.nodes._data, result_grid.nodes._data, rtol=1e-5
            )

    def test_unstructured_vertical_cut_single_block(self, simple_block):
        """Test unstructured with vertical cut on single Block."""
        xr_cut = np.array([[0.0, 1.0], [1.0, 1.0]])

        result = unstructured(simple_block, xr_cut)

        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3

    def test_unstructured_diagonal_cut_single_block(self, simple_block):
        """Test unstructured with diagonal cut on single Block."""
        xr_cut = np.array([[0.0, 0.5], [1.0, 1.5]])

        result = unstructured(simple_block, xr_cut)

        if result is not None:
            assert isinstance(result, UnstructuredBlock)
            assert result.i_face.shape[1] == 3

    def test_unstructured_no_intersection_single_block(self, simple_block):
        """Test unstructured with non-intersecting cut on single Block."""
        # Cut completely outside the grid
        xr_cut = np.array([[2.0, 2.0], [3.0, 3.0]])

        result = unstructured(simple_block, xr_cut)

        # Should return None or empty result
        if result is not None:
            # If not None, should be empty or have very few triangles
            assert result.n_face < 5

    def test_unstructured_single_block_preserves_data(self, simple_block):
        """Test that single Block approach preserves data correctly."""
        xr_cut = np.array([[0.3, 0.8], [0.7, 1.2]])

        result = unstructured(simple_block, xr_cut)

        if result is not None:
            # Data should be within range of original block
            valid_data = result.nodes._data[..., :8]
            orig_min = np.nanmin(simple_block._data)
            orig_max = np.nanmax(simple_block._data)

            cut_min = np.nanmin(valid_data)
            cut_max = np.nanmax(valid_data)

            assert cut_min >= orig_min
            assert cut_max <= orig_max


class TestCutScreen:
    """The bounding-box screen that keeps whole blocks out of the cut."""

    @staticmethod
    def _block_spanning(x_lim, r_lim, shape=(5, 5, 5)):
        """A block filling the given meridional box."""
        block = ember.block.Block(shape=shape)
        xrt = util.linmesh3(x_lim, r_lim, [0.0, 0.1], shape)
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])
        block.set_fluid(
            ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        )
        conserved = np.ones((*shape, 5))
        conserved[..., 1] = 100.0
        conserved[..., 2] = 50.0
        conserved[..., 3] = 25.0
        conserved[..., 4] = 250000.0
        block.set_conserved(conserved)
        return block

    # A zigzag has sharp reflex corners, so the medial axis between adjacent
    # segments -- where the nearest segment switches and the distance changes
    # sign without passing through zero -- runs a long way from the curve.
    ZIGZAG = np.stack([np.arange(12) * 0.1, np.where(np.arange(12) % 2, 0.9, 1.1)], -1)

    def test_screen_accepts_a_block_the_curve_crosses(self):
        """A curve through the middle of a block is not screened out."""
        block = self._block_spanning([0.0, 1.0], [0.5, 1.5])
        xr_cut = np.array([[0.2, 0.6], [0.8, 1.4]])

        assert _cut_reaches_block(xr_cut, block)

    def test_screen_rejects_a_distant_curve(self):
        """A curve nowhere near a block is screened out."""
        block = self._block_spanning([0.0, 1.0], [0.5, 1.5])
        xr_cut = np.array([[5.0, 5.0], [6.0, 5.2]])

        assert not _cut_reaches_block(xr_cut, block)

    def test_screen_is_tighter_than_a_bounding_box(self):
        """A diagonal segment that only its bounding box overlaps is rejected.

        The segment runs corner to corner past the block, so the two boxes
        overlap even though the segment itself stays clear.
        """
        block = self._block_spanning([0.0, 0.2], [1.0, 1.2])
        xr_cut = np.array([[-1.0, 1.1], [1.2, 3.0]])

        # The bounding boxes do overlap, so a box-on-box test would accept
        seg_lo = np.minimum(xr_cut[0], xr_cut[1])
        seg_hi = np.maximum(xr_cut[0], xr_cut[1])
        assert np.all(seg_lo <= [0.2, 1.2]) and np.all(seg_hi >= [0.0, 1.0])

        assert not _cut_reaches_block(xr_cut, block)

    def test_screen_rejects_a_single_node_curve(self):
        """A curve of one node spans no segment and so reaches nothing."""
        block = self._block_spanning([0.0, 1.0], [0.5, 1.5])

        assert not _cut_reaches_block(np.array([[0.5, 1.0]]), block)

    def test_no_triangles_from_a_block_the_curve_misses(self):
        """A sign change across the medial axis does not make a cut.

        This block sits clear of the zigzag, but the nearest segment switches
        within it, so the distance field changes sign there without ever
        reaching zero. Marching cubes takes that at face value and returns
        triangles for a surface that is not on the cut curve, so the screen
        has to reject the block before the field is ever built.
        """
        block = self._block_spanning([1.21, 1.39], [1.83, 2.19])

        # The screen keeps the block out, so no spurious cut comes back
        assert not _cut_reaches_block(self.ZIGZAG, block)
        assert unstructured(ember.grid.Grid([block]), self.ZIGZAG) is None


# Which edges each of the 256 corner sign patterns cuts. ember.cut carried
# this as a table of its own until the marching cubes topology moved into
# _fortran/marching.f90; it is exactly the set of edges the triangle table
# names, so the reference below derives it rather than repeating it.
_REF_EDGETABLE = np.array(
    [
        # A set, because a pattern names the same edge once per triangle that
        # meets on it, and these are bits to be set rather than added
        sum(1 << e for e in {int(e) for e in _TRITABLE[case] if e >= 0})
        for case in range(256)
    ]
)


def _cube_index_numpy(d):
    """Corner sign pattern of every cell, for the reference loop below.

    The numpy version used before the corner sign patterns moved into
    ``_fortran/marching.f90``, slicing the field once per corner.
    """
    ni, nj, nk = d.shape
    ind = np.zeros((ni - 1, nj - 1, nk - 1), dtype=int)
    for v in range(8):
        ind[d[_vijk(d.shape, v)] < 0.0] |= 2**v
    return ind


def _marching_cubes_loop(data, dist):
    """Reference for :func:`ember.cut._marching_cubes`, kept for comparison.

    The pure Python implementation used before the topology moved to the
    Fortran kernel in ``_fortran/marching.f90``. Retained here, and nowhere in
    the package, purely so the kernel can be checked against it.
    """
    ni, nj, nk, nvar = data.shape

    # Find an index into edge table to see which edges are cut
    icube = _cube_index_numpy(dist)
    edge_index = _REF_EDGETABLE[icube]

    # Now treat each cell individually
    # Most cells are not cut so for loop is not too bad
    triangles = []
    # Walk the cells i fastest, as the kernel does, so the triangles come
    # out in the same order
    for k in range(nk - 1):
        for j in range(nj - 1):
            for i in range(ni - 1):
                # Skip uncut cells
                if not edge_index[i, j, k]:
                    continue

                # Preallocate for vertices that could be on any of 12 edges
                cut_edges = np.full((12, nvar), np.nan)

                # Loop over the vertices
                for e in range(12):
                    # If the edge index contains the bit
                    if edge_index[i, j, k] & 2**e:
                        # Get start and end indices for the edge
                        ijk_st, ijk_en = _eijk(i, j, k, e)

                        # Slice spatial dimensions, variables are in last axis
                        data_st = data[ijk_st]  # Shape (nvar,)
                        data_en = data[ijk_en]  # Shape (nvar,)

                        # Perform linear interpolation
                        frac = -dist[ijk_st] / (dist[ijk_en] - dist[ijk_st])
                        assert (frac >= 0.0) and (frac <= 1.0)
                        cut_edges[e] = data_st + (data_en - data_st) * frac

                # We have found all the vertices we will need
                # Now use cube_index to look up in TRITABLE how to
                # assemble into triangles
                triangle_index = _TRITABLE[icube[i, j, k]]

                # Loop over the triangle indices in threes
                for itri in range(0, len(triangle_index), 3):
                    # Sentinel value indices no more triangles
                    if triangle_index[itri] == -1:
                        break

                    # Pull out the cut edges for this triangle
                    triangles.append(cut_edges[triangle_index[itri : itri + 3]])

    if triangles:
        return np.stack(triangles)
    else:
        return None


class TestStraightCut:
    """A cut along a single segment runs along the whole of its line."""

    def test_line_distance_matches_brute_force(self):
        """The distance from the line through a segment, past both ends."""
        rng = np.random.default_rng(0)
        for xr in (
            np.array([[0.43, 0.4], [0.43, 1.6]]),
            np.array([[-0.1, 1.03], [1.1, 1.03]]),
            np.array([[0.2, 0.4], [0.7, 1.6]]),
        ):
            q = (rng.random((5000, 2)) * 2.0).astype(np.float32)
            np.testing.assert_allclose(
                _line_distance(xr, q), _cut_field_reference(xr, q), atol=1e-6
            )

    def test_short_segment_cuts_the_whole_block(self):
        """A segment ending inside a block still cuts right across it."""
        block = TestCutScreen._block_spanning([0.0, 1.0], [0.5, 1.5], (9, 9, 5))
        cut = unstructured(block, np.array([[0.5, 0.9], [0.5, 1.1]]))

        np.testing.assert_allclose(cut.nodes.x, 0.5, atol=1e-6)
        np.testing.assert_allclose(
            [cut.nodes.r.min(), cut.nodes.r.max()], [0.5, 1.5], atol=1e-6
        )

    def test_kernel_line_matches_a_distance_field(self):
        """Forming a line's distance in the kernel cuts as the field would."""
        block = TestCutScreen._block_spanning([0.0, 1.0], [0.5, 1.5], (9, 8, 7))
        xr_cut = np.array([[0.13, 0.37], [0.71, 1.66]])
        x, r = block.xrt_nd[..., 0], block.xrt_nd[..., 1]

        verts, faces = _marching_cubes(block._data, x, r, _line_normal(xr_cut))
        verts_f, faces_f = _marching_cubes(
            block._data, _line_distance(xr_cut, block.xrt_nd[..., :2])
        )

        np.testing.assert_array_equal(faces, faces_f)
        np.testing.assert_allclose(verts, verts_f, rtol=1e-5, atol=1e-6)

    def test_screen_follows_the_line(self):
        """The screen takes a block the line crosses, wherever the segment is."""
        block = TestCutScreen._block_spanning([0.0, 1.0], [0.5, 1.5])

        # The segment is well clear of the block, but its line runs through it
        assert _cut_reaches_block(np.array([[0.5, 3.0], [0.5, 4.0]]), block)

        # A line that misses the box altogether
        assert not _cut_reaches_block(np.array([[2.0, 0.0], [2.0, 1.0]]), block)


def _cut_field_reference(xr, q):
    """Signed distance to a curve and its end rays, by brute force in float64.

    Signed by the nearest piece, which for a curve and rays that do not cross
    themselves is the side of the whole cut that ``cut_distance`` counts.
    """
    xr = np.asarray(xr, dtype=float)
    u0 = (xr[1] - xr[0]) / np.linalg.norm(xr[1] - xr[0])
    u1 = (xr[-1] - xr[-2]) / np.linalg.norm(xr[-1] - xr[-2])
    pieces = (
        [(xr[0], u0, -np.inf, 0.0)]
        + [(xr[s], xr[s + 1] - xr[s], 0.0, 1.0) for s in range(len(xr) - 1)]
        + [(xr[-1], u1, 0.0, np.inf)]
    )
    best = np.full(q.shape[:-1], np.inf)
    sgn = np.ones(q.shape[:-1])
    for o, b, h_lo, h_hi in pieces:
        a = q - o
        h = np.clip((a @ b) / (b @ b), h_lo, h_hi)
        perp = a - h[..., np.newaxis] * b
        dist = np.sqrt((perp * perp).sum(-1))
        cross = perp[..., 1] * b[0] - perp[..., 0] * b[1]
        nearer = dist < best
        best = np.where(nearer, dist, best)
        sgn = np.where(nearer, np.where(cross >= 0.0, 1.0, -1.0), sgn)
    return best * sgn


class TestCutField:
    """The narrow-band field the cutting kernels take a polyline cut from."""

    SHAPE = (60, 50, 7)

    CURVES = {
        "radial_wiggle": np.stack(
            [0.5 + 0.1 * np.sin(np.linspace(0, 3, 17)), np.linspace(0.6, 1.4, 17)],
            -1,
        ),
        "along_x": np.stack(
            [np.linspace(0.1, 0.9, 9), 1.0 + 0.1 * np.sin(np.linspace(0, 3, 9))], -1
        ),
        "hook": np.array([[0.3, 0.6], [0.4, 1.0], [0.6, 1.2], [0.8, 1.1]]),
        "single": np.array([[0.2, 0.7], [0.6, 1.3]]),
        "u_turn": np.array([[0.2, 0.8], [0.7, 0.8], [0.7, 1.2], [0.2, 1.2]]),
    }

    @classmethod
    def _query(cls):
        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 0.5], cls.SHAPE)
        return xrt[..., :2].astype(np.float32)

    def test_matches_brute_force(self):
        """Signs everywhere, and distances wherever they are exact, agree."""
        q = self._query()
        for name, xr in self.CURVES.items():
            xr = xr.astype(np.float32)
            d = _cut_field(xr, q)
            ref = _cut_field_reference(xr, q.astype(float))

            # The far field carries only its sign
            exact = np.abs(d) < 1e30
            assert 0.0 < exact.mean() < 1.0, name

            clear = np.abs(ref) > 1e-5
            assert np.array_equal(np.sign(d)[clear], np.sign(ref)[clear]), name
            np.testing.assert_allclose(d[exact], ref[exact], atol=1e-6, err_msg=name)

    def test_exact_wherever_the_sign_changes(self):
        """Both ends of every grid edge the cut crosses get an exact distance."""
        q = self._query()
        for name, xr in self.CURVES.items():
            d = _cut_field(xr, q)
            for axis in range(3):
                changes = np.diff(np.sign(d), axis=axis) != 0
                lo = np.take(d, range(d.shape[axis] - 1), axis=axis)
                hi = np.take(d, range(1, d.shape[axis]), axis=axis)
                assert np.all(np.abs(lo[changes]) < 1e30), name
                assert np.all(np.abs(hi[changes]) < 1e30), name

    def test_single_segment_is_its_line(self):
        """A curve of one segment is the whole line through it."""
        q = self._query()
        xr = self.CURVES["single"]
        d = _cut_field(xr, q)
        line = _line_distance(xr, q)
        exact = np.abs(d) < 1e30
        np.testing.assert_allclose(d[exact], line[exact], atol=1e-6)
        assert np.array_equal(np.sign(d), np.sign(line))

    def test_u_turn_is_signed_by_side(self):
        """Between the rays of a curve that turns back is its left."""
        d = _cut_field(self.CURVES["u_turn"], self._query())
        x, r = (self._query()[..., c] for c in range(2))
        inside = (r > 0.85) & (r < 1.15) & (x < 0.65)
        outside = (r < 0.75) | (r > 1.25) | (x > 0.75)
        assert np.all(d[inside] > 0.0)
        assert np.all(d[outside] < 0.0)

    def test_no_sign_change_off_the_cut(self):
        """Where the nearest segment switches, the sign does not.

        The zigzag misses this block, but its nearest segment switches
        within it, to one that puts the block on its other side; the cut
        field, signed by side, holds one sign over it, so even without the
        block screen marching cubes finds nothing to cut.
        """
        block = TestCutScreen._block_spanning([1.21, 1.39], [1.83, 2.19])
        q = block.xrt_nd[..., :2] * block.L_ref
        zigzag = TestCutScreen.ZIGZAG

        d = _cut_field(zigzag, q)
        assert np.all(d > 0.0) or np.all(d < 0.0)
        assert _marching_cubes(block._data, d) is None


class TestMarchingCubesKernel:
    """The Fortran topology kernel behind _marching_cubes."""

    def test_matches_the_python_loop(self):
        """The kernel reproduces the loop it replaced, triangle for triangle.

        The triangles are compared with their vertices gathered back onto
        them, in the order the cells were walked in, i fastest in both. The
        kernel finds each fraction along an
        edge in single precision, and the loop in double from some edges'
        other ends, so a vertex differs from it by single precision round-off.
        """
        rng = np.random.default_rng(0)

        for shape in [(2, 2, 2), (3, 4, 5), (7, 6, 8), (2, 9, 3)]:
            for trial in range(25):
                if trial % 4 == 0:
                    # A plane through the block, so whole sheets of cells cut
                    n = np.arange(shape[0])[:, None, None]
                    dist = n - 0.5 * shape[0] + rng.normal(0.0, 0.3, shape)
                elif trial % 4 == 1:
                    # Noise, which lights up many of the 256 patterns at once
                    dist = rng.normal(0.0, 1.0, shape)
                elif trial % 4 == 2:
                    # Nodes sitting exactly on the cut
                    dist = rng.normal(0.0, 1.0, shape)
                    dist[rng.random(shape) < 0.2] = 0.0
                else:
                    # A sphere, giving a closed surface of every orientation
                    g = np.meshgrid(
                        *[np.linspace(-1, 1, n) for n in shape], indexing="ij"
                    )
                    dist = np.sqrt(sum(c**2 for c in g)) - 0.6

                data = rng.normal(0.0, 1.0, shape + (4,))

                expected = _marching_cubes_loop(data, dist)
                result = _marching_cubes(data, dist)

                if expected is None:
                    assert result is None, (shape, trial)
                    continue

                assert result is not None, (shape, trial)
                verts, faces = result
                actual = verts[faces]
                assert actual.shape == expected.shape, (shape, trial)
                assert actual.dtype == expected.dtype, (shape, trial)
                # equal_nan, because a block carries NaN for any variable
                # that has not been set, and those ride through the cut
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-5,
                    atol=1e-5,
                    equal_nan=True,
                    err_msg=str((shape, trial)),
                )

                # Each cut edge is one vertex, shared by every face on it
                assert verts.shape[0] == np.unique(faces).size, (shape, trial)
                assert verts.shape[0] <= faces.size, (shape, trial)

    def test_matches_on_a_real_block_cut(self, simple_block):
        """And on the distance field an actual cut produces."""
        xr_cut = np.array([[0.2, 0.6], [0.8, 1.4]])
        dist = _line_distance(xr_cut, simple_block.xrt_nd[..., :2] * simple_block.L_ref)
        data = simple_block._data

        expected = _marching_cubes_loop(data, dist)
        verts, faces = _marching_cubes(data, dist)

        assert expected is not None
        np.testing.assert_allclose(
            verts[faces], expected, rtol=1e-6, atol=1e-6, equal_nan=True
        )

        # A surface across many cells shares most of its vertices
        assert verts.shape[0] < faces.size / 2

    def test_more_triangles_than_cells(self):
        """A cut making more triangles than the room first given is complete.

        The kernel starts with room for one triangle per cell. A noisy field
        cuts nearly every cell, several times over, so it overflows that and
        has to be counted and run again; the result must still be the loop's.
        """
        rng = np.random.default_rng(3)
        shape = (6, 7, 8)
        dist = rng.normal(0.0, 1.0, shape)
        data = rng.normal(0.0, 1.0, shape + (2,))

        verts, faces = _marching_cubes(data, dist)
        assert faces.shape[0] > np.prod(np.subtract(shape, 1))
        np.testing.assert_allclose(
            verts[faces], _marching_cubes_loop(data, dist), rtol=1e-5, atol=1e-5
        )

    def test_uncut_field_returns_none(self):
        """A field of one sign produces no triangles at all."""
        data = np.ones((4, 4, 4, 2))

        assert _marching_cubes(data, np.ones((4, 4, 4))) is None
        assert _marching_cubes(data, -np.ones((4, 4, 4))) is None
