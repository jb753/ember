"""Tests for Grid resampling functionality (ember.grid).

Module tested: ember.grid

Test cases:
- test_resample_single_block: Resampling a grid with a single block
- test_resample_multiple_blocks: Resampling a grid with multiple blocks
- test_resample_with_patches: Resampling preserves patches correctly
- test_resample_scalar_factor: Resampling with scalar factor applied to all dimensions
- test_resample_tuple_factors: Resampling with different factors per dimension
- test_resample_empty_grid: Resampling an empty grid
- test_resample_preserves_block_metadata: Resampling preserves block metadata
- test_resample_method_chaining: Resample returns grid for method chaining
- test_resample_returns_new_grid: Resample returns a new Grid, does not mutate original
- test_resample_maintains_grid_structure: Resampling maintains grid structure and ordering
- test_resample_turbomachinery_grid: Resampling a typical turbomachinery grid setup
"""

import numpy as np
import pytest

from ember import block_util, util
from ember.block import Block
from ember.fluid import PerfectFluid
from ember.grid import Grid
from ember.patch import CoolingPatch, InviscidPatch, MixingPatch, PeriodicPatch


def _make_state_block(shape, P=101325.0, T=300.0, Vx=50.0, mu_turb=1e-4):
    """Create a block with fluid, coordinates and uniform flow state."""
    block = Block(shape=shape)
    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
    block.set_fluid(fluid)
    ni, nj, nk = shape
    x = np.linspace(0.0, 1.0, ni).reshape(-1, 1, 1) * np.ones(shape)
    r = np.linspace(0.5, 1.0, nj).reshape(1, -1, 1) * np.ones(shape)
    t = np.linspace(0.0, 0.1, nk).reshape(1, 1, -1) * np.ones(shape)
    block.set_x(x)
    block.set_r(r)
    block.set_t(t)
    block.set_P_T(P, T)
    block.set_Vx(Vx)
    block.set_Vr(0.0)
    block.set_Vt(0.0)
    if mu_turb is not None:
        block.set_mu_turb(mu_turb * np.ones(shape))
    return block


class TestGridResample:
    """Test cases for Grid.resample method."""

    def test_resample_single_block(self):
        """Test resampling a grid with a single block."""
        # Create a simple 3x3x3 block
        block = Block(shape=(3, 3, 3))
        xrt = util.linmesh3([0.0, 2.0], [1.0, 3.0], [0.0, 1.0], (3, 3, 3))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        # Create grid
        grid = Grid([block])
        original_shape = grid[0].shape

        # Resample with factor 2.0 (should increase resolution)
        resampled_grid = grid.resample(2.0)

        # Check that the method returns a new grid
        assert resampled_grid is not grid

        # Check that block was resampled (should have more points)
        new_shape = resampled_grid[0].shape
        assert all(new_shape[i] >= original_shape[i] for i in range(3))

        # Check that coordinates are still within bounds
        x_bounds = [xrt[..., 0].min(), xrt[..., 0].max()]
        r_bounds = [xrt[..., 1].min(), xrt[..., 1].max()]
        t_bounds = [xrt[..., 2].min(), xrt[..., 2].max()]

        new_x = resampled_grid[0].x
        new_r = resampled_grid[0].r
        new_t = resampled_grid[0].t

        assert new_x.min() >= x_bounds[0] and new_x.max() <= x_bounds[1]
        assert new_r.min() >= r_bounds[0] and new_r.max() <= r_bounds[1]
        assert new_t.min() >= t_bounds[0] and new_t.max() <= t_bounds[1]

    def test_resample_multiple_blocks(self):
        """Test resampling a grid with multiple blocks."""
        # Create multiple blocks with different shapes
        block1 = Block(shape=(4, 3, 2))
        block2 = Block(shape=(3, 4, 3))

        xrt1 = util.linmesh3([0.0, 1.0], [1.0, 2.0], [0.0, 0.5], (4, 3, 2))
        xrt2 = util.linmesh3([1.0, 2.0], [2.0, 3.0], [0.1, 0.6], (3, 4, 3))

        block1.set_x(xrt1[..., 0])
        block1.set_r(xrt1[..., 1])
        block1.set_t(xrt1[..., 2])
        block2.set_x(xrt2[..., 0])
        block2.set_r(xrt2[..., 1])
        block2.set_t(xrt2[..., 2])

        # Create grid
        grid = Grid([block1, block2])
        original_shapes = [block.shape for block in grid]

        # Resample with factor 0.7 (should decrease resolution)
        grid = grid.resample(0.7)

        # Check that all blocks were resampled
        new_shapes = [block.shape for block in grid]

        for i, (orig_shape, new_shape) in enumerate(zip(original_shapes, new_shapes)):
            # Should have fewer points for downsampling
            assert all(new_shape[j] <= orig_shape[j] for j in range(3)), (
                f"Block {i} not properly downsampled"
            )

        # Check grid still has same number of blocks
        assert len(grid) == 2

    def test_resample_with_patches(self):
        """Test resampling preserves patches correctly."""
        # Create block with patches
        block = Block(shape=(5, 4, 3))
        xrt = util.linmesh3([0.0, 2.0], [1.0, 2.0], [0.0, 1.0], (5, 4, 3))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        # Add patches. The types are incidental: resample keys on
        # patch.ijk_lim_abs alone, and these partial faces are shapes the
        # characteristic inlet and outlet could never take.
        inlet_patch = InviscidPatch(i=0, j=(1, 2), k=(0, 1), label="inlet")
        outlet_patch = CoolingPatch(i=-1, j=(1, 2), k=(0, 1), label="outlet")
        periodic_patch = PeriodicPatch(i=(1, 3), j=0, k=(0, -1), label="periodic")

        block.patches.extend([inlet_patch, outlet_patch, periodic_patch])

        # Create grid
        grid = Grid([block])
        original_patch_count = len(grid[0].patches)

        # Resample
        grid = grid.resample(1.5)

        # Check patches are preserved
        assert len(grid[0].patches) == original_patch_count

        # Check patch labels are preserved
        labels = [p.label for p in grid[0].patches]
        assert "inlet" in labels
        assert "outlet" in labels
        assert "periodic" in labels

        # Check patch types are preserved
        types = [type(p).__name__ for p in grid[0].patches]
        assert "InviscidPatch" in types
        assert "CoolingPatch" in types
        assert "PeriodicPatch" in types

    def test_resample_scalar_factor(self):
        """Test resampling with scalar factor applied to all dimensions."""
        block = Block(shape=(4, 4, 4))
        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 1.0], (4, 4, 4))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        grid = Grid([block])

        # Resample with scalar factor
        factor = 1.8
        grid = grid.resample(factor)

        new_shape = grid[0].shape

        # All dimensions should be affected by the same factor
        # (exact new size depends on block.resample implementation)
        assert new_shape[0] > 4 and new_shape[1] > 4 and new_shape[2] > 4

    def test_resample_tuple_factors(self):
        """Test resampling with different factors per dimension."""
        block = Block(shape=(6, 4, 3))
        xrt = util.linmesh3([0.0, 2.0], [0.5, 1.5], [0.0, 0.5], (6, 4, 3))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        grid = Grid([block])
        original_shape = grid[0].shape

        # Resample with different factors per dimension
        factors = (0.5, 1.0, 2.0)  # decrease i, keep j same, increase k
        grid = grid.resample(factors)

        new_shape = grid[0].shape

        # Check directional effects (approximate due to resampling algorithm)
        assert new_shape[0] <= original_shape[0], "i-direction should be downsampled"
        assert new_shape[2] >= original_shape[2], "k-direction should be upsampled"

    def test_resample_empty_grid(self):
        """Test resampling an empty grid."""
        grid = Grid([])

        # Should not raise an error
        result = grid.resample(2.0)

        # Should return a new grid
        assert result is not grid
        assert len(result) == 0

    def test_resample_preserves_block_metadata(self):
        """Test that resampling preserves block metadata."""
        block = Block(shape=(3, 3, 3))
        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 1.0], (3, 3, 3))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        # Add some metadata
        block._metadata["test_key"] = "test_value"
        block._metadata["number"] = 42

        grid = Grid([block])

        # Resample
        grid = grid.resample(1.2)

        # Check metadata is preserved
        assert grid[0]._metadata["test_key"] == "test_value"
        assert grid[0]._metadata["number"] == 42

    def test_resample_method_chaining(self):
        """Test that resample returns a grid that supports method chaining."""
        block = Block(shape=(3, 3, 3))
        xrt = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 1.0], (3, 3, 3))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        grid = Grid([block])

        # Method chaining should work and return a Grid
        result = grid.resample(1.1).resample(0.9)

        assert isinstance(result, Grid)
        assert len(result) == 1

    def test_resample_returns_new_grid(self):
        """Test that resample returns a new Grid and does not mutate the original."""
        block = Block(shape=(4, 3, 2))
        xrt = util.linmesh3([0.0, 2.0], [1.0, 3.0], [0.0, 1.0], (4, 3, 2))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        grid = Grid([block])
        original_shape = grid[0].shape

        # Resample
        resampled = grid.resample(1.5)

        # Should be a different object
        assert resampled is not grid
        assert len(resampled) == 1

        # Original grid should be unchanged
        assert grid[0].shape == original_shape

    def test_resample_maintains_grid_structure(self):
        """Test resampling maintains grid structure and ordering."""
        block1 = Block(shape=(3, 3, 3))
        block2 = Block(shape=(3, 3, 3))

        xrt1 = util.linmesh3([0.0, 1.0], [0.5, 1.5], [0.0, 1.0], (3, 3, 3))
        xrt2 = util.linmesh3([1.0, 2.0], [0.5, 1.5], [0.0, 1.0], (3, 3, 3))

        block1.set_x(xrt1[..., 0])
        block1.set_r(xrt1[..., 1])
        block1.set_t(xrt1[..., 2])
        block2.set_x(xrt2[..., 0])
        block2.set_r(xrt2[..., 1])
        block2.set_t(xrt2[..., 2])

        # Create grid
        grid = Grid([block1, block2])

        # Store original coordinate bounds for verification
        orig_x1_bounds = [block1.x.min(), block1.x.max()]
        orig_x2_bounds = [block2.x.min(), block2.x.max()]

        # Resample
        grid = grid.resample(1.2)

        # Check grid structure is preserved
        assert len(grid) == 2

        # Check coordinate bounds are preserved
        new_x1_bounds = [grid[0].x.min(), grid[0].x.max()]
        new_x2_bounds = [grid[1].x.min(), grid[1].x.max()]

        np.testing.assert_allclose(new_x1_bounds, orig_x1_bounds, rtol=1e-5)
        np.testing.assert_allclose(new_x2_bounds, orig_x2_bounds, rtol=1e-5)


class TestGridResampleValues:
    """Tests that verify interpolated coordinate values after resampling."""

    def test_resample_linear_mesh_corner_values(self):
        """Corner coordinates must be exactly preserved after resampling."""
        block = Block(shape=(5, 4, 3))
        xrt = util.linmesh3([0.0, 4.0], [1.0, 4.0], [0.0, 2.0], (5, 4, 3))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])
        grid = Grid([block])

        resampled = grid.resample(2.0)
        b = resampled[0]

        # All eight corners must be exactly preserved
        np.testing.assert_allclose(b.x[0, 0, 0], 0.0, atol=1e-5)
        np.testing.assert_allclose(b.x[-1, 0, 0], 4.0, atol=1e-5)
        np.testing.assert_allclose(b.r[0, 0, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(b.r[0, -1, 0], 4.0, atol=1e-5)
        np.testing.assert_allclose(b.t[0, 0, 0], 0.0, atol=1e-5)
        np.testing.assert_allclose(b.t[0, 0, -1], 2.0, atol=1e-5)

    def test_resample_linear_mesh_interior_values(self):
        """For a linear mesh, every resampled coordinate must lie on the original
        linear function — i.e. x = a + b*i_frac, etc."""
        ni, nj, nk = 5, 5, 5
        block = Block(shape=(ni, nj, nk))
        xrt = util.linmesh3([0.0, 1.0], [2.0, 3.0], [10.0, 20.0], (ni, nj, nk))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])
        grid = Grid([block])

        resampled = grid.resample(2.0)
        b = resampled[0]

        ni_new, nj_new, nk_new = b.shape

        # x varies only with i, r only with j, t only with k on a linmesh
        # Check every point against the expected linear interpolant
        i_frac = np.arange(ni_new) / (ni_new - 1)
        j_frac = np.arange(nj_new) / (nj_new - 1)
        k_frac = np.arange(nk_new) / (nk_new - 1)

        expected_x = i_frac[:, None, None] * np.ones((1, nj_new, nk_new))
        expected_r = 2.0 + j_frac[None, :, None] * np.ones((ni_new, 1, nk_new))
        expected_t = 10.0 + k_frac[None, None, :] * 10.0 * np.ones((ni_new, nj_new, 1))

        np.testing.assert_allclose(b.x, expected_x, atol=1e-4)
        np.testing.assert_allclose(b.r, expected_r, atol=1e-4)
        np.testing.assert_allclose(b.t, expected_t, atol=1e-4)

    def test_resample_downsample_preserves_linear_values(self):
        """Downsampling a linear mesh should also give exactly linear values."""
        ni, nj, nk = 9, 9, 9
        block = Block(shape=(ni, nj, nk))
        xrt = util.linmesh3([0.0, 8.0], [1.0, 9.0], [0.0, 8.0], (ni, nj, nk))
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])
        grid = Grid([block])

        resampled = grid.resample(0.5)
        b = resampled[0]

        ni_new, nj_new, nk_new = b.shape

        i_frac = np.arange(ni_new) / (ni_new - 1)
        j_frac = np.arange(nj_new) / (nj_new - 1)
        k_frac = np.arange(nk_new) / (nk_new - 1)

        expected_x = i_frac[:, None, None] * 8.0 * np.ones((1, nj_new, nk_new))
        expected_r = 1.0 + j_frac[None, :, None] * 8.0 * np.ones((ni_new, 1, nk_new))
        expected_t = k_frac[None, None, :] * 8.0 * np.ones((ni_new, nj_new, 1))

        np.testing.assert_allclose(b.x, expected_x, atol=1e-4)
        np.testing.assert_allclose(b.r, expected_r, atol=1e-4)
        np.testing.assert_allclose(b.t, expected_t, atol=1e-4)

    def test_resample_downsamples_wdist_at_coincident_nodes(self):
        """Downsampling must carry wall distance onto the coarse grid, sampling it
        exactly at the node-coincident coarse nodes.

        ``resample(0.5)`` halves each dimension node-coincidentally (a 9-node edge
        becomes the 5 even-indexed fine nodes), so the coarse wall distance must
        equal the fine field at those nodes. This is the property full-multigrid
        relies on when it resamples a grid carrying ``wdist`` -- e.g. before a TS3
        run, whose input file requires wall distance on every level. A non-linear
        field is used so the check is only satisfied by exact node-coincident
        sampling; a linear field would pass even under interpolation.
        """
        ni, nj, nk = 9, 9, 9
        block = Block(shape=(ni, nj, nk))
        block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72))
        xrt = util.linmesh3([0.0, 8.0], [1.0, 9.0], [0.0, 8.0], (ni, nj, nk))
        x, r, t = xrt[..., 0], xrt[..., 1], xrt[..., 2]
        block.set_x(x)
        block.set_r(r)
        block.set_t(t)

        # Strictly-positive (set_wdist requires it), non-linear wall-distance field.
        wdist_fine = (1.0 + 0.1 * (x**2 + r**2 + t**2)).astype(np.float32)
        block.set_wdist(wdist_fine)

        coarse = Grid([block]).resample(0.5)[0]

        # 9 -> 5 per dimension, with coarse node i coincident with fine node 2*i.
        assert coarse.shape == (5, 5, 5)
        np.testing.assert_allclose(coarse.x, x[::2, ::2, ::2], rtol=1e-5)
        np.testing.assert_allclose(
            coarse.wdist, wdist_fine[::2, ::2, ::2], rtol=1e-5, atol=1e-6
        )

    def test_resample_nonlinear_mesh_interpolation(self):
        """Interior points of a curved mesh must match bilinear interpolation
        from the original grid — checked at a single known interior point."""
        ni, nj, nk = 3, 3, 3
        block = Block(shape=(ni, nj, nk))

        # Build a mesh where x = i^2 / (ni-1)^2, others linear
        i_idx = np.arange(ni)
        j_idx = np.arange(nj)
        k_idx = np.arange(nk)
        x = (i_idx[:, None, None] / (ni - 1)) ** 2 * np.ones((1, nj, nk))
        r = 1.0 + j_idx[None, :, None] / (nj - 1) * np.ones((ni, 1, nk))
        t = k_idx[None, None, :] / (nk - 1) * np.ones((ni, nj, 1))

        xrt = np.stack([x, r, t], axis=-1).astype(np.float32)
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])
        grid = Grid([block])

        resampled = grid.resample(2.0)
        b = resampled[0]

        # Corners must be exactly preserved
        np.testing.assert_allclose(b.x[0, 0, 0], 0.0, atol=1e-5)
        np.testing.assert_allclose(b.x[-1, 0, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(b.r[0, 0, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(b.r[0, -1, 0], 2.0, atol=1e-5)
        np.testing.assert_allclose(b.t[0, 0, 0], 0.0, atol=1e-5)
        np.testing.assert_allclose(b.t[0, 0, -1], 1.0, atol=1e-5)

        # The middle resampled i-index maps to original index 1 (a grid point), so x = (1/2)^2 = 0.25
        mid_i = b.shape[0] // 2
        np.testing.assert_allclose(b.x[mid_i, 0, 0], 0.25, atol=1e-4)


class TestGridResampleIntegration:
    """Integration tests for Grid.resample with real-world scenarios."""

    def test_resample_turbomachinery_grid(self):
        """Test resampling a typical turbomachinery grid setup."""
        # Create a simplified turbomachinery-like grid
        ni, nj, nk = 10, 8, 15  # Axial, radial, circumferential

        block = Block(shape=(ni, nj, nk))

        # Create cylindrical-like coordinates
        x_vals = np.linspace(0.0, 1.0, ni)
        r_vals = np.linspace(0.5, 1.0, nj)
        t_vals = np.linspace(0.0, 2 * np.pi / nk, nk)  # Small circumferential sector

        x, r, t = np.meshgrid(x_vals, r_vals, t_vals, indexing="ij")
        xrt = np.stack([x, r, t], axis=-1)
        block.set_x(xrt[..., 0])
        block.set_r(xrt[..., 1])
        block.set_t(xrt[..., 2])

        # Add typical turbomachinery patches. Partial faces, so patch types
        # without geometric preconditions; resample reads only their limits.
        inlet = InviscidPatch(i=0, j=(1, -2), k=(1, -2), label="inlet")
        outlet = CoolingPatch(i=-1, j=(1, -2), k=(1, -2), label="outlet")
        hub = PeriodicPatch(i=(1, -2), j=0, k=(1, -2), label="hub")
        shroud = PeriodicPatch(i=(1, -2), j=-1, k=(1, -2), label="shroud")

        block.patches.extend([inlet, outlet, hub, shroud])

        grid = Grid([block])

        # Resample with different factors for each direction
        # Higher resolution in circumferential direction
        factors = (1.0, 1.0, 2.0)  # Keep axial/radial, increase circumferential
        grid = grid.resample(factors)

        # Check that resampling worked
        new_shape = grid[0].shape
        assert new_shape[2] > nk, "Circumferential resolution should increase"

        # Check patches are still there and functional
        assert len(grid[0].patches) == 4
        patch_labels = [p.label for p in grid[0].patches]
        assert all(
            label in patch_labels for label in ["inlet", "outlet", "hub", "shroud"]
        )

        # Check that patch shapes can still be accessed (tests patch resampling)
        for patch in grid[0].patches:
            shape = patch.shape  # This would fail if patch indices weren't updated
            assert all(s > 0 for s in shape), f"Invalid patch shape: {shape}"


class TestGridInterpFrom:
    """Tests for Grid.interp_from method."""

    def test_same_shape_copies_conserved(self):
        """Same-shape interp_from copies conserved variables exactly."""
        src = _make_state_block((4, 4, 4), P=2e5, T=350.0, Vx=100.0, mu_turb=2e-4)
        tgt = _make_state_block((4, 4, 4))

        Grid([tgt]).interp_from_grid(Grid([src]))

        np.testing.assert_allclose(tgt.conserved, src.conserved, rtol=1e-5)
        np.testing.assert_allclose(tgt.mu_turb, src.mu_turb, rtol=1e-5)

    def test_same_shape_different_fluid(self):
        """A different gas receives the same physical state, not the same numbers.

        The transfer goes through pressure, temperature and velocity, which are
        properties of the flow. The conserved variables are not: `rhoe` depends
        on the gas through `cv` and on where its energy datum sits, so the same
        state has different conserved variables under a different fluid, and
        preserving those numbers would mean silently changing the temperature.
        """
        src = _make_state_block((4, 4, 4), P=2e5, T=350.0)

        # Target with a different fluid (different V_ref, rho_ref)
        tgt = Block(shape=(4, 4, 4))
        fluid2 = PerfectFluid(cp=1004.0, gamma=1.35, mu=2e-5, Pr=0.71)
        tgt.set_fluid(fluid2)
        ni, nj, nk = (4, 4, 4)
        x = np.linspace(0.0, 1.0, ni).reshape(-1, 1, 1) * np.ones((4, 4, 4))
        r = np.linspace(0.5, 1.0, nj).reshape(1, -1, 1) * np.ones((4, 4, 4))
        t = np.linspace(0.0, 0.1, nk).reshape(1, 1, -1) * np.ones((4, 4, 4))
        tgt.set_x(x)
        tgt.set_r(r)
        tgt.set_t(t)
        tgt.set_P_T(101325.0, 300.0)
        tgt.set_mu_turb(np.ones((4, 4, 4)) * 1e-4)

        Grid([tgt]).interp_from_grid(Grid([src]))

        # The physical state crosses unchanged.
        for name in ("P", "T", "Vx", "Vr", "Vt"):
            np.testing.assert_allclose(
                getattr(tgt, name),
                getattr(src, name),
                rtol=1e-4,
                err_msg=f"{name} was not preserved across the fluid change",
            )
        np.testing.assert_allclose(tgt.mu_turb, src.mu_turb, rtol=1e-4)

        # And the conserved variables therefore differ, because cv does.
        assert not np.allclose(tgt.conserved, src.conserved, rtol=1e-4)

    def test_upsample_constant_field(self):
        """Upsampling a uniform state gives the same uniform state everywhere."""
        P, T, Vx, mu = 2e5, 400.0, 80.0, 3e-4
        src = _make_state_block((3, 3, 3), P=P, T=T, Vx=Vx, mu_turb=mu)
        tgt = _make_state_block((6, 6, 6), P=101325.0, T=300.0)

        Grid([tgt]).interp_from_grid(Grid([src]))

        ref = src.conserved[0, 0, 0]
        np.testing.assert_allclose(
            tgt.conserved, np.broadcast_to(ref, tgt.conserved.shape), rtol=1e-4
        )
        np.testing.assert_allclose(tgt.mu_turb, mu, rtol=1e-4)

    def test_downsample_constant_field(self):
        """Downsampling a uniform state gives the same uniform state everywhere."""
        P, T, Vx, mu = 1.5e5, 320.0, 50.0, 5e-4
        src = _make_state_block((8, 8, 8), P=P, T=T, Vx=Vx, mu_turb=mu)
        tgt = _make_state_block((3, 3, 3), P=101325.0, T=300.0)

        Grid([tgt]).interp_from_grid(Grid([src]))

        ref = src.conserved[0, 0, 0]
        np.testing.assert_allclose(
            tgt.conserved, np.broadcast_to(ref, tgt.conserved.shape), rtol=1e-4
        )
        np.testing.assert_allclose(tgt.mu_turb, mu, rtol=1e-4)

    def test_interpolation_linear_field(self):
        """Interpolated values lie on the original linear field."""
        ni, nj, nk = 5, 5, 5
        src = Block(shape=(ni, nj, nk))
        fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)
        src.set_fluid(fluid)
        x = np.linspace(0.0, 1.0, ni).reshape(-1, 1, 1) * np.ones((ni, nj, nk))
        r = np.linspace(0.5, 1.0, nj).reshape(1, -1, 1) * np.ones((ni, nj, nk))
        t = np.linspace(0.0, 0.1, nk).reshape(1, 1, -1) * np.ones((ni, nj, nk))
        src.set_x(x)
        src.set_r(r)
        src.set_t(t)

        # Linear axial velocity field: Vx varies linearly with i-index
        i_frac = np.linspace(0.0, 1.0, ni).reshape(-1, 1, 1) * np.ones((ni, nj, nk))
        Vx_src = 50.0 + 100.0 * i_frac
        src.set_P_T(101325.0, 300.0)
        src.set_Vx(Vx_src)
        src.set_Vr(np.zeros((ni, nj, nk)))
        src.set_Vt(np.zeros((ni, nj, nk)))
        src.set_mu_turb(np.zeros((ni, nj, nk)))

        ni2, nj2, nk2 = 9, 5, 5
        tgt = Block(shape=(ni2, nj2, nk2))
        tgt.set_fluid(fluid)
        x2 = np.linspace(0.0, 1.0, ni2).reshape(-1, 1, 1) * np.ones((ni2, nj2, nk2))
        r2 = np.linspace(0.5, 1.0, nj2).reshape(1, -1, 1) * np.ones((ni2, nj2, nk2))
        t2 = np.linspace(0.0, 0.1, nk2).reshape(1, 1, -1) * np.ones((ni2, nj2, nk2))
        tgt.set_x(x2)
        tgt.set_r(r2)
        tgt.set_t(t2)
        tgt.set_P_T(101325.0, 300.0)
        tgt.set_mu_turb(np.zeros((ni2, nj2, nk2)))

        Grid([tgt]).interp_from_grid(Grid([src]))

        i_frac2 = np.linspace(0.0, 1.0, ni2).reshape(-1, 1, 1) * np.ones(
            (ni2, nj2, nk2)
        )
        expected_Vx = 50.0 + 100.0 * i_frac2
        np.testing.assert_allclose(tgt.Vx, expected_Vx, atol=1e-3)

    def test_multi_block_grid(self):
        """interp_from works block-by-block on a multi-block grid."""
        src1 = _make_state_block((4, 4, 4), P=2e5, T=350.0)
        src2 = _make_state_block((4, 4, 4), P=3e5, T=400.0)
        tgt1 = _make_state_block((6, 6, 6))
        tgt2 = _make_state_block((6, 6, 6))

        Grid([tgt1, tgt2]).interp_from_grid(Grid([src1, src2]))

        # Both target blocks should have the uniform state from their source
        ref1 = src1.conserved[0, 0, 0]
        ref2 = src2.conserved[0, 0, 0]
        np.testing.assert_allclose(
            tgt1.conserved, np.broadcast_to(ref1, tgt1.conserved.shape), rtol=1e-4
        )
        np.testing.assert_allclose(
            tgt2.conserved, np.broadcast_to(ref2, tgt2.conserved.shape), rtol=1e-4
        )

    def test_critical_index_mismatch_raises(self):
        """Mismatched number of critical indices raises ValueError."""
        # src inlet covers j=(1, 3) -> critical j indices [0, 1, 3, 5]
        src = _make_state_block((4, 6, 4))
        src.patches.append(InviscidPatch(i=0, j=(1, 3), k=(0, -1)))

        # tgt has no patches -> critical j indices [0, 7] only (2 vs 4)
        tgt = _make_state_block((4, 8, 4))

        with pytest.raises(ValueError, match="critical indices"):
            Grid([tgt]).interp_from_grid(Grid([src]))

    def test_critical_index_aware_coords(self):
        """Patch j-boundary in src lands exactly at the corresponding boundary in tgt."""
        fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)

        # src: 5 j-points, inlet patch j=(1,3) -> critical j indices [0, 1, 3, 4]
        # Set a linearly varying Vx field along j so we can check alignment
        ni, nj, nk = 4, 5, 4
        src = Block(shape=(ni, nj, nk))
        src.set_fluid(fluid)
        x = np.linspace(0.0, 1.0, ni).reshape(-1, 1, 1) * np.ones((ni, nj, nk))
        r = np.linspace(0.5, 1.0, nj).reshape(1, -1, 1) * np.ones((ni, nj, nk))
        t = np.linspace(0.0, 0.1, nk).reshape(1, 1, -1) * np.ones((ni, nj, nk))
        src.set_x(x)
        src.set_r(r)
        src.set_t(t)
        j_frac = np.linspace(0.0, 1.0, nj).reshape(1, -1, 1) * np.ones((ni, nj, nk))
        src.set_P_T(101325.0, 300.0)
        src.set_Vx(50.0 + 100.0 * j_frac)
        src.set_Vr(np.zeros((ni, nj, nk)))
        src.set_Vt(np.zeros((ni, nj, nk)))
        src.set_mu_turb(np.zeros((ni, nj, nk)))
        src.patches.append(InviscidPatch(i=0, j=(1, 3), k=(0, -1)))

        # tgt: 9 j-points, inlet patch j=(2,6) -> critical j indices [0, 2, 6, 8]
        # j=2 in tgt maps to j=1 in src, j=6 in tgt maps to j=3 in src
        ni2, nj2, nk2 = 4, 9, 4
        tgt = Block(shape=(ni2, nj2, nk2))
        tgt.set_fluid(fluid)
        x2 = np.linspace(0.0, 1.0, ni2).reshape(-1, 1, 1) * np.ones((ni2, nj2, nk2))
        r2 = np.linspace(0.5, 1.0, nj2).reshape(1, -1, 1) * np.ones((ni2, nj2, nk2))
        t2 = np.linspace(0.0, 0.1, nk2).reshape(1, 1, -1) * np.ones((ni2, nj2, nk2))
        tgt.set_x(x2)
        tgt.set_r(r2)
        tgt.set_t(t2)
        tgt.set_P_T(101325.0, 300.0)
        tgt.set_mu_turb(np.zeros((ni2, nj2, nk2)))
        tgt.patches.append(InviscidPatch(i=0, j=(2, 6), k=(0, -1)))

        Grid([tgt]).interp_from_grid(Grid([src]))

        # tgt j=2 should exactly match src j=1
        np.testing.assert_allclose(tgt.Vx[:, 2, :], src.Vx[:, 1, :], atol=1e-3)
        # tgt j=6 should exactly match src j=3
        np.testing.assert_allclose(tgt.Vx[:, 6, :], src.Vx[:, 3, :], atol=1e-3)


def test_a_vector_resamples_as_a_block_edge_does():
    """The 1D resample and the block resample interpolate coordinates alike."""
    x = np.cumsum(1.25 ** np.arange(9)).astype(np.float32)
    x = (x - x[0]) / (x[-1] - x[0])
    block = _make_state_block((9, 3, 3))
    block.set_x(x.reshape(-1, 1, 1) * np.ones((9, 3, 3)))

    fine = block_util.resample(block, (2.0, 1.0, 1.0))
    x_vec = util.resample_factor(x, 2.0)

    np.testing.assert_allclose(fine.x[:, 0, 0], x_vec, rtol=0, atol=2e-7)


@pytest.mark.parametrize("shape", [(5, 5, 5), (9, 5, 7)])
def test_a_turbulent_viscosity_that_is_not_set_is_not_interpolated(shape):
    """As on a grid that has only had an inviscid march."""
    src = _make_state_block((5, 5, 5), T=350.0, mu_turb=None)
    tgt, bare = _make_state_block(shape), _make_state_block(shape, mu_turb=None)
    Grid([tgt, bare]).interp_from_grid(Grid([src, src.copy()]))
    for block in (tgt, bare):
        np.testing.assert_allclose(block.T, 350.0, rtol=1e-4)
    np.testing.assert_allclose(tgt.mu_turb, 1e-4, rtol=1e-5)
    with pytest.raises(ValueError, match="mu_turb"):
        _ = bare.mu_turb


class TestInterpFromArrays:
    """Tests for interpolating a flow field that arrives without a mesh."""

    def _arrays(self, shape, P=2e5, T=350.0, Vx=100.0, mu_turb=2e-4):
        ones = np.ones(shape, dtype=np.float32)
        return [P * ones, T * ones, Vx * ones, 0.0 * ones, 0.0 * ones, mu_turb * ones]

    def test_same_shape_lands_verbatim(self):
        tgt = _make_state_block((4, 4, 4))

        Grid([tgt]).interp_from_arrays([self._arrays((4, 4, 4))])

        np.testing.assert_allclose(tgt.P, 2e5, rtol=1e-5)
        np.testing.assert_allclose(tgt.T, 350.0, rtol=1e-5)
        np.testing.assert_allclose(tgt.Vx, 100.0, rtol=1e-5)

    def test_a_patched_target_accepts_an_unpatched_field(self):
        """The case block-to-block cannot do.

        A bare field has no patch layout, so there is nothing to align to and
        the mapping runs end to end. Interpolating a flow field, unlike
        interpolating coordinates, does not need boundaries to land exactly.
        """
        tgt = _make_state_block((9, 5, 3))
        tgt.patches.append(InviscidPatch(i=0, j=(1, 3), k=(0, -1)))

        Grid([tgt]).interp_from_arrays([self._arrays((5, 3, 3))])

        np.testing.assert_allclose(tgt.T, 350.0, rtol=1e-4)

    def test_a_uniform_field_upsamples_uniformly(self):
        tgt = _make_state_block((7, 7, 7), P=101325.0, T=300.0)

        Grid([tgt]).interp_from_arrays([self._arrays((3, 3, 3))])

        np.testing.assert_allclose(tgt.P, 2e5, rtol=1e-4)
        np.testing.assert_allclose(tgt.T, 350.0, rtol=1e-4)

    def test_critical_indices_are_the_ends_and_patch_boundaries(self):
        block = _make_state_block((9, 7, 3))
        block.patches.append(InviscidPatch(i=0, j=(2, 4), k=(0, -1)))

        crit = block_util.critical_indices(block)

        assert all(c.dtype == np.int32 for c in crit)
        assert [c.tolist() for c in crit] == [[0, 8], [0, 2, 4, 6], [0, 2]]

    def test_saved_critical_indices_land_patch_boundaries(self):
        """Indices kept with a field put its patch boundaries back in place.

        A field that varies only in `j`, with a patch boundary at a different
        index in source and target: paired, the boundary value lands on the
        target's boundary node exactly.
        """
        src = _make_state_block((5, 5, 3))
        src.patches.append(InviscidPatch(i=0, j=(1, 3), k=(0, -1)))
        tgt = _make_state_block((5, 9, 3))
        tgt.patches.append(InviscidPatch(i=0, j=(2, 6), k=(0, -1)))
        arrays = self._arrays(src.shape)
        arrays[1] = arrays[1] * (1.0 + 0.1 * np.arange(5)[None, :, None])

        crit = list(
            zip(block_util.critical_indices(src), block_util.critical_indices(tgt))
        )
        block_util.interp_from_arrays(tgt, arrays, crit=crit)

        np.testing.assert_allclose(tgt.T[:, (2, 6), :], arrays[1][:, (1, 3), :], 1e-5)

    def test_the_block_count_must_match(self):
        grid = Grid([_make_state_block((4, 4, 4)), _make_state_block((4, 4, 4))])

        with pytest.raises(ValueError, match="1 block"):
            grid.interp_from_arrays([self._arrays((4, 4, 4))])

    def test_the_datum_of_the_target_is_irrelevant(self):
        """Arrays carry no datum, so there is nothing to reinterpret.

        Block-to-block, this is the case that used to turn 400 K into 1000 K.
        """
        shifted = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72).change_datum(
            P_dtm=3e5, T_dtm=900.0
        )
        tgt = _make_state_block((4, 4, 4))
        tgt.set_fluid(shifted)

        Grid([tgt]).interp_from_arrays([self._arrays((4, 4, 4), T=400.0)])

        np.testing.assert_allclose(tgt.T, 400.0, rtol=1e-4)


class TestResampleMatchedInterface:
    """Blocks joined face to face must still meet node for node once resampled.

    Two blocks, A then B in ``i``, share a whole ``k``-running face. A's other
    ``i`` face is split at ``k = 3`` by two patches, as an O block's outer face
    is split where it meets the blocks round it, so A's ``k`` direction has a
    critical index there that B's has not. Each block allocates its ``k`` cells
    by its own critical indices, so unless the index is carried across the
    interface, wherever a segment's share of cells is not whole A places the
    shared face's nodes differently from B. With ``flip``, B's ``k`` runs the
    other way, so the index must land at B's ``k = 5``.
    """

    @staticmethod
    def _pair(flip):
        shape = (5, 3, 9)
        blocks = []
        for x0 in (0.0, 1.0):
            block = _make_state_block(shape)
            block.set_x(block.x + x0)
            blocks.append(block)
        a, b = blocks
        if flip:
            b.set_t(b.t[:, :, ::-1].copy())
        a.patches.append(InviscidPatch(i=0, j=(0, -1), k=(0, 3)))
        a.patches.append(InviscidPatch(i=0, j=(0, -1), k=(3, -1)))
        a.patches.append(PeriodicPatch(i=-1, j=(0, -1), k=(0, -1)))
        b.patches.append(PeriodicPatch(i=0, j=(0, -1), k=(0, -1)))
        return Grid([a, b])

    @pytest.mark.parametrize("flip", [False, True])
    @pytest.mark.parametrize("factor", [2.0, 0.5, 1.5])
    def test_shared_face_nodes_coincide(self, factor, flip):
        a, b = self._pair(flip).resample(factor)

        t_b = b.t[0][:, ::-1] if flip else b.t[0]
        assert a.shape[1:] == b.shape[1:]
        np.testing.assert_allclose(a.t[-1], t_b, atol=1e-6)


def _geometric(n, ER=1.2):
    """Node positions 0 to 1 whose spacing grows by ER from cell to cell."""
    x = (ER ** np.arange(n) - 1.0) / (ER - 1.0)
    return x / x[-1]


class TestResampleStretching:
    """Resampled coordinates follow the stretching of the old grid smoothly.

    Each coordinate is stretched along its own index direction by expansion
    ratio ER. Sampling that mapping at evenly spaced fractional indices should
    give a spacing that grows by ER**(1/factor) from cell to cell, with no
    step at the old nodes. Linear interpolation instead splits each old cell
    evenly, so at factor 2 neighbouring cells alternate ratios of 1 and ER.
    """

    ER = 1.2

    def _block(self):
        shape = (9, 9, 9)
        block = _make_state_block(shape)
        g = _geometric(9, self.ER)
        ones = np.ones(shape)
        block.set_x(g.reshape(-1, 1, 1) * ones)
        block.set_r(1.0 + 0.5 * g.reshape(1, -1, 1) * ones)
        block.set_t(0.1 * g.reshape(1, 1, -1) * ones)
        return block

    @pytest.mark.parametrize("factor", [2.0, 1.5, 1.25])
    @pytest.mark.parametrize("dim, name", [(0, "x"), (1, "r"), (2, "t")])
    def test_spacing_ratio_is_smooth(self, dim, name, factor):
        (block,) = Grid([self._block()]).resample(factor)

        coord = np.moveaxis(np.asarray(getattr(block, name), dtype=float), dim, -1)
        ds = np.diff(coord, axis=-1)
        ratio = ds[..., 1:] / ds[..., :-1]
        np.testing.assert_allclose(ratio, self.ER ** (1.0 / factor), rtol=0.01)

    def test_old_nodes_are_kept_exactly(self):
        old = self._block()
        (new,) = Grid([old]).resample(2.0)

        np.testing.assert_array_equal(new.xrt[::2, ::2, ::2], old.xrt)


class TestResamplePermutedInterface:
    """A matched interface with its axes permuted still meets once resampled.

    B continues A across A's ``i = -1`` face, with B's ``j`` and ``k`` swapped
    relative to A's. On the face each coordinate blends two distributions
    stretched opposite ways, weighted by position in the other direction. A
    monotone cubic is unchanged by shifting or scaling its data, so a face
    that is a sum or a product of one-direction functions resamples the same
    whichever direction goes first; a blend like this does not, so cubics
    taken one direction after the other would leave the two sides apart.
    The Gordon-Hall blend treats the directions alike, so they agree.
    """

    @staticmethod
    def _pair():
        nj, nk = 5, 9
        J, K = np.meshgrid(_geometric(nj, 1.3), _geometric(nk, 1.2), indexing="ij")
        k_up, k_down = _geometric(nk, 2.0)[None], _geometric(nk, 0.5)[None]
        j_up, j_down = _geometric(nj, 2.0)[:, None], _geometric(nj, 0.5)[:, None]
        r_face = 1.0 + 0.5 * (J * k_up + (1.0 - J) * k_down)
        t_face = 0.05 * (K * j_up + (1.0 - K) * j_down)

        shape_a, shape_b = (5, nj, nk), (5, nk, nj)
        a, b = _make_state_block(shape_a), _make_state_block(shape_b)
        xa = np.linspace(0.0, 1.0, 5).reshape(-1, 1, 1)
        a.set_x(xa * np.ones(shape_a))
        a.set_r(r_face[None] * np.ones(shape_a))
        a.set_t(t_face[None] * np.ones(shape_a))
        b.set_x((1.0 + xa) * np.ones(shape_b))
        b.set_r(r_face.T[None] * np.ones(shape_b))
        b.set_t(t_face.T[None] * np.ones(shape_b))
        a.patches.append(PeriodicPatch(i=-1, j=(0, -1), k=(0, -1)))
        b.patches.append(PeriodicPatch(i=0, j=(0, -1), k=(0, -1)))
        return Grid([a, b])

    @pytest.mark.parametrize("factor", [2.0, 1.5, 0.75])
    def test_shared_face_nodes_coincide(self, factor):
        a, b = self._pair().resample(factor)

        for name in ("r", "t"):
            face_a = np.asarray(getattr(a, name))[-1]
            face_b = np.asarray(getattr(b, name))[0].T
            np.testing.assert_allclose(face_a, face_b, atol=1e-6)


class TestResamplePartialInterface:
    """A block meeting only part of another's face still meets it once resampled.

    A's ``i = -1`` face is split in ``k`` into two patches, and B continues
    only the lower one, as the blocks round an O block each meet part of its
    outer face. Along A's face the line runs on past the end of the patch;
    along B's it ends there. A cubic through the node at the patch end must
    not use what lies beyond it, or the two sides' curves differ beside it.
    """

    @staticmethod
    def _pair():
        nk, k_cut = 13, 6
        t_line = 0.1 * _geometric(nk, 1.4) ** 2
        shape_a, shape_b = (5, 3, nk), (5, 3, k_cut + 1)
        a, b = _make_state_block(shape_a), _make_state_block(shape_b)
        xa = np.linspace(0.0, 1.0, 5).reshape(-1, 1, 1)
        a.set_x(xa * np.ones(shape_a))
        a.set_t(t_line[None, None] * np.ones(shape_a))
        b.set_x((1.0 + xa) * np.ones(shape_b))
        b.set_t(t_line[None, None, : k_cut + 1] * np.ones(shape_b))
        a.patches.append(PeriodicPatch(i=-1, j=(0, -1), k=(0, k_cut)))
        a.patches.append(InviscidPatch(i=-1, j=(0, -1), k=(k_cut, -1)))
        b.patches.append(PeriodicPatch(i=0, j=(0, -1), k=(0, -1)))
        return Grid([a, b])

    @pytest.mark.parametrize("factor", [2.0, 1.5])
    def test_shared_face_nodes_coincide(self, factor):
        a, b = self._pair().resample(factor)

        nk_b = b.shape[2]
        np.testing.assert_allclose(
            np.asarray(a.t)[-1, :, :nk_b], np.asarray(b.t)[0], atol=1e-7
        )


class TestResampleMult:
    """With ``mult``, a multi-block grid stays multigrid-ready at any factor.

    Two blocks joined face to face, every segment between their critical
    indices a multiple of eight cells, as an OH-passage mesh's are. Resampled
    by a factor that does not divide eight, each segment is still a multiple
    of eight, so each block keeps its three multigrid levels, and the shared
    face still meets node for node.
    """

    @staticmethod
    def _pair():
        shape = (17, 9, 25)
        blocks = []
        for x0 in (0.0, 1.0):
            block = _make_state_block(shape)
            block.set_x(block.x + x0)
            blocks.append(block)
        a, b = blocks
        a.patches.append(InviscidPatch(i=0, j=(0, -1), k=(0, 8)))
        a.patches.append(InviscidPatch(i=0, j=(0, -1), k=(8, -1)))
        a.patches.append(PeriodicPatch(i=-1, j=(0, -1), k=(0, -1)))
        b.patches.append(PeriodicPatch(i=0, j=(0, -1), k=(0, -1)))
        return Grid([a, b])

    @pytest.mark.parametrize("factor", [1.3, 0.7, 1.6, 0.4])
    def test_segments_stay_multiples_of_eight(self, factor):
        grid = self._pair().resample(factor, mult=8)

        for block in grid:
            for d in range(3):
                crit = {0, block.shape[d] - 1} | {
                    int(i) for patch in block.patches for i in patch.ijk_lim_abs[d]
                }
                assert all(span % 8 == 0 for span in np.diff(sorted(crit)))
            # Every cell count a multiple of 2**3, as 3 multigrid levels need
            assert all((n - 1) % 8 == 0 for n in block.shape)

        a, b = grid
        np.testing.assert_allclose(a.t[-1], b.t[0], atol=1e-6)

    def test_without_mult_the_counts_follow_the_factor(self):
        a, _ = self._pair().resample(1.3)

        assert a.shape == (22, 11, 32)


class TestResampleMixingPlane:
    """The two sides of a mixing plane keep the same spanwise nodes.

    A mixing plane matches its sides span for span, though not pitchwise. A's
    span is cut at ``j = 12`` by a patch over its top, as a row with a tip
    gap's is at the top of the blade, and B's is not. Unless the cut is
    carried across the plane, each side shares its spanwise nodes out over
    different segments, and they part.
    """

    @staticmethod
    def _pair():
        nj = 17
        r = 0.5 + _geometric(nj, 1.15)
        blocks = []
        for x_lim, nk in (((0.0, 1.0), 9), ((1.0, 2.0), 13)):
            block = Block(shape=(5, nj, nk))
            x = np.linspace(*x_lim, 5)
            t = np.linspace(0.0, 2 * np.pi, nk)
            xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
            block.set_x(xv)
            block.set_r(rv)
            block.set_t(tv)
            blocks.append(block)
        a, b = blocks
        a.patches.append(InviscidPatch(i=(0, -1), j=(12, -1), k=0))
        a.patches.append(MixingPatch(i=-1))
        b.patches.append(MixingPatch(i=0))
        return Grid([a, b])

    @pytest.mark.parametrize("factor, mult", [(1.3, 1), (0.5, 8), (1.6, 8)])
    def test_span_nodes_meet_across_the_plane(self, factor, mult):
        a, b = self._pair().resample(factor, mult=mult)

        assert a.shape[1] == b.shape[1]
        np.testing.assert_allclose(a.r[-1, :, 0], b.r[0, :, 0], atol=1e-6)
