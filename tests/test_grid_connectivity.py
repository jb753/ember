"""Tests for GridConnectivity (ember.grid).

Module tested: ember.grid

Test cases:
- test_grid_connectivity_instantiation: GridConnectivity can be created
- test_grid_connectivity_property_access: Accessing connectivity through manager
- test_periodic_property_empty_grid: Pair method with empty grid
- test_periodic_property_no_periodic_patches: Pair method with blocks that have no periodic patches
- test_single_periodic_connection: Connectivity with one pair of matching periodic patches
- test_multiple_periodic_connections_same_blocks: Connectivity with multiple periodic patches on same blocks
- test_three_block_periodic_connectivity: Connectivity across three blocks
- test_non_matching_periodic_patches: Non-matching periodic patches raise ValueError
- test_single_periodic_patch_no_connection: Single periodic patch has no connections
- test_pairing_is_cached: Pair method caches; clear() invalidates
- test_clear_reflects_grid_changes: Pair method reflects changes after clear()
- test_connectivity_not_pickled: EMB round-trip drops cache and re-pairs lazily
- test_empty_grid_connectivity: Connectivity with completely empty grid
- test_grid_with_non_periodic_patches_only: Connectivity with grid containing only non-periodic patches
- test_grid_connectivity_instantiation_with_patch_class: GridConnectivity can be instantiated with patch class
- test_repeated_access_is_cached: Repeated access returns cached instance until clear()
- test_connectivity_manager_pair_method: GridConnectivityManager.pair() method
"""

import numpy as np
import pytest

import ember.block
import ember.fluid
from ember.grid import Grid, GridConnectivity
from ember.patch import PeriodicPatch


class TestGridConnectivityBasics:
    """Test basic GridConnectivity functionality."""

    def setup_method(self):
        """Set up test grid with multiple blocks."""
        # Create two blocks with periodic patches that should connect
        self.block1 = ember.block.Block(shape=(5, 6, 7))
        self.block2 = ember.block.Block(shape=(5, 6, 7))

        # Add fluid to blocks (required for some operations)
        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        self.block1.set_fluid(fluid)
        self.block2.set_fluid(fluid)

        # Set identical coordinates for both blocks to enable matching
        x = np.linspace(0, 1, 5)
        r = np.linspace(1, 2, 6)
        t = np.linspace(0, np.pi, 7)
        xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
        xrt = np.stack([xv, rv, tv], axis=-1)

        self.block1.set_x(xrt[..., 0])
        self.block1.set_r(xrt[..., 1])
        self.block1.set_t(xrt[..., 2])
        self.block2.set_x(xrt[..., 0])
        self.block2.set_r(xrt[..., 1])
        self.block2.set_t(xrt[..., 2])

    def test_grid_connectivity_instantiation(self):
        """Test that GridConnectivity can be created."""
        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic
        assert isinstance(connectivity, GridConnectivity)

    def test_grid_connectivity_property_access(self):
        """Test accessing connectivity through manager."""
        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic
        assert isinstance(connectivity, GridConnectivity)

    def test_periodic_property_empty_grid(self):
        """Test pair method with empty grid."""
        empty_grid = Grid([])
        connectivity = empty_grid.connectivity.periodic
        assert connectivity.pair() == {}

    def test_periodic_property_no_periodic_patches(self):
        """Test pair method with blocks that have no periodic patches."""
        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic
        assert connectivity.pair() == {}


class TestPeriodicConnectivity:
    """Test periodic patch connectivity detection."""

    def setup_method(self):
        """Set up test blocks with periodic patches."""
        self.block1 = ember.block.Block(shape=(5, 6, 8))
        self.block2 = ember.block.Block(shape=(5, 6, 8))

        # Set fluid
        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        self.block1.set_fluid(fluid)
        self.block2.set_fluid(fluid)

        # Set identical coordinates to enable patch matching
        x = np.linspace(0, 1, 5)
        r = np.linspace(1, 2, 6)
        t = np.linspace(0, 2 * np.pi, 8)
        xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
        xrt = np.stack([xv, rv, tv], axis=-1)

        self.block1.set_x(xrt[..., 0])
        self.block1.set_r(xrt[..., 1])
        self.block1.set_t(xrt[..., 2])
        self.block2.set_x(xrt[..., 0])
        self.block2.set_r(xrt[..., 1])
        self.block2.set_t(xrt[..., 2])

    def test_single_periodic_connection(self):
        """Test connectivity with one pair of matching periodic patches."""
        # Add matching periodic patches to both blocks
        patch1 = PeriodicPatch(i=0, j=(1, 4), k=(2, 6), label="patch1")
        patch2 = PeriodicPatch(i=0, j=(1, 4), k=(2, 6), label="patch2")  # Identical

        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)

        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic

        matches = connectivity.pair()
        assert len(matches) == 2  # Both directions should be in dict

        # Check forward direction: (0,0) -> (1,0)
        assert (0, 0) in matches
        matching_patch, transform = matches[(0, 0)]
        assert matching_patch == (1, 0)
        assert transform is not None

        # Check reverse direction: (1,0) -> (0,0)
        assert (1, 0) in matches
        matching_patch_rev, reverse_transform = matches[(1, 0)]
        assert matching_patch_rev == (0, 0)
        assert reverse_transform is not None

    def test_multiple_periodic_connections_same_blocks(self):
        """Test connectivity with multiple periodic patches on same blocks."""
        # Add multiple matching periodic patch pairs
        patch1a = PeriodicPatch(i=0, j=(1, 3), k=(2, 4), label="patch1a")
        patch1b = PeriodicPatch(i=-1, j=(1, 3), k=(2, 4), label="patch1b")

        patch2a = PeriodicPatch(
            i=0, j=(1, 3), k=(2, 4), label="patch2a"
        )  # Matches patch1a
        patch2b = PeriodicPatch(
            i=-1, j=(1, 3), k=(2, 4), label="patch2b"
        )  # Matches patch1b

        self.block1.patches.append(patch1a)
        self.block1.patches.append(patch1b)
        self.block2.patches.append(patch2a)
        self.block2.patches.append(patch2b)

        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic

        matches = connectivity.pair()
        assert len(matches) == 4  # 2 pairs × 2 directions each

        # Check that all expected patch pairs are present
        expected_keys = {(0, 0), (0, 1), (1, 0), (1, 1)}
        assert set(matches.keys()) == expected_keys

        # Verify bidirectional connectivity
        # patch1a (0,0) <-> patch2a (1,0)
        assert matches[(0, 0)][0] == (1, 0)
        assert matches[(1, 0)][0] == (0, 0)

        # patch1b (0,1) <-> patch2b (1,1)
        assert matches[(0, 1)][0] == (1, 1)
        assert matches[(1, 1)][0] == (0, 1)

        # Check transforms are present
        for key in matches:
            _, transform = matches[key]
            assert transform is not None

    def test_three_block_periodic_connectivity(self):
        """Test connectivity across three blocks."""
        block3 = ember.block.Block(shape=(5, 6, 8))
        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block3.set_fluid(fluid)

        # Set same coordinates
        x = np.linspace(0, 1, 5)
        r = np.linspace(1, 2, 6)
        t = np.linspace(0, 2 * np.pi, 8)
        xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
        xrt = np.stack([xv, rv, tv], axis=-1)
        block3.set_x(xrt[..., 0])
        block3.set_r(xrt[..., 1])
        block3.set_t(xrt[..., 2])

        # Add matching patches to all three blocks
        patch1 = PeriodicPatch(i=0, j=(2, 4), k=(3, 5), label="p1")
        patch2 = PeriodicPatch(i=0, j=(2, 4), k=(3, 5), label="p2")
        patch3 = PeriodicPatch(i=0, j=(2, 4), k=(3, 5), label="p3")

        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)
        block3.patches.append(patch3)

        grid = Grid([self.block1, self.block2, block3])
        connectivity = grid.connectivity.periodic

        # With 3 identical patches, one will be left unpaired and should raise an error
        with pytest.raises(ValueError, match="Unmatched:"):
            _ = connectivity.pair()

    def test_non_matching_periodic_patches(self):
        """Test that non-matching periodic patches raise ValueError."""
        # Add non-matching periodic patches
        patch1 = PeriodicPatch(i=0, j=(1, 3), k=(2, 4), label="patch1")
        patch2 = PeriodicPatch(
            i=0, j=(2, 4), k=(3, 5), label="patch2"
        )  # Different position

        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)

        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic

        # Should raise error for unmatched patches
        with pytest.raises(ValueError, match="Unmatched:"):
            _ = connectivity.pair()

    def test_single_periodic_patch_no_connection(self):
        """Test that single periodic patch has no connections."""
        patch1 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="lonely_patch")
        self.block1.patches.append(patch1)

        grid = Grid([self.block1])
        connectivity = grid.connectivity.periodic

        pairs = connectivity.pair()
        assert len(pairs) == 0


class TestGridConnectivityUpdate:
    """Test update functionality of GridConnectivity."""

    def setup_method(self):
        """Set up test blocks."""
        self.block1 = ember.block.Block(shape=(5, 6, 8))
        self.block2 = ember.block.Block(shape=(5, 6, 8))

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        self.block1.set_fluid(fluid)
        self.block2.set_fluid(fluid)

        # Set coordinates
        x = np.linspace(0, 1, 5)
        r = np.linspace(1, 2, 6)
        t = np.linspace(0, 2 * np.pi, 8)
        xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
        xrt = np.stack([xv, rv, tv], axis=-1)

        self.block1.set_x(xrt[..., 0])
        self.block1.set_r(xrt[..., 1])
        self.block1.set_t(xrt[..., 2])
        self.block2.set_x(xrt[..., 0])
        self.block2.set_r(xrt[..., 1])
        self.block2.set_t(xrt[..., 2])

    def test_pairing_is_cached(self):
        """pair() is cached; topology changes are only seen after clear()."""
        # Initial setup with no patches
        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic

        # First call should return empty (and is cached)
        assert len(connectivity.pair()) == 0

        # Add patches after first access
        patch1 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="p1")
        patch2 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="p2")
        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)

        # Cached empty result is retained until explicitly invalidated
        assert len(connectivity.pair()) == 0

        # After clearing the cache the new connectivity is detected
        grid.connectivity.clear()
        assert len(grid.connectivity.periodic.pair()) == 2  # Both directions

    def test_clear_reflects_grid_changes(self):
        """pair() reflects removed patches after the cache is cleared."""
        # Start with matching patches
        patch1 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="p1")
        patch2 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="p2")
        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)

        grid = Grid([self.block1, self.block2])
        connectivity = grid.connectivity.periodic

        # Should have one connection (both directions)
        assert len(connectivity.pair()) == 2

        # Remove patches
        self.block1.patches.clear()
        self.block2.patches.clear()

        # Cached result retained until invalidated, then reflects the change
        assert len(connectivity.pair()) == 2
        grid.connectivity.clear()
        assert len(grid.connectivity.periodic.pair()) == 0

    def test_connectivity_not_pickled(self, tmp_path):
        """EMB round-trip drops the cached manager and re-pairs lazily."""
        patch1 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="p1")
        patch2 = PeriodicPatch(i=0, j=(1, 4), k=(2, 5), label="p2")
        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)

        grid = Grid([self.block1, self.block2])
        # Populate the cache before writing
        assert len(grid.connectivity.periodic.pair()) == 2
        assert grid._connectivity is not None

        emb = tmp_path / "roundtrip.emb"
        grid.write_emb(str(emb))

        reloaded = Grid.read_emb(str(emb))
        # Cache is not carried through the pickle
        assert reloaded._connectivity is None
        # ...and rebuilds cleanly on access
        assert len(reloaded.connectivity.periodic.pair()) == 2


class TestGridConnectivityEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_grid_connectivity(self):
        """Test connectivity with completely empty grid."""
        empty_grid = Grid([])
        connectivity = empty_grid.connectivity.periodic

        assert len(connectivity.pair()) == 0

    def test_grid_with_non_periodic_patches_only(self):
        """Test connectivity with grid containing only non-periodic patches."""
        block = ember.block.Block(shape=(5, 5, 5))
        block.set_fluid(
            ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        )

        # Add non-periodic patches (use non-revolution types since block has no xrt)
        from ember.patch import CoolingPatch, InviscidPatch, PeriodicPatch

        block.patches.append(CoolingPatch(i=0, j=(1, 3), k=(1, 3)))
        block.patches.append(InviscidPatch(i=-1, j=(1, 3), k=(1, 3)))
        block.patches.append(PeriodicPatch(i=(1, 3), j=0, k=(1, 3)))

        grid = Grid([block])
        connectivity = grid.connectivity.periodic

        # Should have no periodic connections
        assert len(connectivity.pair()) == 0


class TestGridConnectivityIntegration:
    """Test integration with Grid class."""

    def test_grid_connectivity_instantiation_with_patch_class(self):
        """Test that GridConnectivity can be instantiated with patch class."""
        grid = Grid([])
        connectivity = grid.connectivity.periodic
        assert isinstance(connectivity, GridConnectivity)
        assert connectivity.patch_class == PeriodicPatch

    def test_repeated_access_is_cached(self):
        """Repeated access returns the same cached GridConnectivity instance."""
        grid = Grid([])

        connectivity1 = grid.connectivity.periodic
        connectivity2 = grid.connectivity.periodic

        # Cached: same instance each time, until clear()
        assert connectivity1 is connectivity2
        assert isinstance(connectivity1, GridConnectivity)

        grid.connectivity.clear()
        assert grid.connectivity.periodic is not connectivity1

    def test_connectivity_manager_pair_method(self):
        """Test GridConnectivityManager.pair() method."""
        # Create blocks with periodic patches
        block1 = ember.block.Block(shape=(5, 5, 5))
        block2 = ember.block.Block(shape=(5, 5, 5))

        fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
        block1.set_fluid(fluid)
        block2.set_fluid(fluid)

        # Set identical coordinates
        x = np.linspace(0, 1, 5)
        r = np.linspace(1, 2, 5)
        t = np.linspace(0, np.pi, 5)
        xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
        xrt = np.stack([xv, rv, tv], axis=-1)

        block1.set_x(xrt[..., 0])
        block1.set_r(xrt[..., 1])
        block1.set_t(xrt[..., 2])
        block2.set_x(xrt[..., 0])
        block2.set_r(xrt[..., 1])
        block2.set_t(xrt[..., 2])

        patch1 = PeriodicPatch(i=0, j=(1, 3), k=(1, 3), label="p1")
        patch2 = PeriodicPatch(i=0, j=(1, 3), k=(1, 3), label="p2")
        block1.patches.append(patch1)
        block2.patches.append(patch2)

        grid = Grid([block1, block2])

        # Test manager's pair method
        all_matches = grid.connectivity.pair()
        periodic_matches = grid.connectivity.periodic.pair()

        # Should be the same since we only have periodic patches
        assert all_matches == periodic_matches
        assert len(all_matches) == 2


class TestGridMixingConnectivity:
    """Test mixing patch connectivity functionality."""

    def setup_method(self):
        """Set up a two-block grid, butted end to end at a mixing plane."""

        # Different k-sizes: the two sides of a plane may differ in pitchwise
        # resolution and blade count, but not spanwise.
        self.block1 = ember.block.Block(shape=(5, 8, 12))
        self.block2 = ember.block.Block(shape=(5, 8, 16))

        r = np.linspace(0.5, 1.5, 8)
        for block, x_lim, npitch in (
            (self.block1, (0.0, 1.0), 12),
            (self.block2, (1.0, 2.0), 16),
        ):
            x = np.linspace(*x_lim, 5)
            t = np.linspace(0.0, 2 * np.pi, npitch)
            xv, rv, tv = np.meshgrid(x, r, t, indexing="ij")
            block.set_x(xv)
            block.set_r(rv)
            block.set_t(tv)

        # Create grid
        self.grid = Grid()
        self.block1.set_label("block1")
        self.block2.set_label("block2")
        self.grid.append(self.block1)
        self.grid.append(self.block2)

    def _add_plane(self):
        """Put the two sides of one mixing plane on the shared block face."""
        from ember.patch import MixingPatch

        patch1 = MixingPatch(i=-1)
        patch2 = MixingPatch(i=0)
        self.block1.patches.append(patch1)
        self.block2.patches.append(patch2)
        return patch1, patch2

    def test_mixing_connectivity_manager_property(self):
        """Test that mixing connectivity manager is accessible."""
        assert hasattr(self.grid.connectivity, "mixing")
        mixing_manager = self.grid.connectivity.mixing
        assert mixing_manager is not None

        # Should be a GridConnectivity instance
        from ember.grid import GridConnectivity

        assert isinstance(mixing_manager, GridConnectivity)

    def test_combined_connectivity_pairing(self):
        """Test that grid.connectivity.pair() includes mixing patches."""
        self._add_plane()

        all_pairs = self.grid.connectivity.pair()

        assert len(all_pairs) == 2
        assert all_pairs[(0, 0)][0] == (1, 0)
        assert all_pairs[(1, 0)][0] == (0, 0)

    def test_sides_of_very_different_pitchwise_counts_pair(self):
        """The span fractions of a side with over a thousand pitchwise nodes
        are as exact as the other's, so the two sides still match."""
        r = 0.94 + 0.12 * np.linspace(0.0, 1.0, 81) ** 2
        grid = Grid()
        for x_lim, npitch, Nb in (((0.0, 0.13), 1193, 2), ((0.13, 0.3), 65, 73)):
            block = ember.block.Block(shape=(3, 81, npitch))
            block.set_Nb(Nb)
            xv, rv, tv = np.meshgrid(
                np.linspace(*x_lim, 3),
                r,
                np.linspace(0.0, 2 * np.pi / Nb, npitch),
                indexing="ij",
            )
            block.set_x(xv)
            block.set_r(rv)
            block.set_t(tv)
            grid.append(block)
        self.block1, self.block2 = grid
        patch1, patch2 = self._add_plane()

        assert len(grid.connectivity.mixing.pair()) == 2
        np.testing.assert_allclose(patch1.spf, patch2.spf, rtol=0, atol=1e-6)

    def test_mixing_connectivity_with_no_patches(self):
        """Test mixing connectivity when no mixing patches exist."""
        # Don't add any mixing patches
        pairs = self.grid.connectivity.mixing.pair()

        # Should return empty dictionary
        assert pairs == {}

    def test_mixing_connectivity_single_patch(self):
        """Test mixing connectivity with only one mixing patch."""
        from ember.patch import MixingPatch

        # Add only one mixing patch
        self.block1.patches.append(MixingPatch(i=-1))

        # Should return empty dictionary (no pairs possible)
        pairs = self.grid.connectivity.mixing.pair()
        assert pairs == {}

    def test_mixing_separate_from_periodic(self):
        """Test that mixing and periodic patches are handled separately."""
        self._add_plane()

        # A periodic seam within the upstream block, on its two pitchwise faces.
        self.block1.patches.extend(
            [
                PeriodicPatch(k=0, i=(1, 4), j=(2, 6)),
                PeriodicPatch(k=-1, i=(1, 4), j=(2, 6)),
            ]
        )

        # Get separate connectivity
        mixing_pairs = self.grid.connectivity.mixing.pair()
        periodic_pairs = self.grid.connectivity.periodic.pair()

        # Should have pairs for both types
        assert len(mixing_pairs) == 2  # Mixing patches paired
        assert len(periodic_pairs) == 2  # Periodic patches paired

        # Combined should have all pairs
        all_pairs = self.grid.connectivity.pair()
        assert len(all_pairs) == 4  # Both mixing and periodic pairs


def _cusp_block(Nb=40):
    """One passage, its k faces a pitch apart, joined periodically up to the
    trailing edge at i = 2 and by a cusp from there to the outlet."""
    from ember import util
    from ember.patch import CuspPatch

    shape = (5, 4, 5)
    pitch = 2 * np.pi / Nb
    xrt = util.linmesh3([0.0, 0.1], [1.0, 1.1], [-pitch / 2, pitch / 2], shape)
    block = ember.block.Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_Nb(Nb)
    block.patches.extend(
        [
            PeriodicPatch(k=0, i=(0, 2)),
            PeriodicPatch(k=-1, i=(0, 2)),
            CuspPatch(k=0, i=(2, -1)),
            CuspPatch(k=-1, i=(2, -1)),
        ]
    )
    return block


def test_manager_pair_includes_every_kind():
    """grid.connectivity.pair() is the union of every kind, cusps included."""
    grid = Grid([_cusp_block()])
    conn = grid.connectivity
    cusp = conn.cusp.pair()
    periodic = conn.periodic.pair()
    assert len(cusp) == 2 and len(periodic) == 2

    combined = conn.pair()
    assert combined == {**periodic, **cusp}


def _cusp_only_block(t0, t1, k_faces=(0, -1), Nb=40):
    """Block spanning theta t0..t1, with cusps on the given k faces."""
    from ember import util
    from ember.patch import CuspPatch

    shape = (5, 4, 5)
    xrt = util.linmesh3([0.0, 0.1], [1.0, 1.1], [t0, t1], shape)
    block = ember.block.Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_Nb(Nb)
    block.patches.extend([CuspPatch(k=k, i=(2, -1)) for k in k_faces])
    return block


class TestCuspSameBlock:
    """A cusp joins a block's own two k faces, never two blocks."""

    pitch = 2 * np.pi / 40

    def test_cusps_on_two_blocks_do_not_pair(self):
        # Coincident in (x, r), which is all cusp matching compares
        grid = Grid(
            [
                _cusp_only_block(-self.pitch / 2, 0.0, k_faces=(-1,)),
                _cusp_only_block(0.0, self.pitch / 2, k_faces=(0,)),
            ]
        )
        with pytest.raises(ValueError, match="Unmatched"):
            grid.connectivity.cusp.pair()

    def test_split_passage_pairs_within_each_block(self):
        # Every cusp face coincides in (x, r) with every other one here
        grid = Grid(
            [
                _cusp_only_block(-self.pitch / 2, 0.0),
                _cusp_only_block(0.0, self.pitch / 2),
            ]
        )
        pairs = grid.connectivity.cusp.pair()
        assert len(pairs) == 4
        for (bid, _), ((other_bid, _), _) in pairs.items():
            assert other_bid == bid

    @pytest.mark.parametrize("k_faces", [(0,), (-1,)])
    def test_one_sided_cusp_refused_by_kernel_limits(self, k_faces):
        block = _cusp_only_block(0.0, self.pitch, k_faces=k_faces)
        with pytest.raises(ValueError, match="same block"):
            _ = block.i_cusp
        with pytest.raises(ValueError, match="same block"):
            _ = block.j_cusp

    def test_cusp_pair_gives_kernel_limits(self):
        block = _cusp_only_block(0.0, self.pitch)
        assert block.i_cusp == (3, 5)
        assert block.j_cusp == (1, 4)
