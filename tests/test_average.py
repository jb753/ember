"""Test module for ember.average area-weighted averaging and integration functions.

Tests area-weighted averaging and integration functionality for flow analysis.

Test cases:
- test_block_2d: 2D cut from 3D block with flow through the cut plane
- test_node_to_face: Node to face distribution for averaging
- test_integrate_scalar_uniform_field: Scalar integration of uniform fields
- test_integrate_scalar_linear_field: Scalar integration of linear fields
- test_area_average: Area-weighted averaging calculations
- test_mass_average_uniform_field: Mass-weighted averaging of uniform fields
- test_mass_average_linear_field: Mass-weighted averaging of linear fields
- test_mass_average_vs_area_average_uniform_flow: Comparison of mass vs area averaging for uniform flow
- test_mass_average_varying_flow: Mass-weighted averaging with varying flow
- test_mass_average_zero_net_mass_flux: Mass averaging with zero net mass flux
- test_partial_integration: Partial integration over subdomains
- test_invalid_axes: Error handling for invalid integration axes
- test_integrate_scalar_triangulated: Scalar integration on triangulated meshes
- test_total_area: Total area calculations
- test_total_area_triangulated: Total area calculations for triangulated meshes
- test_mix_out_structured: Mixing plane calculations on structured grids
- test_mix_out_triangulated_vs_structured: Comparison of triangulated vs structured mixing calculations
- test_mix_super: Supersonic mixing plane calculations
- test_mix_radial: Radial mixing calculations
- test_mix_out_conserves_flows_through_an_oblique_cut: Non-uniform flow through cuts facing any way
- test_mix_out_k_axis_flip_invariance: Verify mixing is invariant to k-axis flip
- test_mix_out_k_axis_flip_invariance_negative_vt: Verify k-axis flip invariance with negative Vt
- test_mix_out_flip_invariance_beats_atol: Verify mix_out reproducibility beats its own atol
- test_streamtube_uniform_flow: The central stream tube of a uniform flow carries its share
- test_streamtube_sheared_flow: A stream tube carries hi - lo of a spanwise-varying flow
- test_streamtube_within_one_strip: Both ends of a stream tube in the same strip
- test_streamtube_whole_cut: The stream tube from zero to one is the cut itself
- test_streamtube_axis_one: A stream tube along axis 1 agrees with axis 0 on the transpose
- test_streamtube_backflow: Backflow at the hub does not stop the stream tube being found
- test_streamtube_invalid_arguments: Fractions out of order or range are refused
- test_streamtube_structured_2d_only: Triangulated and 3D blocks are refused
- test_streamtube_end_on_a_node: An end within round-off of a node leaves no sliver strip
- test_average_stacked_fields: Fields stacked on trailing axes average as they do one by one
- test_mix_out_refuses_cut_not_of_revolution: Faces with theta area are refused, even cancelling
- test_mix_out_accepts_surface_of_revolution: Leaning grid lines and float32 noise are accepted
- test_mix_out_axes_matches_slices: Strips mixed out together match each mixed out alone
- test_mix_out_axes_area_ratio_matches_slices: The area change is taken per strip, on its own branch
- test_mix_out_axes_choked_strip_raises: A choked strip raises, naming it
- test_mix_out_axes_whole_cut: Mixing over both axes is the default whole-cut mix-out
- test_mix_out_axes_unstructured_refused: An unstructured cut has no strips
- test_flux_face_of_uniform_cut_is_its_state: Face flux of a uniform cut is the flux of its state
- test_face_mass_flow_is_flux_mass_column: The cheap mass flow is the flux tensor's mass column
- test_flux_face_refuses_3d: A 3D block is not a cut
- test_mass_average_wrong_shape: Nodal data not matching the block is refused
- test_mix_out_area_ratio_nonpositive_raises: A zero or negative area ratio is refused
- test_mix_out_nan_input_raises: NaN flow is reported, not returned as converged
- test_mix_out_realistic: Wakes and boundary layers, perfect and real gas, over Ma and pitch angle
- test_mix_out_realistic_hard: Deep wakes, high yaw, very low and very high Mach
- test_mix_out_branch_matches_analytic_root: The perfect-gas branch picked is the one the rule names
- test_mix_out_shear_layer_branch: Strong shear mixes out supersonic only where entropy allows
- test_mix_out_branch_independent_of_clustering: Packing nodes into the boundary layers keeps the branch
- test_mix_out_choked_raises: A near-sonic cut with no mixed-out state says it is choked
- test_mix_out_area_ratio_supersonic: Isentropic area change stays on the supersonic branch
"""

import functools

import numpy as np
import pytest
from ember.block import Block
from ember import average, util
from ember.average import _node_to_face_2d as node_to_face_2d
import ember.fluid
import ember.average


def _get_atol(conserved, r_av, rtol):
    """Physically-scaled absolute tolerances for comparing conserved variables.

    Mirrors mean flow properties into per-variable atols so a rtol=0 comparison
    still tolerates round-off near zero-crossing components (e.g. r-momentum on
    the axis).
    """
    r_av = np.mean(r_av)
    rho_av = conserved[..., 0].mean()
    Vx_av = np.abs(conserved[..., 1] / conserved[..., 0]).mean()
    Vr_av = np.abs(conserved[..., 2] / conserved[..., 0]).mean()
    Vt_av = np.abs(conserved[..., 3] / conserved[..., 0] / r_av).mean()
    V_av = np.sqrt(Vx_av**2 + Vr_av**2 + Vt_av**2)
    return (
        np.array(
            [
                rho_av,
                rho_av * V_av,
                rho_av * V_av,
                rho_av * r_av * V_av,
                rho_av * V_av**2,
            ]
        )
        * rtol
    )


@pytest.fixture
def test_block_2d():
    """Create a 2D cut from 3D block with flow through the cut plane."""
    # Create 3D block first
    shape = (5, 4, 6)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)
    block_3d = Block(shape=shape)
    block_3d.set_x(xrt[..., 0])
    block_3d.set_r(xrt[..., 1])
    block_3d.set_t(xrt[..., 2])

    # Set up fluid and flow state
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block_3d.set_fluid(fluid)
    block_3d.set_P_T(1e5, 300.0)
    block_3d.set_Vx(10.0)
    block_3d.set_Vr(0.0)
    block_3d.set_Vt(0.0)

    # Take a 2D cut at constant x (normal to flow direction)
    # This creates a cut with flow through the plane
    block_2d = block_3d[2]  # Cut at i=2 (constant x)

    return block_2d


def create_test_block():
    """Create a simple 2D test block with known geometry."""
    ni, nj = 5, 4
    L = 0.1

    # Create grid avoiding r=0
    xv = np.linspace(0, L, ni)
    yv = np.linspace(0.01, L, nj)
    x, y = np.meshgrid(xv, yv, indexing="ij")

    # Convert to polar
    r = np.sqrt(y**2)  # Just y since z=0
    t = np.zeros_like(x)  # Constant theta

    block = Block(shape=(ni, nj))
    block.set_x(x)
    block.set_r(r)
    block.set_t(t)

    return block


def test_node_to_face():
    """Test that node_to_face averaging works correctly."""
    # Simple 3x3 nodal data
    nodal = np.arange(9, dtype=np.float32).reshape(3, 3)
    face_avg = node_to_face_2d(nodal)

    # Should be (2, 2) shape
    assert face_avg.shape == (2, 2)

    # Verify manual calculation for first face
    expected_00 = 0.25 * (nodal[0, 0] + nodal[1, 0] + nodal[1, 1] + nodal[0, 1])
    assert np.isclose(face_avg[0, 0], expected_00)


def test_integrate_scalar_uniform_field():
    """Test scalar integration with uniform field."""
    block = create_test_block()

    # Uniform scalar field
    uniform_value = 5.0
    nodal_scalar = np.full(block.shape, uniform_value, dtype=np.float32)
    face_scalar = node_to_face_2d(nodal_scalar)

    # Get face areas
    dA_face = block.dA_quad

    # Integrate over entire domain
    integral = average._integrate_scalar(face_scalar, dA_face, axes=(0, 1))

    # Should equal uniform_value * total_area
    expected = uniform_value * np.sum(util.vecnorm(dA_face))
    assert np.isclose(integral, expected, rtol=1e-6)


def test_integrate_scalar_linear_field():
    """Test scalar integration with linear field."""
    block = create_test_block()

    # Linear field: φ = x
    x_coords = block.x
    x_face = node_to_face_2d(x_coords)

    dA_face = block.dA_quad
    integral = average._integrate_scalar(x_face, dA_face, axes=(0, 1))

    # For linear field over rectangular domain, integral should be
    # field_at_centroid * total_area
    x_centroid = np.mean(x_coords)
    expected = x_centroid * np.sum(util.vecnorm(dA_face))
    assert np.isclose(integral, expected, rtol=1e-5)


def test_area_average(test_block_2d):
    """Test area-weighted averaging."""
    block = test_block_2d

    # Linear field
    nodal_scalar = block.x + 2.0 * block.r

    avg = average.area_average(nodal_scalar, block)

    # Should be close to the centroid value
    centroid_value = np.mean(nodal_scalar)
    assert np.isclose(avg, centroid_value, rtol=1e-2)


def test_mass_average_uniform_field(test_block_2d):
    """Test mass-weighted averaging with uniform field."""
    block = test_block_2d

    # Uniform scalar field
    uniform_value = 5.0
    nodal_scalar = np.full(block.shape, uniform_value, dtype=np.float32)

    avg = average.mass_average(nodal_scalar, block)

    # For uniform field, mass average should equal the uniform value
    assert np.isclose(avg, uniform_value, rtol=1e-6)


def test_mass_average_linear_field(test_block_2d):
    """Test mass-weighted averaging with linear field."""
    block = test_block_2d

    # Linear field in x-direction
    nodal_scalar = block.x

    avg = average.mass_average(nodal_scalar, block)

    # For uniform flow and linear field, result should be close to centroid value
    centroid_value = np.mean(nodal_scalar)
    assert np.isclose(avg, centroid_value, rtol=1e-3)


def test_mass_average_vs_area_average_uniform_flow(test_block_2d):
    """Test that mass and area averages are similar for uniform flow."""
    block = test_block_2d

    # Linear field
    nodal_scalar = block.x + 0.5 * block.r

    mass_avg = average.mass_average(nodal_scalar, block)
    area_avg = average.area_average(nodal_scalar, block)

    # For uniform flow, mass and area averages should be very similar
    assert np.isclose(mass_avg, area_avg, rtol=1e-2)


def test_mass_average_varying_flow(test_block_2d):
    """Test mass averaging with spatially varying flow."""
    block = test_block_2d

    # Create varying velocity field - higher velocity at higher r (radial variation)
    Vx_varying = 10.0 + 50.0 * (block.r - np.min(block.r)) / np.ptp(block.r)
    block.set_Vx(Vx_varying)
    block.set_Vr(0.0)
    block.set_Vt(0.0)

    # Scalar field that varies with r
    nodal_scalar = 1.0 + 2.0 * (block.r - np.min(block.r)) / np.ptp(block.r)

    mass_avg = average.mass_average(nodal_scalar, block)
    area_avg = average.area_average(nodal_scalar, block)

    # Mass average should be biased toward higher velocity regions (higher r)
    # So mass average should be larger than area average
    assert mass_avg > area_avg

    # Both should be reasonable values
    assert 1.0 < mass_avg < 3.0
    assert 1.0 < area_avg < 3.0


def test_mass_average_zero_net_mass_flux():
    """Test that mass_average raises error when net mass flux is zero."""
    # Create a closed 2D block (not a cut) where net mass flux should be zero
    ni, nj = 5, 4
    L = 0.1

    # Create grid avoiding r=0
    xv = np.linspace(0, L, ni)
    yv = np.linspace(0.01, L, nj)
    x, y = np.meshgrid(xv, yv, indexing="ij")

    # Convert to polar
    r = np.sqrt(y**2)  # Just y since z=0
    t = np.zeros_like(x)  # Constant theta

    block = Block(shape=(ni, nj))
    block.set_x(x)
    block.set_r(r)
    block.set_t(t)

    # Set up fluid and flow state
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(1e5, 300.0)
    block.set_Vx(10.0)
    block.set_Vr(0.0)
    block.set_Vt(0.0)

    # Create a uniform scalar field
    nodal_scalar = np.ones(block.shape, dtype=np.float32)

    # Should raise ValueError due to zero net mass flux
    with pytest.raises(ValueError, match="Net mass flux through the block is zero"):
        average.mass_average(nodal_scalar, block)


def test_partial_integration():
    """Test integration over partial axes."""
    block = create_test_block()

    # Uniform field
    nodal_scalar = np.ones(block.shape, dtype=np.float32)
    dA_face = block.dA_quad
    face_scalar = node_to_face_2d(nodal_scalar)

    # Integrate over j-axis only (axes=(1,))
    integral_i = average._integrate_scalar(face_scalar, dA_face, axes=(1,))

    # Should have shape (ni-1,)
    assert integral_i.shape == (block.ni - 1,)
    assert np.all(integral_i > 0)


def test_invalid_axes():
    """Test that invalid axes raise errors."""
    from ember.unstructured import UnstructuredBlock

    structured = Block(shape=(2, 2))
    unstructured = UnstructuredBlock(Block((3,)), [[0, 1, 2]])

    # axes > 1 should error
    with pytest.raises(ValueError):
        average._get_axes((0, 2), structured)

    with pytest.raises(ValueError):
        average._get_axes((-1,), structured)

    with pytest.raises(ValueError):
        average._get_axes((), structured)

    # Repeated axes should error, with the offending value in the message
    with pytest.raises(ValueError, match=r"\(0, 0\)"):
        average._get_axes((0, 0), structured)

    # Unstructured blocks always sum over all faces
    for axes in ((), (1,), (0,), (0, 1)):
        with pytest.raises(ValueError):
            average._get_axes(axes, unstructured)


def test_integrate_scalar_triangulated():
    """Test integrate_scalar with triangulated data."""
    # Create simple triangulated data: 2 triangles
    nodal_scalar = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32
    )  # (2, 3)

    # Create mock area vectors
    dA_face = np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32)  # (2, 3)
    face_scalar = nodal_scalar.mean(axis=1)  # Mean per triangle

    # Test integration
    result = average._integrate_scalar(face_scalar, dA_face, axes=(0,))

    # Expected: mean of triangle 1 vertices (2.0) * area mag (1.0) + mean of triangle 2 vertices (5.0) * area mag (0.5)
    expected = 2.0 * 1.0 + 5.0 * 0.5  # 2.0 + 2.5 = 4.5
    assert np.isclose(result, expected), f"Expected {expected}, got {result}"


def test_total_area():
    """Test total_area function returns shape (3,) for structured cuts."""
    block = create_test_block()

    # Test structured grid
    result = average.total_area(block)
    assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
    assert np.all(np.isfinite(result)), "All components should be finite"


def test_total_area_triangulated():
    """Test total_area function returns shape (3,) for triangulated cuts."""
    from ember.unstructured import UnstructuredBlock
    import ember.fluid

    # Create a 2D block
    block_2d = create_test_block()

    # Set up fluid and state for triangulation
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block_2d.set_fluid(fluid)
    block_2d.set_P_T(1e5, 300.0)
    block_2d.set_Vx(10.0)
    block_2d.set_Vr(0.0)
    block_2d.set_Vt(0.0)

    # Create triangulated block
    tri_block = UnstructuredBlock.from_structured(block_2d)

    # Test triangulated grid
    result = average.total_area(tri_block)
    assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
    assert np.all(np.isfinite(result)), "All components should be finite"


def test_mix_out_structured():
    """Test mix_out function with a uniform structured 2D cut."""
    # Use existing create_test_block function for proper 2D geometry

    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.01, 0.0), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(2e5, 400.0)
    block.set_conserved(
        np.array(
            [1.0785884e00, 7.3343224e01, 3.2785469e-01, -9.4219635e01, 1.7516456e03]
        )[None, None, :]
    )

    block = block[0]  # Take a 2D cut

    from ember.unstructured import UnstructuredBlock

    block = UnstructuredBlock.from_structured(block)

    C = block

    print(C.nodes.conserved.mean(axis=(0, 1)))
    print(C.nodes.xrt.mean(axis=(0, 1)))
    print(ember.average.total_area(C))
    print(ember.average.flow_conserved(C))

    # Apply mix-out
    print("Mixing out structured block...")
    mixed = average.mix_out(block)

    # Verify mixed-out block is scalar (empty shape)
    assert mixed.ndim == 0, f"Mixed block should be scalar, got {mixed.ndim}D"
    assert mixed.shape == (), f"Mixed block should have empty shape, got {mixed.shape}"

    # Verify mixed state has reasonable values
    assert mixed.rho > 0, "Mixed density should be positive"
    assert mixed.P > 0, "Mixed pressure should be positive"
    assert mixed.T > 0, "Mixed temperature should be positive"
    assert np.isfinite(mixed.V), "Mixed velocity should be finite"


def test_mix_out_triangulated_vs_structured():
    """Test that mix_out gives similar results for structured vs triangulated cuts."""
    from ember.unstructured import UnstructuredBlock

    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(2e5, 400.0)
    block.set_Vx(100.0)
    block.set_Vr(60.0)
    block.set_Vt(30.0)
    block.set_label("beans")

    block_structured = block[0]

    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block_structured.set_fluid(fluid)
    block_structured.set_P_T(1e5, 300.0)
    block_structured.set_Vx(100.0)
    block_structured.set_Vr(20.0)
    block_structured.set_Vt(10.0)

    # Mix out structured version
    print("Mixing out structured block...")
    mixed_structured = average.mix_out(block_structured)

    # Create triangulated version of same block
    block_triangulated = UnstructuredBlock.from_structured(block_structured)

    # Mix out triangulated version
    print("Mixing out tri block...")
    mixed_triangulated = average.mix_out(block_triangulated)

    # Both should be scalar blocks
    assert mixed_structured.ndim == 0, "Structured mixed block should be scalar"
    assert mixed_triangulated.ndim == 0, "Triangulated mixed block should be scalar"

    # Results should be very similar (within 1% tolerance)
    rtol = 1e-2
    np.testing.assert_allclose(mixed_structured.rho, mixed_triangulated.rho, rtol=rtol)
    np.testing.assert_allclose(mixed_structured.P, mixed_triangulated.P, rtol=rtol)
    np.testing.assert_allclose(mixed_structured.T, mixed_triangulated.T, rtol=rtol)
    np.testing.assert_allclose(mixed_structured.Vx, mixed_triangulated.Vx, rtol=rtol)
    np.testing.assert_allclose(mixed_structured.Vr, mixed_triangulated.Vr, rtol=rtol)
    np.testing.assert_allclose(mixed_structured.Vt, mixed_triangulated.Vt, rtol=rtol)


def test_mix_super():
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(2e5, 400.0)
    block.set_Vx(500.0)
    block.set_Vr(0.0)
    block.set_Vt(0.0)
    assert (block.Ma > 1.0).all()

    cut = block[0]
    mix = average.mix_out(cut)
    assert mix.Ma > 1.0


def _low_mach_axial_cut(Vt=0.0):
    """Build a uniform low-Mach (Ma~0.1) cut for area-ratio tests."""
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(2e5, 400.0)
    block.set_Vx(40.0)
    block.set_Vr(0.0)
    block.set_Vt(Vt)
    return block[0]


def test_mix_out_area_ratio_unit_identity():
    """AR=1 must reproduce the default constant-area mixed-out state exactly."""
    cut = _low_mach_axial_cut()
    mix_default = average.mix_out(cut)
    mix_unit = average.mix_out(cut, AR=1.0)
    np.testing.assert_allclose(mix_unit.conserved, mix_default.conserved)


def test_mix_out_area_ratio_conservation():
    """The isentropic contraction conserves mass flux, ho, and entropy.

    With area scaled by AR, the meridional mass flux rho*Vm must scale as 1/AR
    (so rho*Vm*AR is invariant), while stagnation enthalpy and entropy are
    unchanged because the contraction is reversible.
    """
    cut = _low_mach_axial_cut()
    assert (cut.Ma < 0.12).all(), "Flow should be low Mach for this test"

    mix_ref = average.mix_out(cut, AR=1.0)
    rhoVm_ref = mix_ref.rho * mix_ref.Vm

    for AR in (1.1, 0.9, 0.5, 0.25):
        mix = average.mix_out(cut, AR=AR)
        # Mass conservation: rho*Vm scales as 1/AR
        np.testing.assert_allclose(mix.rho * mix.Vm * AR, rhoVm_ref, rtol=1e-4)
        # Reversible step: stagnation enthalpy and entropy are conserved
        np.testing.assert_allclose(mix.ho, mix_ref.ho, rtol=1e-4)
        np.testing.assert_allclose(mix.s, mix_ref.s, rtol=1e-4)


def test_mix_out_area_ratio_low_mach_velocity():
    """At low Mach (near-incompressible), velocity scales as 1/AR.

    Density is nearly constant for a small contraction, so mass conservation
    rho*Vm*(AR*A)=const forces Vm ~ Vm0/AR. The match is exact only in the
    incompressible limit, so a near-unity AR is used.
    """
    cut = _low_mach_axial_cut()
    mix_ref = average.mix_out(cut, AR=1.0)

    for AR in (0.95, 1.05):
        mix = average.mix_out(cut, AR=AR)
        np.testing.assert_allclose(mix.Vm, mix_ref.Vm / AR, rtol=5e-3)


def test_mix_out_area_ratio_conserves_angular_momentum():
    """Swirl velocity Vt is held constant through the contraction.

    At fixed radius, conserving angular momentum r*Vt means Vt is unchanged;
    only the meridional velocity adjusts to satisfy mass conservation.
    """
    cut = _low_mach_axial_cut(Vt=30.0)
    mix_ref = average.mix_out(cut, AR=1.0)
    assert mix_ref.Vt > 0.0

    for AR in (0.9, 0.5):
        mix = average.mix_out(cut, AR=AR)
        # Vt unchanged (angular momentum at fixed radius)
        np.testing.assert_allclose(mix.Vt, mix_ref.Vt, rtol=1e-3)
        # Meridional mass flux still scales as 1/AR
        np.testing.assert_allclose(
            mix.rho * mix.Vm * AR, mix_ref.rho * mix_ref.Vm, rtol=1e-4
        )


def test_mix_out_area_ratio_choke_raises():
    """A contraction strong enough to choke the meridional flow raises."""
    cut = _low_mach_axial_cut()
    # Inlet Ma~0.1, so contracting by ~10x drives the meridional flow past M=1.
    with pytest.raises(RuntimeError, match="chok"):
        average.mix_out(cut, AR=0.05)


def test_mix_radial():
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(2e5, 400.0)
    block.set_Vx(300.0)
    block.set_Vr(0.0)
    block.set_Vt(0.0)

    cut = block[:, 0, :]
    assert np.ptp(cut.r) < 1e-6, "Cut should be radial with constant r"
    mix = average.mix_out(cut)
    atol = _get_atol(cut.conserved, mix.r, rtol=1e-5)
    for i in range(5):
        np.testing.assert_allclose(
            mix.conserved[i], cut.conserved[..., i], atol=atol[i]
        )

    block.set_Vx(0.0)
    block.set_Vr(-100.0)
    block.set_Vt(0.0)

    cut = block[:, 0, :]
    assert np.ptp(cut.r) < 1e-6, "Cut should be radial with constant r"
    mix = average.mix_out(cut)
    atol = _get_atol(cut.conserved, mix.r, rtol=1e-5)
    for i in range(5):
        np.testing.assert_allclose(
            mix.conserved[i], cut.conserved[..., i], atol=atol[i]
        )

    block.set_Vx(0.0)
    block.set_Vr(300.0)
    block.set_Vt(0.0)

    cut = block[:, 0, :]
    assert np.ptp(cut.r) < 1e-6, "Cut should be radial with constant r"
    mix = average.mix_out(cut)
    atol = _get_atol(cut.conserved, mix.r, rtol=1e-5)
    for i in range(5):
        np.testing.assert_allclose(
            mix.conserved[i], cut.conserved[..., i], atol=atol[i]
        )


def _oblique_cut(chi_deg, n_span=17, n_pitch=25):
    """A cut whose normal is `chi_deg` from the axis in the meridional plane,
    0 an axial cut and 90 a radial one, with non-uniform flow through it.

    The flow crosses the cut obliquely and unevenly, as at an impeller exit:
    speed through the cut varying by a factor of three, a component along it
    changing sign across the span, and swirl varying across the pitch.
    """
    chi = np.radians(chi_deg)
    normal = np.array([np.cos(chi), np.sin(chi)])
    along = np.array([-np.sin(chi), np.cos(chi)])
    span = np.linspace(0.0, 1.0, n_span)[:, None, None]
    pitch = np.linspace(0.0, 1.0, n_pitch)[None, None, :]
    shape = (n_span, 2, n_pitch)

    block = Block(shape=shape)
    x = 0.1 + 0.02 * span * along[0] + np.zeros(shape)
    r = 0.25 + 0.02 * span * along[1] + np.zeros(shape)
    block.set_x(x)
    block.set_r(r)
    block.set_t(np.zeros(shape) + pitch * 2.0 * np.pi / 7.0)
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    block.set_P_T(
        1.2e5 * (1.0 + 0.05 * np.cos(2.0 * np.pi * pitch)) + np.zeros(shape),
        350.0 * (1.0 + 0.03 * span) + np.zeros(shape),
    )
    V_n = 50.0 + 100.0 * np.sin(np.pi * span) * (
        1.0 + 0.3 * np.cos(2.0 * np.pi * pitch)
    )
    V_s = -30.0 + 50.0 * span + 0.0 * pitch
    block.set_Vx(V_n * normal[0] + V_s * along[0])
    block.set_Vr(V_n * normal[1] + V_s * along[1])
    block.set_Vt(150.0 + 60.0 * pitch + 0.0 * span)
    return block[:, 0, :]


@pytest.mark.parametrize("chi_deg", [0.0, 30.0, 60.0, 90.0, 120.0])
def test_mix_out_conserves_flows_through_an_oblique_cut(chi_deg):
    """Through a cut facing any way in the meridional plane, the mixed-out
    state carries the cut's own flows of mass, momentum and energy.

    The Newton step must work in the frame of the cut's normal. Taken in the
    frame of the flow's pitch angle instead, as it once was, it put the axial
    momentum error into the momentum through a radial cut, and on a
    non-uniform impeller exit the iterations wandered off and never settled.
    An axial cut, where the two frames nearly coincide, could not show it.
    """

    cut = _oblique_cut(chi_deg)
    mix = average.mix_out(cut)

    A = average._total_area_nd(cut)
    flow = average._dot_conserved(
        average._flux_face_nd(cut), cut.dA_quad_nd, axes=(0, 1)
    )
    flow_mix = average._dot_conserved(
        average._flux_point_nd(mix)[:2, :], A[:2], axes=()
    )
    # The scales mix_out converges to, one ten-thousandth of each flow's own
    rho, V = float(mix.rho_nd), float(mix.V_nd)
    scale = np.array(
        [rho * V, rho * V**2, rho * V**2, rho * V**2 * cut.r_mid_nd, rho * V**3]
    ) * np.linalg.norm(A[:2])
    np.testing.assert_array_less(np.abs(flow - flow_mix), 1e-4 * scale)

    # And the mixed flow leaves through the cut, at its normal on average
    chi = np.arctan2(A[1], A[0])
    assert float(mix.Vx) * np.cos(chi) + float(mix.Vr) * np.sin(chi) > 0.0


def test_mix_out_k_axis_flip_invariance():
    """Test that mixing out a structured block gives identical results when k-axis is flipped.

    The mixed-out state should be independent of the ordering of the k-axis
    (circumferential direction) since we're integrating over that dimension.
    """
    # Create a 3D block with non-uniform flow
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 2 * np.pi), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])

    # Set up fluid and non-uniform flow state
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)

    # Create spatially varying flow to make the test more challenging
    # Vary pressure, temperature, and velocity with position
    P_base = 1e5
    T_base = 300.0
    P_field = P_base * (1.0 + 0.2 * np.sin(2 * np.pi * block.x / 0.1))
    T_field = T_base * (1.0 + 0.1 * np.cos(2 * np.pi * block.r))
    block.set_P_T(P_field, T_field)

    # Spatially varying velocity
    Vx = 100.0 + 20.0 * np.sin(2 * np.pi * block.t)
    Vr = 10.0 * np.cos(2 * np.pi * block.x / 0.1)
    Vt = 5.0 * np.sin(2 * np.pi * block.r)
    block.set_Vx(Vx)
    block.set_Vr(Vr)
    block.set_Vt(Vt)

    # Take a 2D cut at constant x
    block_cut = block[3]

    # Mix out the original cut
    mixed_original = average.mix_out(block_cut)

    # Flip the k-axis
    block_cut_flipped = block_cut[:, ::-1]

    # Verify the flip worked (coordinates should be reversed in k)
    assert np.allclose(block_cut.t[:, 0], block_cut_flipped.t[:, -1]), (
        "k-axis flip should reverse theta coordinates"
    )

    # Mix out the flipped cut
    mixed_flipped = average.mix_out(block_cut_flipped)

    # Both should be scalar blocks
    assert mixed_original.ndim == 0, "Original mixed block should be scalar"
    assert mixed_flipped.ndim == 0, "Flipped mixed block should be scalar"

    # Results should be identical (or nearly so, within numerical precision)
    # Use tight tolerance since this is a fundamental symmetry
    # Note: mixing calculation involves iteration, so small numerical differences can accumulate
    rtol = 5e-6
    atol = 1e-8

    np.testing.assert_allclose(
        mixed_original.rho,
        mixed_flipped.rho,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed density should be identical for flipped k-axis",
    )
    np.testing.assert_allclose(
        mixed_original.P,
        mixed_flipped.P,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed pressure should be identical for flipped k-axis",
    )
    np.testing.assert_allclose(
        mixed_original.T,
        mixed_flipped.T,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed temperature should be identical for flipped k-axis",
    )
    np.testing.assert_allclose(
        mixed_original.Vx,
        mixed_flipped.Vx,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed Vx should be identical for flipped k-axis",
    )
    np.testing.assert_allclose(
        mixed_original.Vr,
        mixed_flipped.Vr,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed Vr should be identical for flipped k-axis",
    )
    np.testing.assert_allclose(
        mixed_original.Vt,
        mixed_flipped.Vt,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed Vt should be identical for flipped k-axis",
    )

    # Also verify conserved variables for completeness
    np.testing.assert_allclose(
        mixed_original.conserved,
        mixed_flipped.conserved,
        rtol=rtol,
        atol=atol,
        err_msg="All mixed conserved variables should be identical for flipped k-axis",
    )


def test_mix_out_k_axis_flip_invariance_negative_vt():
    """Test k-axis flip invariance with negative circumferential velocity.

    Verifies that mixing out gives identical results even when Vt is negative,
    which exercises the sign-handling in the mixing algorithm.
    """
    # Create a 3D block
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 2 * np.pi), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])

    # Set up fluid and flow state with negative Vt
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)

    # Create spatially varying flow with predominantly negative Vt
    P_base = 1e5
    T_base = 300.0
    P_field = P_base * (1.0 + 0.15 * np.sin(2 * np.pi * block.x / 0.1))
    T_field = T_base * (1.0 + 0.08 * np.cos(2 * np.pi * block.r))
    block.set_P_T(P_field, T_field)

    # Negative circumferential velocity (opposite swirl direction)
    Vx = 120.0 + 15.0 * np.cos(2 * np.pi * block.t)
    Vr = 8.0 * np.sin(2 * np.pi * block.x / 0.1)
    Vt = -50.0 + 10.0 * np.sin(2 * np.pi * block.r)  # Negative Vt
    block.set_Vx(Vx)
    block.set_Vr(Vr)
    block.set_Vt(Vt)

    # Verify Vt is indeed negative on average
    assert np.mean(Vt) < 0, "Test should have negative average Vt"

    # Take a 2D cut at constant x
    block_cut = block[4]

    # Mix out the original cut
    mixed_original = average.mix_out(block_cut)

    # Flip the k-axis
    block_cut_flipped = block_cut[:, ::-1]

    # Mix out the flipped cut
    mixed_flipped = average.mix_out(block_cut_flipped)

    # Both should be scalar blocks
    assert mixed_original.ndim == 0, "Original mixed block should be scalar"
    assert mixed_flipped.ndim == 0, "Flipped mixed block should be scalar"

    # Results should be identical
    rtol = 5e-6
    atol = 1e-8

    np.testing.assert_allclose(
        mixed_original.rho,
        mixed_flipped.rho,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed density should be identical with negative Vt",
    )
    np.testing.assert_allclose(
        mixed_original.P,
        mixed_flipped.P,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed pressure should be identical with negative Vt",
    )
    np.testing.assert_allclose(
        mixed_original.T,
        mixed_flipped.T,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed temperature should be identical with negative Vt",
    )
    np.testing.assert_allclose(
        mixed_original.Vx,
        mixed_flipped.Vx,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed Vx should be identical with negative Vt",
    )
    np.testing.assert_allclose(
        mixed_original.Vr,
        mixed_flipped.Vr,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed Vr should be identical with negative Vt",
    )
    np.testing.assert_allclose(
        mixed_original.Vt,
        mixed_flipped.Vt,
        rtol=rtol,
        atol=atol,
        err_msg="Mixed Vt should be identical with negative Vt",
    )

    # Verify the mixed Vt is negative (preserves sign)
    assert mixed_original.Vt < 0, "Mixed Vt should remain negative"
    assert mixed_flipped.Vt < 0, "Mixed Vt (flipped) should remain negative"

    # Also verify conserved variables
    np.testing.assert_allclose(
        mixed_original.conserved,
        mixed_flipped.conserved,
        rtol=rtol,
        atol=atol,
        err_msg="All mixed conserved variables should be identical with negative Vt",
    )


def test_mix_out_reference_invariance():
    """Test that mix_out gives same dimensional result with different references.

    The mixed-out state should be physically identical regardless of the
    nondimensionalisation (L_ref, rho_ref, V_ref) and datum (P_dtm, T_dtm)
    chosen, since it is a physical quantity. The second case uses a high T_dtm
    so that the mean stagnation enthalpy ho of the input data is negative,
    exercising the solver with negative internal energy values.
    """
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)

    # --- Baseline: default references (L_ref=1, rho_ref=1, V_ref=1) ---
    block_base = Block(shape=shape)
    block_base.set_x(xrt[..., 0])
    block_base.set_r(xrt[..., 1])
    block_base.set_t(xrt[..., 2])
    fluid_base = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block_base.set_fluid(fluid_base)
    block_base.set_P_T(2e5, 400.0)
    block_base.set_Vx(100.0)
    block_base.set_Vr(20.0)
    block_base.set_Vt(10.0)
    cut_base = block_base[0]
    mixed_base = average.mix_out(cut_base)

    # --- Same physical state with different references and datum ---
    L_ref = 0.05
    rho_ref = 1.5
    V_ref = 200.0
    T_dtm = 800.0  # High enough that ho = cp*(T - T_dtm/gamma) + V^2/2 < 0
    P_dtm = 2e5

    block_ref = Block(shape=shape)
    block_ref.set_x(xrt[..., 0])
    block_ref.set_r(xrt[..., 1])
    block_ref.set_t(xrt[..., 2])
    fluid_ref = ember.fluid.PerfectFluid(
        cp=1005.0,
        gamma=1.4,
        mu=1e-5,
        Pr=0.72,
        rho_ref=rho_ref,
        V_ref=V_ref,
        P_dtm=P_dtm,
        T_dtm=T_dtm,
    )
    block_ref.set_fluid(fluid_ref)
    block_ref.set_P_T(2e5, 400.0)
    block_ref.set_Vx(100.0)
    block_ref.set_Vr(20.0)
    block_ref.set_Vt(10.0)
    block_ref.set_L_ref(L_ref)
    cut_ref = block_ref[0]

    # Verify that ho is negative with this datum
    assert np.all(cut_ref.ho < 0.0), (
        f"Expected negative ho with T_dtm={T_dtm}, got mean ho={cut_ref.ho.mean()}"
    )

    mixed_ref = average.mix_out(cut_ref)

    # Dimensional results should match
    rtol = 1e-4
    np.testing.assert_allclose(
        mixed_base.rho,
        mixed_ref.rho,
        rtol=rtol,
        err_msg="Density should be invariant to reference values",
    )
    np.testing.assert_allclose(
        mixed_base.P,
        mixed_ref.P,
        rtol=rtol,
        err_msg="Pressure should be invariant to reference values",
    )
    np.testing.assert_allclose(
        mixed_base.T,
        mixed_ref.T,
        rtol=rtol,
        err_msg="Temperature should be invariant to reference values",
    )
    np.testing.assert_allclose(
        mixed_base.Vx,
        mixed_ref.Vx,
        rtol=rtol,
        err_msg="Vx should be invariant to reference values",
    )
    np.testing.assert_allclose(
        mixed_base.Vr,
        mixed_ref.Vr,
        rtol=rtol,
        err_msg="Vr should be invariant to reference values",
    )
    np.testing.assert_allclose(
        mixed_base.Vt,
        mixed_ref.Vt,
        rtol=rtol,
        err_msg="Vt should be invariant to reference values",
    )


def test_mix_out_flip_invariance_beats_atol():
    """Test that mix_out is reproducible far tighter than its own atol.

    mix_out's Newton loop iterates on to the float32 fixed point rather than
    stopping at the first iterate inside the atol ball. Without that, the exit
    point -- and so the answer -- depends on the last bit of the input
    ordering, and mixing a cut and its k-reversed twin differ by ~3x the atol
    scale (~3e-4) rather than by the ~2e-6 storage floor. This test is the
    guard against reinstating a bare `break` on the atol crossing.
    """
    rng = np.random.default_rng(4)
    shape = (7, 8, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 2 * np.pi), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))

    # Non-uniform state, amplitudes randomised so the test is not tuned to one
    # lucky flow field
    a = rng.uniform(0.1, 0.4, 5)
    block.set_P_T(
        1e5 * (1.0 + a[0] * np.sin(2 * np.pi * block.x / 0.1)),
        300.0 * (1.0 + a[1] * np.cos(2 * np.pi * block.r)),
    )
    block.set_Vx(100.0 + 40.0 * a[2] * np.sin(2 * np.pi * block.t))
    block.set_Vr(30.0 * a[3] * np.cos(2 * np.pi * block.x / 0.1))
    block.set_Vt(50.0 * a[4] * np.sin(2 * np.pi * block.r))

    cut = block[3]
    mixed = average.mix_out(cut)
    mixed_flipped = average.mix_out(cut[:, ::-1])

    # An order of magnitude tighter than the loop's 1e-4 atol scale, which the
    # exit rule -- not the tolerance -- is what buys.
    rtol = 1e-5
    for name in ("rho", "P", "T", "Vx", "Vr", "Vt"):
        np.testing.assert_allclose(
            getattr(mixed, name),
            getattr(mixed_flipped, name),
            rtol=rtol,
            err_msg=f"Mixed {name} should be k-flip invariant well inside atol",
        )


def _sheared_cut(nr=41, Vx_hub=20.0, Vx_cas=60.0):
    """Build a cut whose axial velocity rises linearly from hub to casing."""
    shape = (3, nr, 9)
    xrt = util.linmesh3((0.0, 0.1), (0.9, 1.1), (0.0, 0.1), shape)
    block = Block(shape=shape)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    block.set_fluid(fluid)
    block.set_P_T(2e5, 400.0)
    span = (xrt[..., 1] - 0.9) / 0.2
    block.set_Vxrt(
        np.stack(
            [
                Vx_hub + (Vx_cas - Vx_hub) * span,
                np.zeros(shape),
                np.zeros(shape),
            ],
            axis=-1,
        )
    )
    return block[0]


def _tube_fraction(cut, lo, hi, along=0):
    """Return the fraction of the mass flow through `cut` that its stream tube carries."""
    tube = average.streamtube(cut, lo, hi, along=along)
    return float(average.flow_mass(tube) / average.flow_mass(cut))


def test_streamtube_uniform_flow():
    """The central stream tube of a uniform flow carries its share of the mass."""
    cut = _low_mach_axial_cut()
    assert _tube_fraction(cut, 0.45, 0.55) == pytest.approx(0.1, rel=1e-6)


@pytest.mark.parametrize("lo, hi", [(0.45, 0.55), (0.0, 0.3), (0.7, 1.0)])
def test_streamtube_sheared_flow(lo, hi):
    """A stream tube carries hi - lo of the flow when the flux varies over the span."""
    cut = _sheared_cut()
    assert _tube_fraction(cut, lo, hi) == pytest.approx(hi - lo, rel=1e-6)


def test_streamtube_within_one_strip():
    """A stream tube narrower than a strip is placed exactly, and has only two nodes."""
    cut = _sheared_cut(nr=3)
    tube = average.streamtube(cut, 0.1, 0.2)
    assert tube.shape == (2, cut.shape[1])
    assert _tube_fraction(cut, 0.1, 0.2) == pytest.approx(0.1, rel=1e-6)


def test_streamtube_whole_cut():
    """The stream tube from zero to one is the cut itself."""
    cut = _sheared_cut()
    tube = average.streamtube(cut, 0.0, 1.0)
    assert tube.shape == cut.shape
    np.testing.assert_allclose(tube._data, cut._data, rtol=1e-6)
    np.testing.assert_allclose(
        average.mix_out(tube).conserved, average.mix_out(cut).conserved, rtol=1e-6
    )


def test_streamtube_axis_one():
    """A stream tube along axis 1 of the transposed cut is the same one."""
    cut = _sheared_cut()
    tube0 = average.streamtube(cut, 0.45, 0.55, along=0)
    tube1 = average.streamtube(cut.transpose(), 0.45, 0.55, along=1)
    np.testing.assert_allclose(tube1.transpose()._data, tube0._data, rtol=1e-6)


def test_streamtube_backflow():
    """A strip of backflow at the hub does not stop the stream tube being found."""
    cut = _sheared_cut(Vx_hub=-20.0, Vx_cas=60.0)
    assert _tube_fraction(cut, 0.45, 0.55) == pytest.approx(0.1, rel=1e-6)


@pytest.mark.parametrize(
    "lo, hi, along",
    [(0.55, 0.45, 0), (0.5, 0.5, 0), (-0.1, 0.5, 0), (0.5, 1.1, 0), (0.4, 0.6, 2)],
)
def test_streamtube_invalid_arguments(lo, hi, along):
    """Fractions out of order or range, and a third axis, are refused."""
    with pytest.raises(ValueError):
        average.streamtube(_sheared_cut(), lo, hi, along=along)


def test_streamtube_structured_2d_only():
    """A triangulated cut, or a 3D block, has no strips to take a stream tube over."""
    from ember.unstructured import UnstructuredBlock

    cut = _sheared_cut()
    with pytest.raises(ValueError):
        average.streamtube(UnstructuredBlock.from_structured(cut), 0.45, 0.55)
    with pytest.raises(ValueError):
        average.streamtube(cut[None], 0.45, 0.55)


if __name__ == "__main__":
    test_mix_radial()


def test_mass_average_wrong_shape():
    """Nodal data whose shape does not match the block's nodes is refused."""
    cut = _low_mach_axial_cut()
    with pytest.raises(ValueError, match="shape of the block's nodes"):
        average.mass_average(np.ones(cut.shape)[:-1, :-1], cut)
    with pytest.raises(ValueError, match="shape of the block's nodes"):
        average.area_average(np.ones(cut.shape).T, cut)


@pytest.mark.parametrize("AR", [0.0, -0.5])
def test_mix_out_area_ratio_nonpositive_raises(AR):
    """A zero or negative area ratio is refused before any mixing."""
    with pytest.raises(ValueError, match="Area ratio must be positive"):
        average.mix_out(_low_mach_axial_cut(), AR=AR)


def test_mix_out_nan_input_raises():
    """NaN in the flow raises rather than returning a NaN mixed-out state."""
    cut = _low_mach_axial_cut()
    cut.conserved_nd[..., 1] = np.nan
    cut.update_cached_conserved()
    with pytest.raises((RuntimeError, ValueError)):
        average.mix_out(cut)


@functools.lru_cache(maxsize=None)
def _fluid(name):
    """A perfect gas, or a real gas fitted to a van der Waals model."""
    if name == "perfect":
        return ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72)
    from conftest import VanDerWaals, fit_real_fluid

    return fit_real_fluid(VanDerWaals(), (1.0, 150.0), (3.0e5, 5.0e5))


def _realistic_cut(
    fluid_name,
    Ma,
    pitch_deg,
    yaw_deg=40.0,
    deficit=0.35,
    cluster=0.0,
    rho_real=75.0,
    n_span=33,
    n_pitch=41,
):
    """A blade-row exit traverse with a wake and endwall boundary layers.

    The cut's normal lies at `pitch_deg` from the axis in the meridional
    plane, 0 an axial cut and 90 a radial one, and the flow crosses it at about
    that pitch angle, deviating by a few degrees across the span. Over the
    blade pitch it carries a Gaussian wake of the given `deficit` in speed,
    over the span 1/7-power boundary layers down to no slip at hub and
    casing, a spanwise pressure gradient and a pitchwise potential ripple. The
    yaw angle varies over the span and overturns in the boundary layers and
    the wake. `Ma` is the free-stream Mach number, so the meridional Mach
    number of the free stream is ``Ma * cos(yaw_deg)``.

    The perfect gas is air at 1 bar and 300 K. The real gas is a fitted van
    der Waals gas at density `rho_real`; at the default, in the middle of its
    fit box, its compressibility factor is near 1.1 and its speed of sound
    near 137 m/s. Its stagnation density leaves the fit box above Ma=1.1 or
    so, which the isentropic area change needs, so a lower `rho_real` is
    used to test that. `cluster` packs the spanwise nodes towards the walls
    by a tanh stretching of that strength, without changing the flow.
    """
    beta0 = np.radians(pitch_deg)
    along = np.array([-np.sin(beta0), np.cos(beta0)])
    span = np.linspace(0.0, 1.0, n_span)
    if cluster:
        span = 0.5 + 0.5 * np.tanh(cluster * (2.0 * span - 1.0)) / np.tanh(cluster)
    span = span[:, None, None]
    pitch = np.linspace(0.0, 1.0, n_pitch)[None, None, :]
    shape = (n_span, 2, n_pitch)
    z = np.zeros(shape)
    Nb = 31

    fluid = _fluid(fluid_name)
    block = Block(shape=shape)
    block.set_x(0.1 + 0.04 * span * along[0] + z)
    block.set_r(0.3 + 0.04 * span * along[1] + z)
    block.set_t(z + pitch * 2.0 * np.pi / Nb)
    block.set_Nb(Nb)
    block.set_fluid(fluid)

    dp = 0.04 * (span - 0.5) + 0.02 * np.cos(2.0 * np.pi * pitch)
    dT = 0.01 * (span - 0.5)
    if fluid_name == "perfect":
        block.set_P_T(1.0e5 * (1.0 + dp) + z, 300.0 * (1.0 + dT) + z)
    else:
        # Internal energy on the fluid's own datum, centred in the fit box
        block.set_rho_u(rho_real * (1.0 + dp) + z, 4.0e5 * dT + z)

    d_wall = np.minimum(span, 1.0 - span)
    bl = np.minimum(d_wall / 0.12, 1.0) ** (1.0 / 7.0)
    wake = 1.0 - deficit * np.exp(-(((pitch - 0.4) / 0.07) ** 2))
    V = Ma * block.a * bl * wake + z
    yaw = np.radians(
        yaw_deg + 8.0 * (span - 0.5) + 10.0 * (1.0 - bl) + 4.0 * (1.0 - wake) + z
    )
    beta = beta0 + np.radians(6.0 * (span - 0.5) + z)
    Vm = V * np.cos(yaw)
    block.set_Vx(Vm * np.cos(beta))
    block.set_Vr(Vm * np.sin(beta))
    block.set_Vt(V * np.sin(yaw))
    return block[:, 0, :]


def _check_realistic_mix(cut, monkeypatch):
    """Mix out `cut`, check the physics, and return the mixed Mach number.

    Checks the mixed-out state carries the cut's five flows, to a tenth of the
    dynamic tolerance mix_out itself converges to, or where that is below
    float32 resolution, as at low Mach, to a few roundings of the gross flow
    over the faces; that mixing generates entropy over
    the mass average; that the flow leaves through the cut; and that the line
    search gets there in a handful of Newton steps, as the fixed relaxation
    it replaced took over a hundred.
    """
    from ember import perturbation

    n_jac = [0]
    flux_to_conserved = perturbation.flux_to_conserved

    def counted(block):
        n_jac[0] += 1
        return flux_to_conserved(block)

    monkeypatch.setattr(average.perturbation, "flux_to_conserved", counted)
    mix = average.mix_out(cut)
    assert n_jac[0] <= 12

    # The cut's flows and area summed in float64, a reference free of the
    # few ulps of float32 summation noise the floor below is set against
    face_flow = average._dot_conserved(
        average._flux_face_nd(cut), cut.dA_quad_nd, axes=()
    )
    flow = np.sum(face_flow, axis=(0, 1), dtype=np.float64)
    A = np.sum(cut.dA_quad_nd, axis=(0, 1), dtype=np.float64)
    flow_mix = average._dot_conserved(
        average._flux_point_nd(mix)[:2, :].astype(np.float64), A[:2], axes=()
    )
    rho, V = float(mix.rho_nd), float(mix.V_nd)
    scale = np.array(
        [rho * V, rho * V**2, rho * V**2, rho * V**2 * cut.r_mid_nd, rho * V**3]
    ) * np.linalg.norm(A[:2])
    floor = 4.0 * np.finfo(np.float32).eps * np.sum(np.abs(face_flow), axis=(0, 1))
    np.testing.assert_array_less(
        np.abs(flow - flow_mix), np.maximum(1e-5 * scale, floor)
    )

    assert float(mix.s) > float(average.mass_average(cut.s, cut))

    chi = np.arctan2(A[1], A[0])
    assert float(mix.Vx) * np.cos(chi) + float(mix.Vr) * np.sin(chi) > 0.0
    return float(mix.Vm / mix.a)


@pytest.mark.parametrize("pitch_deg", [0.0, 30.0, 60.0, 90.0])
@pytest.mark.parametrize("Ma", [0.3, 0.7, 0.9, 1.6])
@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_realistic(fluid_name, Ma, pitch_deg, monkeypatch):
    """A blade-row exit traverse mixes out conservatively at any pitch angle.

    At a yaw of 40 degrees the free stream is meridionally subsonic up to
    Ma=0.9 and supersonic at Ma=1.6, and the mixed-out state stays on the
    branch of the cut it came from.
    """
    cut = _realistic_cut(fluid_name, Ma, pitch_deg)
    Mam = _check_realistic_mix(cut, monkeypatch)
    assert (Mam > 1.0) == (Ma * np.cos(np.radians(40.0)) > 1.0)


@pytest.mark.parametrize(
    "Ma, yaw_deg, deficit, pitch_deg",
    [
        (0.05, 75.0, 0.8, 0.0),  # Low speed, high yaw: the residual is tiny
        (0.005, 75.0, 0.8, 0.0),  # Below float32 resolution of the dynamic scales
        (0.95, 0.0, 0.8, 90.0),  # Deep wake through a radial cut
        (1.5, 70.0, 0.6, 30.0),  # Supersonic, but meridionally subsonic
        (1.3, 0.0, 0.6, 0.0),  # Supersonic through the cut, deep wake
        (3.0, 20.0, 0.6, 60.0),  # Strongly supersonic
    ],
)
@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_realistic_hard(
    fluid_name, Ma, yaw_deg, deficit, pitch_deg, monkeypatch
):
    """Deep wakes, high yaw and extremes of Mach number mix out too.

    The Ma=0.05 case failed to converge under the fixed relaxation the line
    search replaced, and at Ma=0.005 the dynamic tolerance alone is finer
    than float32 can resolve the pressure-dominated momentum flow.
    """
    cut = _realistic_cut(fluid_name, Ma, pitch_deg, yaw_deg=yaw_deg, deficit=deficit)
    Mam = _check_realistic_mix(cut, monkeypatch)
    assert (Mam > 1.0) == (Ma * np.cos(np.radians(yaw_deg)) > 1.0)


def _shear_cut(fluid_name, Ma_fast, Ma_slow, **kwargs):
    """An axial cut carrying two uniform streams side by side over the pitch.

    Static state as for :func:`_realistic_cut`, no boundary layers, and no
    yaw, so a strong shear layer whose supersonic mixed-out state can fall
    below the entropy of the streams. `kwargs` go to :func:`_realistic_cut`.
    """
    cut = _realistic_cut(fluid_name, 1.0, 0.0, yaw_deg=0.0, deficit=0.0, **kwargs)
    pitch = np.linspace(0.0, 1.0, cut.shape[1])[None, :] + 0.0 * cut.x
    Ma = np.where(pitch < 0.5, Ma_fast, Ma_slow)
    cut.set_Vx(Ma * cut.a)
    cut.set_Vr(0.0 * cut.a)
    cut.set_Vt(0.0 * cut.a)
    return cut


def _Ma_normal(block, cut):
    """Mach number through the cut of a state or of the cut's own nodes."""
    A = average.total_area(cut)[:2]
    n = A / np.linalg.norm(A)
    return (block.Vx * n[0] + block.Vr * n[1]) / block.a


def _perfect_gas_roots(cut):
    """Both constant-area mixed-out states of a perfect-gas cut, analytically.

    Through the cut, per unit area, the mass flux m = rho Vn and normal
    impulse In = rho Vn^2 + p are fixed, as are the velocities along the cut
    and in theta and the stagnation enthalpy. With p = rho (g - 1)/g h, a
    quadratic in the velocity through the cut,

        (g + 1)/(2 g) m Vn^2 - In Vn + (g - 1)/g m h' = 0,

    with h' the stagnation enthalpy less the kinetic energy along the cut
    and in theta. Returns the (subsonic, supersonic) pair of Mach numbers
    through the cut and entropies, or None if the cut is choked.
    """
    g, cp = 1.4, 1005.0
    A = average.total_area(cut)[:2]
    F = average.flow_conserved(cut)
    An = np.linalg.norm(A)
    n = A / An
    t = np.array([-n[1], n[0]])
    r = np.sqrt(np.mean(np.array([cut.r.min(), cut.r.max()]) ** 2))
    m = F[0] / An
    In = (F[1] * n[0] + F[2] * n[1]) / An
    Vs = (F[1] * t[0] + F[2] * t[1]) / An / m
    Vt = F[3] / F[0] / r

    # Enthalpy is on the fluid's datum; shift to h = cp T for the quadratic
    ref = Block()
    ref.set_fluid(cut.fluid)
    ref.set_P_T(1e5, 300.0)
    h = F[4] / F[0] - 0.5 * (Vs**2 + Vt**2) - (float(ref.h) - cp * 300.0)

    a, b, c = (g + 1.0) / (2.0 * g) * m, -In, (g - 1.0) / g * m * h
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    out = []
    for Vn in ((-b - np.sqrt(disc)) / (2.0 * a), (-b + np.sqrt(disc)) / (2.0 * a)):
        rho, p = m / Vn, In - m * Vn
        state = Block()
        state.set_fluid(cut.fluid)
        state.set_P_T(p, p / rho / (cp * (g - 1.0) / g))
        out.append((Vn / np.sqrt(g * p / rho), float(state.s)))
    return out


@pytest.mark.parametrize(
    "Ma, deficit, supersonic",
    [
        (0.9, 0.35, False),  # Subsonic, its supersonic root lowers entropy
        (1.0, 0.35, False),  # Subsonic, though its supersonic root would not
        (1.05, 0.35, False),  # Mostly supersonic, but mass-averaged subsonic
        (1.1, 0.35, True),  # Mass-averaged supersonic: the mean guess was not
        (1.1, 0.6, True),
        (1.5, 0.35, True),
        (2.0, 0.6, True),
    ],
)
def test_mix_out_branch_matches_analytic_root(Ma, deficit, supersonic):
    """A transonic perfect-gas traverse mixes out to the root the rule names.

    The branch is that of the mass-averaged Mach number through the cut. At
    Ma=1.1 the unweighted mean of the nodes, which once chose the branch, is
    subsonic though the mass average is not, and the subsonic root it gave
    over-states the mixing loss.
    """
    cut = _realistic_cut("perfect", Ma, 0.0, yaw_deg=0.0, deficit=deficit)
    Ma_cut = float(average.mass_average(_Ma_normal(cut, cut), cut))
    assert (Ma_cut > 1.0) == supersonic

    mix = average.mix_out(cut)
    (Ma_sub, s_sub), (Ma_sup, s_sup) = _perfect_gas_roots(cut)
    Ma_expect, s_expect = (Ma_sup, s_sup) if supersonic else (Ma_sub, s_sub)
    assert float(_Ma_normal(mix, cut)) == pytest.approx(Ma_expect, abs=1e-3)
    assert float(mix.s) == pytest.approx(s_expect, abs=1e-2)


@pytest.mark.parametrize(
    "Ma_fast, Ma_slow, supersonic",
    [
        (1.6, 1.6, True),  # Uniform: mixes out to itself, the reversible limit
        (2.0, 0.5, True),
        (1.3, 0.7, True),
        (1.2, 0.9, True),
        (2.0, 0.2, False),  # Supersonic root lowers entropy: must shock
        (1.5, 0.3, False),
    ],
)
@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_shear_layer_branch(fluid_name, Ma_fast, Ma_slow, supersonic):
    """A supersonic shear layer mixes out supersonic only if entropy allows.

    Every case is mass-averaged supersonic. Where the slow stream is slow
    enough, the supersonic state that carries the flows would be faster than
    either stream and lower the entropy, which mixing cannot do; the flow
    must shock, and the subsonic state is taken. The perfect gas is checked
    against the analytic roots, the real gas against the rule itself.
    """
    cut = _shear_cut(fluid_name, Ma_fast, Ma_slow)
    assert float(average.mass_average(_Ma_normal(cut, cut), cut)) > 1.0

    mix = average.mix_out(cut)
    Ma_mix = float(_Ma_normal(mix, cut))
    assert (Ma_mix > 1.0) == supersonic

    # Mixing never lowers the entropy, to round-off in the uniform case
    s_cut = float(average.mass_average(cut.s, cut))
    assert float(mix.s) > s_cut - 1e-4 * float(mix.Rgas)

    if fluid_name == "perfect":
        (Ma_sub, s_sub), (Ma_sup, s_sup) = _perfect_gas_roots(cut)
        assert Ma_mix == pytest.approx(Ma_sup if supersonic else Ma_sub, abs=1e-3)
        assert (s_sup >= s_cut - 1e-4 * float(mix.Rgas)) == supersonic


@pytest.mark.parametrize("Ma", [1.1, 1.15, 1.2])
@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_branch_independent_of_clustering(fluid_name, Ma):
    """Packing the spanwise nodes into the boundary layers keeps the branch.

    The mixed-out state once took the branch of an unweighted mean over the
    nodes, which clustering weights towards the slow flow at the walls: the
    same flow at Ma=1.15 mixed out supersonic on a uniform grid and subsonic
    on a clustered one. The mixed Mach number still moves with clustering,
    as the boundary layers are better resolved, but not across sonic.
    """
    Ma_mix = []
    for cluster in (0.0, 1.5, 2.5, 3.5):
        cut = _realistic_cut(fluid_name, Ma, 0.0, yaw_deg=0.0, cluster=cluster)
        Ma_mix.append(float(_Ma_normal(average.mix_out(cut), cut)))
    assert min(Ma_mix) > 1.0
    assert max(Ma_mix) - min(Ma_mix) < 0.1


def test_mix_out_choked_raises():
    """A sonic cut, slightly non-uniform, has no mixed-out state at constant
    area, and the error says it is choked rather than merely unconverged.

    The perfect-gas quadratic confirms there is no root. Choking is a narrow
    case: two streams either side of sonic each keep a root, as does the
    real gas here with its own ripple in the static state.
    """
    cut = _realistic_cut("perfect", 1.0, 0.0, yaw_deg=0.0, deficit=0.0)
    cut.set_Vx(cut.a)
    cut.set_Vr(0.0 * cut.a)
    cut.set_Vt(0.0 * cut.a)
    assert _perfect_gas_roots(cut) is None
    with pytest.raises(RuntimeError, match="choked"):
        average.mix_out(cut)


@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_area_ratio_supersonic(fluid_name):
    """The isentropic area change of a supersonic mixed-out state stays
    supersonic: expanding accelerates it, contracting decelerates it towards
    sonic, and contracting below the sonic area ratio chokes it.

    Mass flux scales as 1/AR, and stagnation enthalpy, entropy and swirl are
    held, as for the subsonic branch.
    """
    cut = _realistic_cut(fluid_name, 1.6, 20.0, yaw_deg=20.0, rho_real=25.0)
    mix = average.mix_out(cut)
    Mam = float(mix.Vm / mix.a)
    assert Mam > 1.2

    for AR, faster in ((1.1, True), (0.97, False)):
        mix_AR = average.mix_out(cut, AR=AR)
        Mam_AR = float(mix_AR.Vm / mix_AR.a)
        assert Mam_AR > 1.0
        assert (Mam_AR > Mam) == faster
        np.testing.assert_allclose(
            mix_AR.rho * mix_AR.Vm, mix.rho * mix.Vm / AR, rtol=1e-4
        )
        np.testing.assert_allclose(mix_AR.ho, mix.ho, rtol=1e-5)
        np.testing.assert_allclose(mix_AR.s, mix.s, atol=1e-2)
        np.testing.assert_allclose(mix_AR.Vt, mix.Vt, rtol=1e-5)
        np.testing.assert_allclose(mix_AR.Beta, mix.Beta, atol=1e-3)

    with pytest.raises(RuntimeError, match="chok"):
        average.mix_out(cut, AR=0.5)


def test_streamtube_end_on_a_node():
    """An end landing within round-off of a node is put on it, so the stream tube
    has no sliver strip of faces with next to no area, and carries its flow.
    """
    cut = _sheared_cut()
    dm = np.asarray(average.flow_mass(cut, axes=(1,)), dtype=float)
    psi = np.cumsum(dm) / dm.sum()
    lo = float(psi[9]) * (1.0 + 1e-13)
    tube = average.streamtube(cut, lo, 0.8)

    dr = np.diff(tube.r[:, 0])
    assert np.min(np.abs(dr)) > 1e-3 * np.median(np.abs(dr))
    assert _tube_fraction(cut, lo, 0.8) == pytest.approx(0.8 - lo, rel=1e-6)


@pytest.mark.parametrize(
    "structured, axes", [(True, None), (True, (0,)), (True, (1,)), (False, None)]
)
@pytest.mark.parametrize("func", [average.mass_average, average.area_average])
def test_average_stacked_fields(func, structured, axes):
    """Fields stacked on trailing axes average as they do one by one, for full
    and partial averages, on structured and unstructured cuts, with the
    trailing axes kept last and in their own shape. They agree to float32
    round-off on the scale of each field, as summing along a strided axis
    adds in a different order."""
    from ember.unstructured import UnstructuredBlock

    cut = _realistic_cut("perfect", 0.7, 30.0)
    if not structured:
        cut = UnstructuredBlock.from_structured(cut)
    nodes = cut.nodes if not structured else cut
    fields = [nodes.ho, nodes.s, nodes.P, nodes.Vt]
    one_by_one = np.stack([func(f, cut, axes=axes) for f in fields], axis=-1)

    scale = np.array([np.max(np.abs(f)) for f in fields])

    stacked = func(np.stack(fields, axis=-1), cut, axes=axes)
    assert stacked.shape == one_by_one.shape
    assert np.max(np.abs(stacked - one_by_one) / scale) < 4e-6

    # Any trailing shape, not only a single axis
    grid = np.stack(fields, axis=-1).reshape(fields[0].shape + (2, 2))
    grid_avg = func(grid, cut, axes=axes)
    assert grid_avg.shape == one_by_one.shape[:-1] + (2, 2)
    np.testing.assert_array_equal(grid_avg.reshape(stacked.shape), stacked)


def _annulus_plane(x_wave=0.0, x_ramp=0.0, lean=0.0, x_noise=0.0, nk=41):
    """An i-plane of an annular block, one blade pitch round, with uniform
    flow through it. Its x varies round the pitch by a sine wave of
    amplitude `x_wave`, a ramp of `x_ramp` over the pitch, and random noise
    of `x_noise`; its grid lines lean `lean` pitches round from hub to casing.
    """
    Nb = 31
    pitch = 2.0 * np.pi / Nb
    shape = (5, 9, nk)
    xrt = util.linmesh3((0.0, 0.1), (0.3, 0.34), (0.0, pitch), shape)
    q = xrt[..., 2] / pitch
    span = (xrt[..., 1] - 0.3) / 0.04
    xrt[..., 2] += lean * pitch * span
    xrt[..., 0] += x_wave * np.sin(2.0 * np.pi * q) + x_ramp * q
    xrt[..., 0] += x_noise * np.random.default_rng(1).standard_normal(shape)

    block = Block(shape=shape)
    block.set_Nb(Nb)
    block.set_xrt(xrt)
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    block.set_P_T(1e5, 300.0)
    block.set_Vx(100.0)
    block.set_Vr(0.0)
    block.set_Vt(50.0)
    return block[2]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(x_wave=5e-3),  # Cancels round the pitch: zero total theta area
        dict(x_wave=5e-4),
        dict(x_ramp=1e-3),  # A tilted plane, theta area all one sign
    ],
)
@pytest.mark.parametrize("triangulated", [False, True])
def test_mix_out_refuses_cut_not_of_revolution(kwargs, triangulated):
    """A cut whose faces have area in theta is not a surface of revolution,
    and is refused, even when that area cancels round the pitch as a wavy
    cut's does. Its theta faces carry flow no uniform state can."""
    from ember.unstructured import UnstructuredBlock

    cut = _annulus_plane(**kwargs)
    if triangulated:
        cut = UnstructuredBlock.from_structured(cut)
    with pytest.raises(ValueError, match="not a surface of revolution"):
        average.mix_out(cut)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(lean=1.5),  # Grid lines lean round the annulus: still of revolution
        dict(x_noise=1e-7),  # float32 noise in x on a fine pitchwise mesh
    ],
)
@pytest.mark.parametrize("triangulated", [False, True])
def test_mix_out_accepts_surface_of_revolution(kwargs, triangulated):
    """A surface of revolution mixes out, whichever way round the annulus its
    grid lines lean, and with float32 noise in its node positions. A flow of
    uniform velocity mixes out to the same Vx and pressure, and to its
    mass-averaged angular momentum: uniform Vt over the span is not uniform
    r Vt."""
    from ember.unstructured import UnstructuredBlock

    cut = _annulus_plane(nk=161, **kwargs)
    if triangulated:
        cut = UnstructuredBlock.from_structured(cut)
    mix = average.mix_out(cut)
    nodes = cut.nodes if triangulated else cut
    rVt = float(average.mass_average(nodes.r * nodes.Vt, cut))
    np.testing.assert_allclose([float(mix.Vx), float(mix.P)], [100.0, 1e5], rtol=1e-4)
    np.testing.assert_allclose(float(mix.r * mix.Vt), rVt, rtol=1e-4)


def _half_shear_cut(fluid_name, **kwargs):
    """A shear layer, Ma 2.0 beside 0.2, in the lower half of the span only;
    Ma 2.0 beside 1.8 in the upper half. Mixed over the pitch, the lower
    strips must shock and the upper ones stay supersonic."""
    cut = _shear_cut(fluid_name, 2.0, 0.2, **kwargs)
    span = np.linspace(0.0, 1.0, cut.shape[0])[:, None] + 0.0 * cut.x
    pitch = np.linspace(0.0, 1.0, cut.shape[1])[None, :] + 0.0 * cut.x
    cut.set_Vx(np.where(pitch < 0.5, 2.0, np.where(span < 0.5, 0.2, 1.8)) * cut.a)
    return cut


# The reference mixes out every strip alone, one scalar solve each, so the
# strip tests use a coarser cut than the default. The wake still spans
# several nodes and the boundary layers still leave subsonic wall strips.
STRIP_GRID = {"n_span": 17, "n_pitch": 21}


def _slices(cut, axes, **kwargs):
    """Mix out each strip of `cut` on its own, as a 2D cut one face wide."""
    if axes == (1,):
        strips = [cut[i : i + 2, :] for i in range(cut.shape[0] - 1)]
    else:
        strips = [cut[:, j : j + 2] for j in range(cut.shape[1] - 1)]
    return [average.mix_out(strip, **kwargs) for strip in strips]


def _assert_matches_slices(mix, ref):
    """Strip states agree with those mixed out alone, to float32 round-off
    on the scale of each conserved variable, and on the same branch."""
    ref_c = np.stack([m.conserved for m in ref])
    assert mix.shape == (len(ref),)
    scale = np.max(np.abs(ref_c), axis=0)
    scale[scale == 0.0] = 1.0
    assert np.max(np.abs(mix.conserved - ref_c) / scale) < 5e-5
    Mam_ref = np.array([float(m.Vm / m.a) for m in ref])
    np.testing.assert_array_equal(mix.Vm / mix.a > 1.0, Mam_ref > 1.0)
    for name in ("x", "r", "t"):
        np.testing.assert_allclose(
            getattr(mix, name), [float(getattr(m, name)) for m in ref], rtol=1e-6
        )


@pytest.mark.parametrize(
    "case, axes",
    [
        ("subsonic", (1,)),
        ("subsonic", (0,)),  # Across the pitch: one state per pitchwise strip
        ("transonic", (1,)),  # Supersonic but for the boundary layers
        ("radial", (1,)),
        ("half_shear", (1,)),  # Some strips shock, some stay supersonic
    ],
)
@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_axes_matches_slices(fluid_name, case, axes):
    """Strips mixed out together match each mixed out alone, as a cut one
    face wide: the same states, on the same branches, at the same places.
    One solve serves every strip, each with its own line search and branch."""
    cut = {
        "subsonic": lambda: _realistic_cut(fluid_name, 0.7, 30.0, **STRIP_GRID),
        "transonic": lambda: _realistic_cut(
            fluid_name, 1.15, 0.0, yaw_deg=0.0, **STRIP_GRID
        ),
        "radial": lambda: _realistic_cut(fluid_name, 0.7, 90.0, **STRIP_GRID),
        "half_shear": lambda: _half_shear_cut(fluid_name, **STRIP_GRID),
    }[case]()
    mix = average.mix_out(cut, axes=axes)
    _assert_matches_slices(mix, _slices(cut, axes))
    if case == "half_shear":
        Mam = mix.Vm / mix.a
        assert np.any(Mam > 1.0) and np.any(Mam < 1.0)


@pytest.mark.parametrize("fluid_name", ["perfect", "real"])
def test_mix_out_axes_area_ratio_matches_slices(fluid_name):
    """The isentropic area change is taken strip by strip, each on its own
    meridional branch, as for each strip mixed out alone."""
    cut = _realistic_cut(
        fluid_name, 1.15, 0.0, yaw_deg=0.0, rho_real=25.0, **STRIP_GRID
    )
    mix = average.mix_out(cut, AR=1.05, axes=(1,))
    Mam = mix.Vm / mix.a
    assert np.any(Mam > 1.0) and np.any(Mam < 1.0)
    _assert_matches_slices(mix, _slices(cut, (1,), AR=1.05))


def test_mix_out_axes_choked_strip_raises():
    """A strip with no mixed-out state raises, naming it, though every other
    strip has one: across the pitch of a shear layer, the strip straddling
    the step between the streams is choked."""
    cut = _shear_cut("perfect", 2.0, 0.2)
    with pytest.raises(
        RuntimeError,
        match=r"(?s)states \[19\] of 40.*Ma=1\.004, so they are probably choked",
    ):
        average.mix_out(cut, axes=(0,))


def test_mix_out_axes_whole_cut():
    """Mixing over both face axes is the default whole-cut mix-out, a 0D
    block."""
    cut = _realistic_cut("perfect", 0.7, 30.0)
    mix = average.mix_out(cut, axes=(0, 1))
    assert mix.shape == ()
    np.testing.assert_array_equal(mix.conserved, average.mix_out(cut).conserved)


def test_mix_out_axes_unstructured_refused():
    """An unstructured cut has no strips to mix out one by one."""
    from ember.unstructured import UnstructuredBlock

    cut = UnstructuredBlock.from_structured(_realistic_cut("perfect", 0.7, 30.0))
    with pytest.raises(ValueError, match="unstructured"):
        average.mix_out(cut, axes=(0,))


def _rotating_uniform_cut():
    """An oblique annular cut through uniform flow in a rotating frame, with
    every velocity component nonzero, so every flux term is exercised."""
    shape = (9, 11)
    s, q = np.meshgrid(
        np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij"
    )
    block = Block(shape=shape)
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    block.set_x(0.1 + 0.02 * s)
    block.set_r(0.3 + 0.04 * s)
    block.set_t(0.2 * q)
    block.set_Omega(300.0)
    block.set_P_T(np.full(shape, 1.5e5), np.full(shape, 350.0))
    block.set_Vx(np.full(shape, 100.0))
    block.set_Vr(np.full(shape, 30.0))
    block.set_Vt(np.full(shape, 60.0))
    return block


@pytest.mark.parametrize("triangulated", [False, True])
def test_flux_face_of_uniform_cut_is_its_state(triangulated):
    """On a cut of uniform state, the face flux, a product of face averages,
    is the flux of that state on its own at the face's radius, which r Vt and
    the pressure terms of angular momentum and rotating energy carry."""
    from ember.unstructured import UnstructuredBlock

    cut = _rotating_uniform_cut()
    if triangulated:
        cut = UnstructuredBlock.from_structured(cut)
    flux_face = average._flux_face_nd(cut)

    # The same state, set afresh at the radius of each face
    r_face = average._node_to_face(average._flow(cut).r, cut)
    states = Block(shape=r_face.shape)
    states.set_fluid(average._flow(cut).fluid)
    states.set_Omega(300.0)
    states.set_x(np.zeros(r_face.shape))
    states.set_r(r_face)
    states.set_t(np.zeros(r_face.shape))
    states.set_P_T(np.full(r_face.shape, 1.5e5), np.full(r_face.shape, 350.0))
    states.set_Vx(np.full(r_face.shape, 100.0))
    states.set_Vr(np.full(r_face.shape, 30.0))
    states.set_Vt(np.full(r_face.shape, 60.0))
    np.testing.assert_allclose(flux_face, average._flux_point_nd(states), rtol=2e-6)


@pytest.mark.parametrize("triangulated", [False, True])
def test_face_mass_flow_is_flux_mass_column(triangulated):
    """The mass flow flow_mass integrates, formed alone with no equation of
    state, is the mass column of the full flux tensor in SI."""
    from ember.unstructured import UnstructuredBlock

    cut = _realistic_cut("perfect", 0.7, 30.0)
    if triangulated:
        cut = UnstructuredBlock.from_structured(cut)
    full = util.dot(
        average._flux_face_nd(cut)[..., 0] * average._flux_ref(cut)[0],
        average._get_dA(cut),
    )
    np.testing.assert_allclose(
        average._face_mass_flow(cut), full, rtol=1e-5, atol=1e-12
    )


def test_flux_face_refuses_3d():
    """A 3D block is not a cut and has no faces to take fluxes on."""
    block = Block(shape=(3, 3, 3))
    with pytest.raises(ValueError, match="structured 2D"):
        average._flux_face_nd(block)
