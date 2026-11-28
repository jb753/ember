"""Flux computation and boundary condition application using Fortran kernels.

This module provides high-performance flux calculations for finite volume CFD simulations
using Fortran-accelerated routines. Functions compute inviscid fluxes using Roe's approximate
Riemann solver, viscous fluxes with gradient-based stress and heat transfer terms, and
artificial dissipation for numerical stability. The module handles boundary condition
enforcement for walls, inlets, outlets, and periodic patches, including specialized treatment
for wall distance calculations and wall friction models. Key utilities include classification
of patch types for different physical treatments (impermeable walls vs frictionless boundaries)
and efficient batch processing of multi-block grids. All flux routines are optimized for
structured grids in polar coordinates and support both 2D and 3D domains.
"""

import numpy as np

from ember.unstructured import UnstructuredBlock

f32 = np.float32


def _flow(block):
    """The :class:`~ember.block.Block` holding the flow of `block`.

    That is the nodes of an :class:`~ember.unstructured.UnstructuredBlock`,
    and a structured block itself.
    """
    return block.nodes if isinstance(block, UnstructuredBlock) else block


def flux_ref(block):
    r"""Reference scales of the five conserved-flux columns, shape (5,).

    The dimensional flux tensor is the nondimensional one scaled column by
    column, with no per-element work, because the reference scales satisfy
    :math:`p_\mathrm{ref} = \rho_\mathrm{ref} V_\mathrm{ref}^2` and
    :math:`u_\mathrm{ref} = V_\mathrm{ref}^2` (see :mod:`ember.fluid`)::

        get_flux(block) == get_flux_nd(block) * flux_ref(block)

    so the ``_nd`` functions carry the implementations and their dimensional
    counterparts are one-line wrappers over them.
    """
    flow = _flow(block)
    rhoV_ref = flow.fluid.rhoV_ref
    V_ref = flow.fluid.V_ref
    return np.array(
        [
            rhoV_ref,
            rhoV_ref * V_ref,
            rhoV_ref * V_ref,
            rhoV_ref * V_ref * flow.L_ref,
            rhoV_ref * V_ref**2,
        ],
        dtype=f32,
    )


def get_flux_node_nd(block):
    """Calculate nondimensional flux for 0D/1D blocks using pure Python.

    For blocks without face areas, computes flux vector at nodes. See
    :func:`flux_ref` for the scaling to dimensional units.

    Parameters
    ----------
    block : Block
        The block to calculate fluxes for (ndim 0 or 1)

    Returns
    -------
    Array
        0D blocks: (3, 5) - flux vector [x, r, t] × [rho, rhoVx, rhoVr, rhorVt, rhoe]
        1D blocks: (ni-1, 3, 5) - flux at each i-face
    """
    if block.ndim > 1:
        raise ValueError(f"get_flux_node_nd only for 0D/1D blocks, got {block.ndim}D")

    # Compute mass flux vector at nodes: rho * V
    mass_flux = block.Vxrt_nd * block.rho_nd[..., None]  # Shape: (..., 3)

    # Conserved variables per unit mass at nodes
    cons_per_mass = np.stack(
        (
            np.ones_like(block.rho_nd),  # mass per unit mass
            block.Vxrt_nd[..., 0],  # axial momentum per unit mass
            block.Vxrt_nd[..., 1],  # radial momentum per unit mass
            block.Vxrt_nd[..., 2] * block.r_nd,  # angular momentum per unit mass
            block.ho_nd,  # stagnation enthalpy (energy per unit mass)
        ),
        axis=-1,
    )  # Shape: (..., 5)

    if block.ndim == 0:
        # For 0D: the flux at the single point
        flux = get_flux_point_nd(block)

    else:  # ndim == 1
        # For 1D: compute flux at each i-face by averaging adjacent nodes
        mass_flux_avg = (mass_flux[:-1] + mass_flux[1:]) / 2  # (ni-1, 3)
        cons_per_mass_avg = (cons_per_mass[:-1] + cons_per_mass[1:]) / 2  # (ni-1, 5)

        # flux[i-face, direction, conserved_var]
        flux = mass_flux_avg[..., None] * cons_per_mass_avg[:, None, :]  # (ni-1, 3, 5)

        # Add pressure contributions (averaged at faces)
        P_avg = (block.P_nd[:-1] + block.P_nd[1:]) / 2  # (ni-1,)
        r_avg = (block.r_nd[:-1] + block.r_nd[1:]) / 2  # (ni-1,)
        flux[:, 0, 1] += P_avg  # x-momentum flux
        flux[:, 1, 2] += P_avg  # r-momentum flux
        flux[:, 2, 3] += P_avg * r_avg  # angular momentum flux
        flux[:, 2, 4] += block.Omega_nd * r_avg * P_avg  # energy flux

    return flux


def get_flux_point_nd(block):
    """Nondimensional flux tensor at every node of a block, shape (..., 3, 5).

    The flux of each nodal state on its own, not averaged onto faces between
    nodes as :func:`get_flux_node_nd` does for a 1D block: what a set of
    uniform states, such as the mixed-out states of
    :func:`ember.average.mix_out`, carry through a face. Any block shape.
    """
    V = block.Vxrt_nd
    rho, r, P = block.rho_nd, block.r_nd, block.P_nd
    cons_per_mass = np.stack(
        (np.ones_like(rho), V[..., 0], V[..., 1], V[..., 2] * r, block.ho_nd),
        axis=-1,
    )
    flux = (V * rho[..., None])[..., :, None] * cons_per_mass[..., None, :]
    flux[..., 0, 1] += P
    flux[..., 1, 2] += P
    flux[..., 2, 3] += P * r
    flux[..., 2, 4] += block.Omega_nd * r * P
    return flux


def get_flux_quad_nd(block):
    """Calculate nondimensional flux for 2D structured quadrilateral blocks.

    Computes flux at cell centers by averaging from corner nodes. See
    :func:`flux_ref` for the scaling to dimensional units.

    Parameters
    ----------
    block : Block
        The block to calculate fluxes for (ndim 2, structured)

    Returns
    -------
    Array
        Shape (ni-1, nj-1, 3, 5) - flux at each quad cell
    """
    if isinstance(block, UnstructuredBlock):
        raise ValueError(
            "get_flux_quad_nd only for structured blocks, use get_flux_tri_nd for unstructured"
        )
    if block.ndim != 2:
        raise ValueError(f"get_flux_quad_nd only for 2D blocks, got {block.ndim}D")

    # Compute mass flux vector at nodes: rho * V
    mass_flux = block.Vxrt_nd * block.rho_nd[..., None]  # Shape: (ni, nj, 3)

    # Conserved variables per unit mass at nodes
    cons_per_mass = np.stack(
        (
            np.ones_like(block.rho_nd),  # mass per unit mass
            block.Vxrt_nd[..., 0],  # axial momentum per unit mass
            block.Vxrt_nd[..., 1],  # radial momentum per unit mass
            block.Vxrt_nd[..., 2] * block.r_nd,  # angular momentum per unit mass
            block.ho_nd,  # stagnation enthalpy (energy per unit mass)
        ),
        axis=-1,
    )  # Shape: (ni, nj, 5)

    # Average from 4 corner nodes to cell centers
    # For a quad with corners (i,j), (i+1,j), (i,j+1), (i+1,j+1)
    mass_flux_avg = (
        mass_flux[:-1, :-1]
        + mass_flux[1:, :-1]
        + mass_flux[:-1, 1:]
        + mass_flux[1:, 1:]
    ) / 4  # (ni-1, nj-1, 3)

    cons_per_mass_avg = (
        cons_per_mass[:-1, :-1]
        + cons_per_mass[1:, :-1]
        + cons_per_mass[:-1, 1:]
        + cons_per_mass[1:, 1:]
    ) / 4  # (ni-1, nj-1, 5)

    # Compute flux tensor
    # flux[i, j, direction, conserved_var]
    flux = (
        mass_flux_avg[..., None] * cons_per_mass_avg[..., None, :]
    )  # (ni-1, nj-1, 3, 5)

    # Add pressure contributions (averaged at cell centers)
    P_nd = block.P_nd
    P_avg = (
        P_nd[:-1, :-1] + P_nd[1:, :-1] + P_nd[:-1, 1:] + P_nd[1:, 1:]
    ) / 4  # (ni-1, nj-1)

    r_nd = block.r_nd
    r_avg = (
        r_nd[:-1, :-1] + r_nd[1:, :-1] + r_nd[:-1, 1:] + r_nd[1:, 1:]
    ) / 4  # (ni-1, nj-1)

    flux[:, :, 0, 1] += P_avg  # x-momentum flux
    flux[:, :, 1, 2] += P_avg  # r-momentum flux
    flux[:, :, 2, 3] += P_avg * r_avg  # angular momentum flux
    flux[:, :, 2, 4] += block.Omega_nd * r_avg * P_avg  # energy flux

    return flux


def get_mass_flux(block):
    """Mass-flux vector rho*V at cell centres, shape (..., 3).

    This is exactly ``get_flux(block)[..., 0]`` (the mass column of the full
    conserved-flux tensor) but computed directly, for callers that only need the
    mass flux -- :func:`ember.average.flow_mass` and
    :func:`ember.average.mass_average` on the convergence-logging hot path. For a
    2D structured block it skips the ``cons_per_mass`` stack, the (..., 3, 5)
    outer product and the pressure terms that :func:`get_flux_quad` builds and
    then discards, cutting the allocation and work by ~5x. The face flux is
    bit-identical: the mass column's ``cons_per_mass`` factor is ``ones`` (so its
    4-corner average is exactly 1.0) and the pressure terms only touch the
    momentum/energy columns. Integrated flows agree with
    :func:`ember.average.flow_conserved` only to round-off, as that integrates
    in nondimensional form and scales afterwards.

    Unstructured and 0D/1D blocks fall back to the general
    :func:`get_flux_nd`, which is cold post-processing rather than the logged
    path.
    """
    if not isinstance(block, UnstructuredBlock) and block.ndim == 2:
        # 4-corner average of nodal rho*V onto quad-cell centres.
        mass_flux = block.Vxrt * block.rho[..., None]  # (ni, nj, 3)
        return (
            mass_flux[:-1, :-1]
            + mass_flux[1:, :-1]
            + mass_flux[:-1, 1:]
            + mass_flux[1:, 1:]
        ) / 4  # (ni-1, nj-1, 3)
    return get_flux_nd(block)[..., 0] * _flow(block).fluid.rhoV_ref


def get_flux_tri_nd(block):
    """Calculate nondimensional flux on the faces of an unstructured block.

    Node values are averaged onto each triangular face, as
    :func:`get_flux_quad_nd` averages the corners of a quad. See
    :func:`flux_ref` for the scaling to dimensional units.

    Parameters
    ----------
    block : UnstructuredBlock
        The block to calculate fluxes for.

    Returns
    -------
    Array
        Shape (n_face, 3, 5) - flux at each face
    """
    if not isinstance(block, UnstructuredBlock):
        raise ValueError(
            "get_flux_tri_nd only for unstructured blocks, use get_flux_quad_nd for structured"
        )

    # Compute mass flux at nodes
    nodes = block.nodes
    mass_flux = nodes.Vxrt_nd * nodes.rho_nd[..., None]

    # Conserved variables per unit mass at nodes
    cons_per_mass = np.stack(
        (
            np.ones_like(nodes.rho_nd),  # mass per unit mass
            nodes.Vxrt_nd[..., 0],  # axial momentum per unit mass
            nodes.Vxrt_nd[..., 1],  # radial momentum per unit mass
            nodes.Vxrt_nd[..., 2] * nodes.r_nd,  # angular momentum per unit mass
            nodes.ho_nd,  # energy per unit mass
        ),
        axis=-1,
    )

    # Face-averaged mass flux and conserved quantities per unit mass
    mass_flux_avg = block._to_faces(mass_flux)  # (n_face, 3)
    cons_per_mass_avg = block._to_faces(cons_per_mass)  # (n_face, 5)

    # Compute flux by broadcasting and multiplying
    flux = mass_flux_avg[..., None] * cons_per_mass_avg[:, None, :]

    # Add pressure contributions
    p_avg = block._to_faces(nodes.P_nd)  # (n_face,)
    r_avg = block._to_faces(nodes.r_nd)  # (n_face,)
    flux[:, 0, 1] += p_avg  # x-momentum flux
    flux[:, 1, 2] += p_avg  # r-momentum flux
    flux[:, 2, 3] += p_avg * r_avg  # angular momentum flux (with radius factor)
    flux[:, 2, 4] += nodes.Omega_nd * r_avg * p_avg  # energy flux (with rotation)

    return flux


def get_flux_nd(block):
    """Calculate nondimensional flux for 0D, 1D, or 2D blocks using pure Python.

    Dispatcher that delegates to appropriate pure Python implementation based on
    block dimensionality, structured or unstructured. See :func:`flux_ref` for the scaling
    to dimensional units.

    Parameters
    ----------
    block : Block or UnstructuredBlock
        The block to calculate fluxes for (ndim 0, 1, or 2, or unstructured)

    Returns
    -------
    Array
        0D blocks: (3, 5) - flux vector
        1D blocks: (ni-1, 3, 5) - flux at each i-face
        2D structured: (ni-1, nj-1, 3, 5) - flux at each quad cell
        Unstructured: (n_face, 3, 5) - flux at each face

    Raises
    ------
    ValueError
        If block is 3D (use Fortran implementation via SolverBlock instead)
    """
    # Dispatch to appropriate pure Python implementation
    if isinstance(block, UnstructuredBlock):
        return get_flux_tri_nd(block)
    elif block.ndim == 3:
        raise ValueError(
            "For 3D blocks, use fluxi, fluxj, fluxk directly instead of flux"
        )
    elif block.ndim <= 1:
        return get_flux_node_nd(block)
    else:  # ndim == 2, structured
        return get_flux_quad_nd(block)


def get_flux(block):
    """Calculate dimensional flux for 0D, 1D, or 2D blocks.

    Thin wrapper over :func:`get_flux_nd`, which carries the implementation;
    the flux tensor columns scale by the per-column constants of
    :func:`flux_ref`.

    Parameters
    ----------
    block : Block or UnstructuredBlock
        The block to calculate fluxes for (ndim 0, 1, or 2, or unstructured)

    Returns
    -------
    Array
        Same shapes as :func:`get_flux_nd`, in SI units.
    """
    return get_flux_nd(block) * flux_ref(block)
