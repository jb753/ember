r"""Storage and manipulation of flow field data for a single structured grid block.

This module defines the :class:`Block`, our fundamental data structure for representing flow fields on structured grids with any number of dimensions. The class stores coordinates and conserved quantities, and provides properties for derived quantities such as velocity, stagnation pressure, and Mach number. There is also a store for scalar metadata related to
the entire field, such as reference frame angular velocity. All data flows are managed through setter methods that ensure validity and consistency of the flow field. The class also stores boundary patches to specify simulation boundary conditions in :py:attr:`Block.patches <ember.block.Block.patches>`.

Initialisation
==============

The only required argument to the :class:`Block` constructor is the shape of the structured grid, which may be any number of dimensions::

    from ember.block import Block
    block = Block((ni, nj, nk, ...))  # an ND block

To begin with, an array is allocated to store the raw data only. Storage
for derived quantities is then allocated lazily on first access, and cached for
subsequent calls to save memory. Data and metadata are stored after initialisation using :ref:`block-setters`, and the raw and derived quantities are accessed via attributes such as :attr:`Block.x <ember.block.Block.x>`, :attr:`Block.P <ember.block.Block.P>`, and :attr:`Block.Ma <ember.block.Block.Ma>`.

Indexing and slicing
====================

A :class:`Block` supports numpy-style indexing and slicing over the spatial axes::

    block[i]          # scalar index -- reduces ndim by one
    block[ist:ien]        # slice -- preserves ndim
    block[i, jst:jen, :]     # mixed index tuple for 3D data

Indexing returns a new :class:`Block` instance that shares the same underlying
backing array as the original (a zero-copy view). Writes to the indexing result
are visible in the original and vice versa.

.. _block-equations-of-state:

Equations of state
==================

:class:`Block` does not implement an equation of state itself.  It stores only
the conserved quantities at grid nodes and delegates every thermodynamic
relation to a :mod:`ember.fluid` equation of state attached by
:meth:`Block.set_fluid()`. The block works in terms of density and internal energy, and the fluid performs calculations to convert from other thermodynamic properties as needed.

Reading a thermodynamic property such as static pressure :attr:`Block.P <ember.block.Block.P>` first extracts internal energy :attr:`Block.u <ember.block.Block.u>` from the conserved quantities :attr:`Block.conserved <ember.block.Block.conserved>` by subtracting kinetic energy.
Then, density and internal energy are passed to :py:meth:`ember.fluid.PerfectFluid.get_P` which evaluates the equation of state to calculate pressure. The result is stored in a cache array for repeated use, that is cleared if the underlying conserved data changes. Temperature, entropy, and so on follow this same pattern.

Writing a thermodynamic state is the reverse of reading out a derived property, although by the two-property rule the set methods must take two arguments.
:py:meth:`Block.set_P_T <ember.block.Block.set_P_T>` passes pressure
and temperature to :py:meth:`ember.fluid.PerfectFluid.set_P_T`, which inverts the equation of state to find the corresponding density and internal energy.
:class:`Block` then saves density directly, and updates total energy to reflect the new thermodynamic state while preserving the velocity field.

This works even before any velocity has been set, because a new block starts
with dummy initial values for density, radius, momenta, and energy.
The kinetic energy therefore evaluates to zero on an uninitialised block, and
the thermodynamic round-trip stays consistent once velocities are later supplied.

.. _block-reference-scales:

Reference scales
================

Block non-dimensionalisation follows the scheme described in
:mod:`ember.fluid` with an additional length scale; see :ref:`reference-scales`.
Three base scales are chosen by the user and passed to the working fluid constructor:
:math:`\rho_\mathrm{ref}`, :math:`V_\mathrm{ref}`, and :math:`R_\mathrm{ref}`.
Three derived thermodynamic scales are then formed:
:math:`p_\mathrm{ref} = \rho_\mathrm{ref} V_\mathrm{ref}^2`,
:math:`u_\mathrm{ref} = V_\mathrm{ref}^2`, and
:math:`T_\mathrm{ref} = V_\mathrm{ref}^2 / R_\mathrm{ref}`.
All six are accessible via the attached fluid at :py:attr:`Block.fluid <ember.block.Block.fluid>`.

Spatial coordinates are normalised by a separate reference length
:math:`L_\mathrm{ref}` [m], set via :py:meth:`Block.set_L_ref <ember.block.Block.set_L_ref>` and accessible
as :py:attr:`Block.L_ref <ember.block.Block.L_ref>`.  It defaults to 1.0, leaving supposedly
non-dimensional coordinates in SI units, and is independent of the fluid.

At rest, a :class:`Block` stores the raw data in non-dimensional form. Calls to, for example, :meth:`Block.set_P_T <ember.block.Block.set_P_T>` and :meth:`Block.set_Vx <ember.block.Block.set_Vx>` divide their dimensional input by the appropriate reference scale before storage. :meth:`Block.set_rho_u_Vxrt_nd <ember.block.Block.set_rho_u_Vxrt_nd>` is the one exception to this rule as indicated by its `_nd` suffix: it takes non-dimensional inputs and stores them directly without rescaling.
Calls to
:meth:`Block.set_L_ref <ember.block.Block.set_L_ref>` and :meth:`Block.set_fluid <ember.block.Block.set_fluid>` rescale the raw data in
place to maintain the same dimensional values if the reference scales change.
This keeps the non-dimensional storage completely transparent to the
user.

Non-dimensional versions of dimensional properties such as :attr:`Block.P_nd <ember.block.Block.P_nd>` and :attr:`Block.Vx_nd <ember.block.Block.Vx_nd>` have an `_nd` suffix to distinguish them from the dimensional versions. The same suffix also applies to setters which take non-dimensional inputs like :meth:`Block.set_P_rho_nd <ember.block.Block.set_P_rho_nd>`.

Array methods
=============

A :class:`Block` provides a family of numpy-style array methods that reshape,
reorder, reduce or copy the block. They all act on the underlying *raw*
variables -- the coordinates and conserved quantities -- and not on derived
thermodynamic properties, which are recomputed from the transformed raw
data on the returned instance.

Views and copies:

.. autosummary::

   Block.copy
   Block.empty
   Block.freeze
   Block.masked
   Block.view

A frozen block is read-only: its setters raise and its backing array is marked
read-only, so views of it are read-only too. :attr:`Block.frozen <ember.block.Block.frozen>` reports
whether a block is in that state, and :meth:`Block.copy <ember.block.Block.copy>` returns a writeable
one again.

Reshaping and reordering (a zero-copy view where the layout allows, otherwise a copy):

.. autosummary::

   Block.flip
   Block.reshape
   Block.squeeze
   Block.transpose

Reduction over a spatial axis:

.. autosummary::

   Block.mean
   Block.nanmean

Cache:

Methods that bypass the usual lazy, per-property cache invalidation -- see
:meth:`Block.update_cached_conserved <ember.block.Block.update_cached_conserved>` and :meth:`Block.update_primitive <ember.block.Block.update_primitive>` for
when each is needed.

.. autosummary::

   Block.clear_cache
   Block.update_cached_conserved
   Block.update_primitive

Diagnostics:

.. autosummary::

   Block.memory_usage

.. _block-setters:

Setter methods
==============

All writes to a :class:`Block` go through a setter method, which validates the
input, non-dimensionalises it (see :ref:`block-reference-scales`), and
invalidates any cached derived quantities that depend on it. The setters are:

Geometry:

.. autosummary::

   Block.set_r
   Block.set_t
   Block.set_wdist
   Block.set_x
   Block.set_xrt
   Block.set_xyz

Kinematics:

.. autosummary::

   Block.set_V_Alpha_Beta
   Block.set_Vr
   Block.set_Vt
   Block.set_Vx
   Block.set_Vxrt

Thermodynamic state:

By the two-property rule, each of these takes two independent properties and
inverts the equation of state to recover density and internal energy, leaving
the velocity field untouched. See :ref:`block-equations-of-state` for details.

.. autosummary::

   Block.set_h_s
   Block.set_P_h
   Block.set_P_rho
   Block.set_P_rho_nd
   Block.set_P_s
   Block.set_P_T
   Block.set_rho_s
   Block.set_rho_u
   Block.set_T_s

Combined:

Five independent properties are enough to fully specify the flow field.

.. autosummary::

   Block.set_conserved
   Block.set_rho_u_Vxrt_nd

Metadata:

Scalar properties of the field as a whole, rather than per-node data. The first
two are exceptions: they rescale the raw data in place so that dimensional
values are preserved when the reference scales change.

.. autosummary::

   Block.set_fluid
   Block.set_L_ref
   Block.set_label
   Block.set_Nb
   Block.set_Omega
   Block.set_rpm

Miscellaneous:

.. autosummary::

   Block.set_fac_lam
   Block.set_field
   Block.set_mu_turb

.. _block-properties:

Properties
==========

Raw and derived quantities are read back via properties. Nodal arrays have
shape matching :attr:`Block.shape <ember.block.Block.shape>`; cell and face quantities are one node
shorter along the relevant axis or axes.

Geometry:

.. autosummary::

   Block.dA_quad
   Block.dAi
   Block.dAj
   Block.dAk
   Block.r
   Block.rt
   Block.t
   Block.vol
   Block.wdist
   Block.x
   Block.xr
   Block.xrrt
   Block.xrt
   Block.y
   Block.z

Kinematics:

.. autosummary::

   Block.Alpha
   Block.Alpha_rel
   Block.Beta
   Block.sinBeta
   Block.tanAlpha
   Block.tanAlpha_rel
   Block.tanBeta
   Block.U
   Block.V
   Block.V_rel
   Block.Vm
   Block.Vr
   Block.Vt
   Block.Vt_rel
   Block.Vx
   Block.Vxrt
   Block.Vxrt_rel
   Block.Vy
   Block.Vz

Thermodynamic state:

Pure equation-of-state outputs and transport properties, evaluated from
:attr:`Block.rho <ember.block.Block.rho>` and :attr:`Block.u <ember.block.Block.u>` alone -- see :ref:`block-equations-of-state`.

.. autosummary::

   Block.a
   Block.cp
   Block.cv
   Block.gamma
   Block.h
   Block.kappa
   Block.mu
   Block.P
   Block.Pr
   Block.Rgas
   Block.rho
   Block.s
   Block.T
   Block.u

Cells:

Values at the centres of cells, and the gradients there of what is on the nodes;
see :ref:`block-cells`.

.. autosummary::

   Block.cells
   Block.strain_rate
   Block.vorticity
   Block.vorticity_rel

Gradient of an array:

Not a property, because it needs the nodal array to take the gradient of.

.. autosummary::

   Block.grad

Combined:

Quantities that mix thermodynamic state with velocity or rotation --
stagnation properties, Mach numbers, rothalpy, mass flux -- and the
conserved variables themselves.

.. autosummary::

   Block.ao
   Block.conserved
   Block.fac_lam
   Block.ho
   Block.ho_rel
   Block.I
   Block.Ma
   Block.Ma_rel
   Block.Mam
   Block.Max
   Block.mu_turb
   Block.P_rot
   Block.Po
   Block.Po_rel
   Block.rhoe
   Block.rhoo
   Block.rhoo_rel
   Block.rhorVt
   Block.rhoVm
   Block.rhoVr
   Block.rhoVx
   Block.To
   Block.To_rel
   Block.uo
   Block.uo_rel

Referred to a reference state:

Not properties, because they need the state the flow is referred to, given
as arguments that broadcast to the block shape.

.. autosummary::

   Block.get_Mas_rel
   Block.get_Vs_rel

Grid shape and array metadata:

.. autosummary::

   Block.flat
   Block.frozen
   Block.n_levels_max
   Block.ndim
   Block.ni
   Block.nj
   Block.nk
   Block.nvar
   Block.shape
   Block.shape_cell
   Block.shape_iface
   Block.shape_jface
   Block.shape_kface
   Block.size

Metadata:

.. autosummary::

   Block.fluid
   Block.L_ref
   Block.label
   Block.Nb
   Block.Omega
   Block.Omega_wall
   Block.patches
   Block.pitch
   Block.rpm

Miscellaneous:

.. autosummary::

   Block.damp_rfac
   Block.fields
   Block.i_cusp
   Block.i_perk
   Block.ijk_wall_conv
   Block.ijk_wall_visc
   Block.j_cusp
   Block.scratch
   Block.store
   Block.store_coarse
   Block.store_mgrid
   Block.tau_q_faces

Nondimensional:

Every dimensional quantity above (plus a handful of solver-only quantities)
has a nondimensional counterpart with an `_nd` suffix; see
:ref:`block-reference-scales`. These back the dimensional properties
directly and are not usually needed by end users.

.. autosummary::

   Block.a_nd
   Block.conserved_avg_nd
   Block.conserved_filt_nd
   Block.conserved_nd
   Block.cp_nd
   Block.dA_quad_nd
   Block.dAi_nd
   Block.dAj_nd
   Block.dAk_nd
   Block.dhdP_rho_nd
   Block.dhdrho_P_nd
   Block.dsdP_rho_nd
   Block.dsdrho_P_nd
   Block.dt_vol_nd
   Block.dudP_rho_nd
   Block.dudrho_P_nd
   Block.F_body_nd
   Block.ho_nd
   Block.kappa_nd
   Block.mu_nd
   Block.Omega_nd
   Block.Omega_wall_nd
   Block.P_nd
   Block.P_offset_nd
   Block.r_mid_nd
   Block.r_nd
   Block.residual_nd
   Block.rho_nd
   Block.s_nd
   Block.T_nd
   Block.u_nd
   Block.V_nd
   Block.vol_nd
   Block.Vr_nd
   Block.Vt_nd
   Block.Vt_rel_nd
   Block.Vx_nd
   Block.Vxrt_nd
   Block.wdist_nd
   Block.xrt_nd



.. _block-cells:

Cells and gradients
===================

The flow is stored at the nodes. :attr:`Block.cells <ember.block.Block.cells>` is a second
:class:`Block`, whose points are the centres of the cells, and so has the same properties
there. All that is formed from the grid is on the block itself, in arrays of the same shape:
volumes :attr:`Block.vol <ember.block.Block.vol>`, gradients :meth:`Block.grad
<ember.block.Block.grad>`, :attr:`Block.vorticity <ember.block.Block.vorticity>` and
:attr:`Block.strain_rate <ember.block.Block.strain_rate>`. The mass in a block, and its
dissipation by molecular viscosity if the flow is incompressible, are then::

    mass = (block.cells.rho * block.vol).sum()
    loss = (block.cells.mu * block.strain_rate**2 * block.vol).sum()

In each cell the gradient of a nodal array :math:`f` is, by Gauss over its faces,

.. math::

    \nabla f = \frac{1}{\delta\mathcal{V}} \sum_\mathrm{faces}
    \left(f_\mathrm{face} - \bar f\right) \delta A

with :math:`f_\mathrm{face}` the mean of the four corners of a face, :math:`\bar f` that of the
eight of the cell, and areas outwards. It is second order, and zero for a uniform field. Its
components are :math:`(\partial/\partial x, \partial/\partial r, (1/r)\,\partial/\partial\theta)`.

Example usage
=============

Construct a scalar block, set coordinates, fluid, thermodynamic state,
and velocity::

    # example: construct
    from ember.block import Block
    from ember.fluid import PerfectFluid
    import numpy as np

    fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.7)
    b = Block()
    b.set_fluid(fluid)
    b.set_x(0.0)
    b.set_r(0.75)
    b.set_t(0.0)
    b.set_P_T(1e5, 300.0)
    b.set_Vx(100.0)
    b.set_Vr(0.0)
    b.set_Vt(0.0)
    print(b.P)   # 100000.0
    print(b.T)   # 300.0
    print(b.Ma)  # 0.28795615
    print(b.ho)  # 91142.84

Indexing and slicing return a view over a sub-region::

    # example: indexing
    from ember.block import Block
    import numpy as np

    b = Block((6,))
    b.set_x(np.linspace(0.0, 0.5, 6))
    print(b[2].x)    # 0.2
    print(b[-1].x)   # 0.5
    print(b[1:4].x)  # [0.1 0.2 0.3]

    b2 = Block((3, 2))
    b2.set_x(np.arange(6, dtype=float).reshape(3, 2) * 0.1)
    print(b2[0, :].x)  # [0.  0.1]
    print(b2[:, 1].x)  # [0.1 0.3 0.5]

:py:meth:`Block.copy <ember.block.Block.copy>` decouples the backing array so mutations do not propagate::

    # example: copy
    from ember.block import Block

    b1 = Block()
    b1.set_x(2.0)
    b2 = b1.copy()
    b2.set_x(-6.0)
    print(b1.x)  # 2.0
    print(b2.x)  # -6.0
"""

import logging
import math
from collections.abc import Mapping
from functools import wraps
from types import MappingProxyType

import numpy as np

import ember._struct
import ember.collections
import ember.fortran
import ember.perturbation
from ember import _buffers, _cells, _march, _multigrid, _visc, util
from ember._struct import cached_array, cached_object, derived_array, scratch_array
from ember.util import pol_to_pseudocart

logger = logging.getLogger(__name__)

__all__ = [
    "Block",
]


_GEOM_KCHUNK = 8
"""k-planes of nodes the geometry helpers promote at a time.

The face-area and volume kernels are double precision -- the cross products
differencing nearly-equal node coordinates need it, and
tests/test_geometry.py's theta-origin invariance pins that -- while a block's
coordinates are float32. A whole-block call therefore had to promote the
entire coordinate stack, hold a double-precision result beside it and then
cast that back down: about 59 MB of transient per face array at 273x65x57,
and with the four of them it was the process's peak RSS, reached before the
march had taken a step.

Every face's and every cell's stencil is contained within its own k-slab, so
walking in slabs bounds the promotion to a few MB and changes not one
returned value. The chunk is in PLANES rather than bytes because that is what
the stencil overlap is expressed in; 8 is a few MB at any block this solver
marches, and the per-call overhead is a handful of calls per array.
"""


def _allocate_or_reuse(out, shape, dtype=np.float32):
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
    ...     out = _allocate_or_reuse(out, x.shape)
    ...     # ... compute results into out ...
    ...     return out
    """
    if out is None:
        return np.zeros(shape, dtype=dtype, order="F")
    else:
        return out


def _bcast_if_needed(a, shape):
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


def _slab_ranges(n_face_k, n_overlap):
    """Walk `n_face_k` face planes in slabs, yielding (k0, n_face, n_node).

    `n_overlap` is how many extra node planes a face plane needs beyond its
    own: 1 where the face spans k..k+1 (i- and j-faces, and cells), 0 where it
    sits in a single plane (k-faces).
    """
    for k0 in range(0, n_face_k, _GEOM_KCHUNK):
        n_face = min(_GEOM_KCHUNK, n_face_k - k0)
        yield k0, n_face, n_face + n_overlap


def _da_dest(out, shape, dtype):
    """Destination for a face-area walk, and which layout it is in.

    Returns ``(dest, comp_first)``. `shape` is the components-LAST shape the
    helper documents; the cached ``dA*_nd`` buffers are the transpose of it,
    components first, and are passed in as `out` so the walk can write them
    without a whole-block temporary in between. Anything else is rejected here
    rather than guessed at from the shape, which for a small enough block is
    genuinely ambiguous.
    """
    if out is None:
        return np.empty(shape, dtype=dtype, order="F"), False
    if out.shape == shape:
        return out, False
    if out.shape == (3,) + shape[:-1]:
        return out, True
    raise ValueError(
        f"out has shape {out.shape}, wanted {shape} (components last) "
        f"or {(3,) + shape[:-1]} (components first)"
    )


def _store_slab(dest, slab, k0, n_face, comp_first):
    """Write one double-precision slab into `dest`, in `dest`'s own layout.

    Assigning through the slice casts to `dest`'s dtype, so the rounding to
    float32 is the same single rounding the whole-block path applied and the
    stored values are unchanged by the walk.
    """
    if comp_first:
        dest[:, :, :, k0 : k0 + n_face] = np.moveaxis(slab, -1, 0)
    else:
        dest[:, :, k0 : k0 + n_face, :] = slab


def _handle_output(result, out=None):
    """Copy `result` into `out` if given, otherwise return `result` unchanged.

    Parameters
    ----------
    result : Array
        The computed result array.
    out : Array, optional
        Output array to store results. Must have compatible shape with result.

    Returns
    -------
    Array
        Either `result`, or `out` with `result` copied into it.
    """
    if out is not None:
        out[...] = result
        return out
    return result


def _get_da_poly(xrt):
    r"""Area vectors of separate faces, backing :attr:`UnstructuredBlock.dA <ember.unstructured.UnstructuredBlock.dA>`.

    For a face with vertices :math:`A, B, C` or :math:`A, B, C, D` in pseudo-Cartesian
    space :math:`(x, r, r\theta)`, with :math:`D = A` in a triangle:

    .. math::

        \delta\!\mathbf{A} = \tfrac{1}{2}\,\overrightarrow{BD} \times \overrightarrow{AC}

    with :math:`\theta` measured from the mean angle of the vertices, as for the
    faces of a structured block, so that turning a face about the axis leaves its
    area vector alone. Worked out in double precision and returned in the precision
    of `xrt`.

    Parameters
    ----------
    xrt : Array, shape (n_face, 3 or 4, 3)
        Polar coordinates :math:`(x, r, \theta)` at the vertices of each face, in
        order round it.

    Returns
    -------
    dA : Array, shape (n_face, 3)
        Face area vectors in pseudo-Cartesian components :math:`(x, r, r\theta)`.
    """
    xrrt = np.array(xrt, dtype=np.float64)
    # The mean written out, as numpy is slow to reduce over so short an axis
    n = xrrt.shape[1]
    t = xrrt[..., 2]
    t -= (sum(t[:, i] for i in range(n)) / n)[:, None]
    pol_to_pseudocart(xrrt, inplace=True)
    AC = xrrt[:, 2] - xrrt[:, 0]
    BD = xrrt[:, 3 % n] - xrrt[:, 1]
    return (0.5 * np.cross(BD, AC)).astype(xrt.dtype, copy=False)


def _get_da(xrt, axis, out=None):
    r"""Face area vectors of the faces normal to `axis`, backing ``Block.dA*_nd``.

    `axis` is 0, 1 or 2 for the constant-i, -j or -k faces, behind
    :attr:`Block.dAi_nd <ember.block.Block.dAi_nd>`,
    :attr:`Block.dAj_nd <ember.block.Block.dAj_nd>` and
    :attr:`Block.dAk_nd <ember.block.Block.dAk_nd>`. Each face is bounded by
    four nodes, circulating so that the area vector points along the increasing
    index of `axis`:

    ====  ==================================================================
    axis  nodes
    ====  ==================================================================
    0     :math:`(i,j,k),\,(i,j,k{+}1),\,(i,j{+}1,k{+}1),\,(i,j{+}1,k)`
    1     :math:`(i,j,k),\,(i{+}1,j,k),\,(i{+}1,j,k{+}1),\,(i,j,k{+}1)`
    2     :math:`(i,j,k),\,(i,j{+}1,k),\,(i{+}1,j{+}1,k),\,(i{+}1,j,k)`
    ====  ==================================================================

    Evaluated as half the cross product of the face diagonals, which is exact
    for a warped face; see :ref:`face-areas`. Computed in double precision a
    k-slab at a time (see _GEOM_KCHUNK): an i- or j-face spans k..k+1, so a
    slab of n+1 node planes carries every stencil of its n face planes, while a
    k-face lies IN a node plane and needs no extra one.

    Parameters
    ----------
    xrt : Array, shape (ni, nj, nk, 3)
        Polar coordinates :math:`(x, r, \theta)` at grid nodes.
    axis : {0, 1, 2}
        Index direction the faces are normal to.
    out : Array, optional
        Output array, either components last, the shape returned below, or
        components first, ``(3, ...)`` as the cached ``dA*_nd`` buffers are.

    Returns
    -------
    dA : Array
        Face area vectors in pseudo-Cartesian components :math:`(x, r, r\theta)`,
        shape ``(ni, nj-1, nk-1, 3)``, ``(ni-1, nj, nk-1, 3)`` or
        ``(ni-1, nj-1, nk, 3)`` for axis 0, 1 or 2, unless `out` is given.
    """
    ndim = xrt.ndim - 1  # Spatial dimensions only
    if ndim != 3:
        raise ValueError(f"dA{'ijk'[axis]} is not defined for ndim={ndim}.")

    ni, nj, nk = xrt.shape[:3]
    # Faces normal to `axis` keep that axis's node count; the others lose one.
    face = tuple(n if d == axis else n - 1 for d, n in enumerate((ni, nj, nk)))
    kernel = (ember.fortran.get_dai, ember.fortran.get_daj, ember.fortran.get_dak)[axis]
    # The result takes the coordinates' dtype; only the slab is double.
    dest, comp_first = _da_dest(out, face + (3,), xrt.dtype)

    n_overlap = 0 if axis == 2 else 1
    for k0, n_face, n_node in _slab_ranges(face[2], n_overlap):
        node = np.asarray(xrt[:, :, k0 : k0 + n_node, :], dtype=np.float64, order="F")
        slab = _allocate_or_reuse(None, face[:2] + (n_face, 3), dtype=np.float64)
        kernel(node, slab)
        _store_slab(dest, slab, k0, n_face, comp_first)

    return dest


def _get_da_quad(xrt, out=None):
    r"""Area vectors of quadrilateral faces on a 2D cut, backing :attr:`Block.dA_quad <ember.block.Block.dA_quad>`.

    Delegates to :func:`_get_da` (axis 2) with a dummy third dimension added and then
    removed.  The four nodes of each face are
    :math:`(i,j),\,(i,j{+}1),\,(i{+}1,j{+}1),\,(i{+}1,j)`.

    Parameters
    ----------
    xrt : Array, shape (ni, nj, 3)
        Polar coordinates :math:`(x, r, \theta)` at cut nodes.
    out : Array, optional
        Output array. Must have shape (ni-1, nj-1, 3).

    Returns
    -------
    dA : Array, shape (ni-1, nj-1, 3)
        Face area vectors in pseudo-Cartesian components :math:`(x, r, r\theta)`.
    """
    ndim = xrt.ndim - 1  # Exclude the coordinate index
    if ndim != 2:
        raise ValueError(f"Face area is only defined for 2D grids, got ndim={ndim}.")

    # Add a dummy third dimension for compatibility and calculate dAk
    xrt = xrt[:, :, None, :]
    dA = _get_da(xrt, 2)
    dA = dA[:, :, 0, :]

    return _handle_output(dA, out)


def _get_vol(xrt, dAi, dAj, dAk, out=None):
    r"""Cell volumes via the divergence theorem, backing :attr:`Block.vol_nd <ember.block.Block.vol_nd>`.

    With the vector field :math:`\mathbf{F} = (x,\, r/2,\, r\theta)`,
    :math:`\nabla\cdot\mathbf{F} = 3` in cylindrical coordinates, so

    .. math::

        \delta\mathcal{V} = \frac{1}{3}
            \sum_{\text{faces}} \mathbf{F}_f \cdot \delta\mathbf{A}_f

    where :math:`\mathbf{F}_f` is the average of the four corner nodes on
    each face.

    Parameters
    ----------
    xrt : Array, shape (ni, nj, nk, 3)
        Polar coordinates :math:`(x, r, \theta)` at grid nodes.
    dAi : Array, shape (3, ni, nj-1, nk-1) or (ni, nj-1, nk-1, 3)
        Constant-i face area vectors.
    dAj : Array, shape (3, ni-1, nj, nk-1) or (ni-1, nj, nk-1, 3)
        Constant-j face area vectors.
    dAk : Array, shape (3, ni-1, nj-1, nk) or (ni-1, nj-1, nk, 3)
        Constant-k face area vectors.
    out : Array, optional
        Output array. Must have shape (ni-1, nj-1, nk-1).

    Returns
    -------
    vol : Array, shape (ni-1, nj-1, nk-1)
        Cell volumes.
    """
    # Check number of spatial dimensions
    ndim = xrt.ndim - 1  # Exclude the coordinate index
    if ndim != 3:
        raise ValueError(f"Volume is only defined for 3D grids, got ndim={ndim}.")

    ni, nj, nk = xrt.shape[:3]

    # Accept both (3, ...) components-first and (..., 3) components-last layouts
    if dAi.shape == (ni, nj - 1, nk - 1, 3):
        dAi = np.moveaxis(dAi, -1, 0)
    if dAj.shape == (ni - 1, nj, nk - 1, 3):
        dAj = np.moveaxis(dAj, -1, 0)
    if dAk.shape == (ni - 1, nj - 1, nk, 3):
        dAk = np.moveaxis(dAk, -1, 0)

    if dAi.shape != (3, ni, nj - 1, nk - 1):
        raise ValueError(f"Invalid shape for dAi: {dAi.shape}")
    if dAj.shape != (3, ni - 1, nj, nk - 1):
        raise ValueError(f"Invalid shape for dAj: {dAj.shape}")
    if dAk.shape != (3, ni - 1, nj - 1, nk):
        raise ValueError(f"Invalid shape for dAk: {dAk.shape}")

    # Preserve input dtype for precision (use xrt as reference)
    input_dtype = xrt.dtype
    if out is None:
        out = np.empty((ni - 1, nj - 1, nk - 1), dtype=input_dtype, order="F")

    # A slab at a time, as the face-area helpers do, and for the same reason:
    # this one would otherwise promote the coordinate stack AND all three face
    # arrays at once, the largest transient of the four. A cell spans k..k+1,
    # so it needs n+1 node planes, n planes of the i- and j-face arrays (which
    # sit between nodes in k) and n+1 of the k-face array (which does not).
    for k0, n_cell, n_node in _slab_ranges(nk - 1, 1):
        ks = slice(k0, k0 + n_cell)
        xrt_f = np.asarray(xrt[:, :, k0 : k0 + n_node, :], dtype=np.float64, order="F")
        dAi_f = np.asarray(dAi[:, :, :, ks], dtype=np.float64, order="F")
        dAj_f = np.asarray(dAj[:, :, :, ks], dtype=np.float64, order="F")
        dAk_f = np.asarray(dAk[:, :, :, k0 : k0 + n_node], dtype=np.float64, order="F")
        slab = _allocate_or_reuse(None, (ni - 1, nj - 1, n_cell), dtype=np.float64)
        ember.fortran.get_vol(xrt_f, dAi_f, dAj_f, dAk_f, slab)
        out[:, :, ks] = slab

    return out


def _listlike_to_array(x):
    """`x` as an array if it is a list or tuple, otherwise unchanged.

    Lets the scalar-field setters accept lists as documented without touching
    scalars and arrays: a bare Python float must stay one, because NumPy
    promotes it weakly to the float32 reference scale it is divided by, where
    a 0-d array from ``np.asarray`` would promote the arithmetic to float64.
    """
    return np.asarray(x) if isinstance(x, (list, tuple)) else x


# Setters of what a block holds once for all its nodes. A mask cannot confine
# them, so the masked proxy refuses them.
_WHOLE_BLOCK_SETTERS = frozenset(
    ("set_fluid", "set_L_ref", "set_label", "set_Nb", "set_Omega", "set_rpm")
)


class _MaskedBlock:
    """Proxy that confines a :class:`Block` setter to the masked nodes.

    Returned by :meth:`Block.masked <ember.block.Block.masked>`. Forwarding a ``set_*`` call runs the
    underlying setter on the *whole* block, then restores every node outside the
    mask from a snapshot, so only nodes where the mask is True are changed.
    Non-setter attribute access is forwarded to the wrapped block unchanged.

    Because the setter runs over the full field before the rollback, a single
    snapshot/restore makes every nodal setter work without special casing. The
    setters in ``_WHOLE_BLOCK_SETTERS`` write metadata, which has no nodes to
    restore, and are refused.
    The snapshot copies the wrapped block's backing array, so pre-slicing with
    basic indexing (``block[i].masked(mask)``) keeps the copy cost proportional
    to the slice rather than the whole block while still writing through to the
    parent, since a basic-index slice is a view.
    """

    __slots__ = ("_block", "_mask")

    def __init__(self, block, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != block.shape:
            raise ValueError(
                f"mask shape {mask.shape} does not match block shape {block.shape}"
            )
        self._block = block
        self._mask = mask

    def __getattr__(self, name):
        if name in _WHOLE_BLOCK_SETTERS:
            raise AttributeError(
                f"{name} applies to a whole block and cannot be masked; "
                "call it on the block itself."
            )
        attr = getattr(self._block, name)
        if not (name.startswith("set_") and callable(attr)):
            return attr

        @wraps(attr)
        def wrapper(*args, **kwargs):
            block = self._block
            if name == "set_field":
                field = args[0] if args else kwargs.get("name")
                if field not in block.fields:
                    raise ValueError(
                        f"The block has no field {field!r} yet, so it cannot be set "
                        f"through a mask: set it on the whole block first."
                    )
            keep = ~self._mask
            saved = block._data.copy()  # snapshot whole backing array
            attr(*args, **kwargs)  # mutate full field
            block._data[keep] = saved[keep]  # roll back untouched nodes
            # The rollback writes raw data without bumping versions, so any
            # cache populated during the setter is now stale; drop it.
            block.clear_cache()

        return wrapper


class _Fields(Mapping):
    """What :attr:`Block.fields <ember.block.Block.fields>` gives."""

    def __init__(self, block):
        self._block = block

    def __getitem__(self, name):
        block = self._block
        if name not in self:
            what = f"No field {name!r}. Those set are: {', '.join(self) or 'none'}."
            if isinstance(getattr(type(block), str(name), None), property):
                what += f" {name} is a property: use block.{name}."
            raise KeyError(what)
        return block._get_data_by_keys((name,))

    def __setitem__(self, name, value):
        raise TypeError(f"Use block.set_field({name!r}, value) to set a field.")

    def __contains__(self, name):
        block = self._block
        return name in block._data_inds and name not in block._data_keys

    def __iter__(self):
        return filter(self.__contains__, self._block._data_inds)

    def __len__(self):
        return sum(1 for _ in self)

    def __repr__(self):
        return (
            f"<fields of a {type(self._block).__name__}: {', '.join(self) or 'none'}>"
        )


def _viscous_face_shapes(ni, nj, nk):
    """Shapes of the six boundary tau/q face buffers, in tau_q_faces order."""
    shp_i = (nj - 1, 9, nk - 1, 2)
    shp_j = (ni - 1, 9, nk - 1, 2)
    shp_k = (ni - 1, 9, nj - 1, 2)
    return (shp_i, shp_i, shp_j, shp_j, shp_k, shp_k)


def _scratch_len(shape):
    """Elements the shared scratch arena needs, sized by its worst phase.

    :attr:`Block.scratch <ember.block.Block.scratch>` backs every throwaway buffer in the step. Its
    consumers fall into phases that never overlap, so the arena holds the SUM
    of what is live within a phase and the MAX across phases:

      update_sources   the six boundary tau/q face buffers + the nodal transport
                       trio + what the viscous force carries up in k
      update_primitive the nodal kinetic energy the kinematic kernel writes
                       and `ho` absorbs two lines later
      update_timestep  the nodal acoustic speed set_timestep_sources reads
      update_residual  one tile's rolling planes and rows + the coefficients
                       of its smoothing
      scree / RK       one tile's rolling rows of the change of the cells and
                       plane of nodes + the limiter's sums along rows
      smooth           one tile's last three planes, and the rows and planes
                       that its neighbours read

    ``update_sources`` binds on all but the smallest blocks. Sizes are computed,
    never written as literals, so a buffer added to a phase shows up here rather than silently
    overrunning its neighbour -- which tests/test_scratch_arena enforces.
    """
    ni, nj, nk = shape
    faces = sum(int(np.prod(sh)) for sh in _viscous_face_shapes(ni, nj, nk))
    transport = ni * nj * nk * 3
    return max(
        faces + transport + _visc.scratch_len(shape),  # update_sources
        ni * nj * nk,  # update_primitive
        ni * nj * nk,  # update_timestep
        _march.scratch_len(shape),  # update_residual, scree/RK and smooth
    )


def _carve_viscous(block):
    """Everything ``update_sources`` needs from the arena, from one carve.

    Returns ``(faces, transport, scratch)``: the six boundary tau/q face buffers,
    the nodal ``(mu, kappa, cp)`` and the scratch of :func:`ember._visc.force`.
    They are live together, from the stress at the ends of the blocks through its
    exchange to the force, so they must not overlap, which one carve ensures.
    Separate calls give the same views, on which :attr:`Block.tau_q_faces
    <ember.block.Block.tau_q_faces>` relies.
    """
    bufs = _buffers.carve_view(
        block.scratch,
        *_viscous_face_shapes(*block.shape),
        *(block.shape,) * 3,
        (_visc.scratch_len(block.shape),),
    )
    return tuple(bufs[:6]), tuple(bufs[6:9]), bufs[9]


class Block(ember._struct.StructuredData):
    def __init__(self, shape=()):
        """Allocate a structured grid block.

        This is the primary data container for flow fields. It stores coordinates and conserved variables, and provides properties for derived variables such as velocity, pressure and Mach number. All data flows are managed through setter methods that ensure validity and consistency of the flow field. The class also stores boundary patches to specify simulation boundary conditions in :py:attr:`Block.patches <ember.block.Block.patches>`.

        The setters fall into two complementary families: thermodynamic setters
        such as :py:meth:`set_P_T` store pressure and temperature
        while preserving the velocity field, and kinematic
        setters like :py:meth:`set_Vx` store
        the velocity while preserving thermodynamic
        state. The setters may be
        called in either order to build up a complete flow field.

        Parameters
        ----------
        shape : tuple of int, optional
            Number of nodes in each dimension `(ni, nj, nk, ...)`. Any number of
            dimensions is supported. Defaults to `()`, giving a scalar block with
            no grid dimensions.

        """

        super().__init__(shape)

    def __post_init__(self):
        """Initialize the block with dummy values."""

        # Nonzero dummy radius, so velocity getters do not divide by zero
        self._set_data_by_keys(("r",), -1.0, store_init=False)

        # Nonzero dummy density, for the same reason
        self._set_data_by_keys(("rho",), -1.0, store_init=False)

        # Set zero velocities directly (before thermodynamic state is set)
        self._set_data_by_keys(("rhoVx",), 0.0, store_init=False)
        self._set_data_by_keys(("rhoVr",), 0.0, store_init=False)
        self._set_data_by_keys(("rhorVt",), 0.0, store_init=False)

        # Set zero total energy (datum is arbitrary, zero velocity means no KE)
        self._set_data_by_keys(("rhoe",), 0.0, store_init=False)

        # Turbulent viscosity: 0 until a viscous pass writes it. Stored (not
        # version-marked) so it reads as a benign zero for the always-on
        # diffusion timestep, while still counting as "unset" for the TS3 writer.
        self._set_data_by_keys(("mu_turb",), 0.0, store_init=False)

        # Prescribed laminar fraction: 0, fully turbulent, until a case sets
        # it. Stored but not version-marked, like mu_turb, so the viscous
        # kernels read a zero from any block that never called set_fac_lam.
        self._set_data_by_keys(("fac_lam",), 0.0, store_init=False)

        # Initialize cache storage for cached properties
        self._store = {}

        # Initialize patch collection (only if not already present from deserialization)
        if "patches" not in self._metadata:
            patch_collection = ember.collections.BlockPatchCollection(self)
            self._set_metadata_by_key("patches", patch_collection)

    def __getstate__(self):
        """Pickle state, recording whether this block owns its patch collection.

        Neither the collection nor its patches pickle a reference to the block
        (see :meth:`ember.collections.BlockPatchCollection.__getstate__`), so
        which block they belong to is said here. A sliced view shares its
        parent's metadata, collection included, and does not own it.
        """
        state = super().__getstate__()
        patches = self._metadata.get("patches")
        state["_owns_patches"] = patches is not None and patches._block is self
        return state

    def __setstate__(self, state):
        """Restore pickled state, then attach the patches to this block again.

        A patch pickles without its reference to the block or its views of it
        (see :meth:`ember.basepatch.Patch.__getstate__`), and by the time this
        runs every patch has been fully unpickled, so attaching here is what
        brings a block back whole however it was unpickled or deep-copied.
        """
        state = dict(state)
        owns = state.pop("_owns_patches", None)
        super().__setstate__(state)
        patches = self._metadata.get("patches")
        if patches is None:
            return
        # Pickled before ownership was recorded, the collection carried its
        # block, so it says which block it belongs to itself
        if owns is None:
            owns = patches._block is self
        # A view's patches belong to its parent and are attached there
        if owns:
            patches._block = self
            for patch in patches:
                patch.attach_to_block(self)

    def _check_has_cells(self, what):
        if self.ndim != 3:
            raise ValueError(f"{what} is only defined for a three-dimensional block.")

    def _rates(self, what, **out):
        """Fill arrays for :func:`ember._cells.rates`, in 1/s."""
        self._check_has_cells(what)
        self._get_data_by_keys(("rho", "rhoVx", "rhoVr", "rhorVt"))
        _cells.rates(self, self._V_ref / self.L_ref, **out)

    def _update_cells(self, done, cells):
        """Average to `cells` what has changed since the versions in `done`."""
        flow = ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
        others = [(k,) for k in self._data_inds if k not in flow]
        # The radius is in the kinetic energy
        depends = {k: k for k in others} | {flow: (*flow, "r")}
        # A solver writes that of the cells themselves as it marches
        mu_turb = ("mu_turb", "_mu_turb_cell")
        depends["mu_turb",] = mu_turb
        is_set = {k: bool(self._versions[k]) for k in self._data_inds}
        is_set["mu_turb"] = any(self._get_version(mu_turb))
        for keys in depends:
            versions = self._get_version(depends[keys])
            if done.get(keys) == versions or not any(map(is_set.get, keys)):
                continue
            out = cells._get_data_by_keys(keys, raise_uninit=False, writeable=True)
            nodal = self._get_data_by_keys(keys, raise_uninit=False)
            if keys == flow:
                r = self._get_data_by_keys(("r",), raise_uninit=False)
                u = util.empty(self.shape)
                _cells.internal(nodal, r, u)
                _cells.flow(nodal, u, r, out)
            elif keys == ("mu_turb",):
                out[...] = self._mu_turb_cell_nd
            else:
                _cells.average(nodal, out)
            done[keys] = versions
            for k in keys:
                # Left unset if it is so on the nodes
                cells._versions[k] += is_set[k]

        patches = cells._metadata["patches"]
        cells._metadata = {**self._metadata, "patches": patches}
        for k in self._metadata:
            cells._versions[k] = self._versions[k]

    def _update_ref_scales(self):
        """Re-derive the patches' nondimensional values after a scale change."""
        for p in self.patches:
            p.update_ref_scales()

    def _update_rhoe_nd(self, rho_nd, u_nd):
        """Update rhoe from nondim rho and u without touching rho or momentum."""
        e_new = u_nd + self._halfVsq_nd_uninit
        self._set_data_by_keys(("rhoe",), rho_nd * e_new, store_init=False)

    def _set_rho_u_nd(self, rho_nd, u_nd):
        """Set nondimensional density and internal energy, preserving velocities."""
        Vxrt_nd = self._Vxrt_nd_uninit
        Vx_nd, Vr_nd, Vt_nd = Vxrt_nd[..., 0], Vxrt_nd[..., 1], Vxrt_nd[..., 2]
        r_nd = self._get_data_by_keys(("r",), raise_uninit=False)
        self._set_data_by_keys(("rho",), rho_nd)
        self._set_data_by_keys(("rhoVx",), rho_nd * Vx_nd, store_init=False)
        self._set_data_by_keys(("rhoVr",), rho_nd * Vr_nd, store_init=False)
        self._set_data_by_keys(("rhorVt",), rho_nd * r_nd * Vt_nd, store_init=False)
        halfVsq_nd = 0.5 * (Vx_nd**2 + Vr_nd**2 + Vt_nd**2)
        e_nd = u_nd + halfVsq_nd
        self._set_data_by_keys(("rhoe",), rho_nd * e_nd, store_init=True)

    def _make_fluid_property(prop_name, doc, ref=None):
        """Factory for creating fluid property getters.

        Calls ``fluid.get_<prop_name>(rho_nd, u_nd)`` and rescales the
        nondimensional result to dimensional units.

        Parameters
        ----------
        prop_name : str
            Suffix for the fluid method, e.g. ``"cp"`` -> ``fluid.get_cp``.
        doc : str
            Property docstring.
        ref : {None, "Rgas", "P", "V", "u", "T", "rhoV", "kappa"}
            Reference scale to multiply the nondim output by.
            ``None`` for dimensionless quantities. ``"kappa"`` is the
            conductivity scale, the mass flux times the gas constant --- see
            :ref:`reference-scales`.
        """

        def getter(self):
            val = getattr(self.fluid, f"get_{prop_name}")(
                self._rho_nd_uninit, self.u_nd
            )
            if ref == "Rgas":
                val *= self.fluid.Rgas_ref
            elif ref == "P":
                val *= self.fluid.P_ref
            elif ref == "V":
                val *= self.fluid.V_ref
            elif ref == "u":
                val *= self.fluid.u_ref
            elif ref == "T":
                val *= self.fluid.T_ref
            elif ref == "rhoV":
                val *= self.fluid.rhoV_ref
            elif ref == "kappa":
                val *= self.fluid.rhoV_ref * self.fluid.Rgas_ref
            return val

        getter.__doc__ = doc
        return property(getter)

    def _fill_transport_nd(self, mu=None, kappa=None, cp=None):
        r"""Write the nodal transport properties into caller buffers.

        Fills whichever of `mu`, `kappa` and `cp` are given, each a nodal-shaped
        buffer the caller owns, with :attr:`mu_nd`, :attr:`kappa_nd` and
        :attr:`cp_nd` -- see those for what the nondimensionalisations mean.
        This is the one place they are applied; the three properties and
        :meth:`ember.grid.Grid.update_sources`, which borrows the trio from the
        scratch arena rather than keeping it, both come through here.

        Not cached and not stored: the viscous pass is the only consumer that
        wants all three at once, and it supplies its own storage.
        """
        rho, u = self._rho_nd_uninit, self.u_nd
        if mu is not None:
            self.fluid.get_mu(rho, u, out=mu)
            mu /= self.L_ref
        if kappa is not None:
            self.fluid.get_kappa(rho, u, out=kappa)
            kappa /= self.L_ref
        if cp is not None:
            self.fluid.get_cp(rho, u, out=cp)

    @property
    def _halfVsq_nd_uninit(self):
        """Nondimensional half velocity squared [-], tolerating uninitialised data.

        Derived, not cached, and each access allocates. The one consumer that
        reads it every step is :meth:`update_primitive`, which needs it only
        between the kinematic kernel that makes it and the ``ho`` it is added
        into -- a lifetime inside a single method -- so it is carved from
        :attr:`scratch` there rather than kept on the block. That is 4.05 MB
        per block at 273x65x57 not held for the whole run.

        What is left here serves the readers outside that window: the
        :attr:`_u_nd_uninit` fallback on patch views (a surface, not a volume),
        :attr:`V_nd` and the relative-frame stagnation properties in
        post-processing, and :meth:`_update_rhoe_nd` in the state setters,
        which a march never reaches. Do not put an access in a per-node loop
        over a full block, and do not add a per-step reader without giving it
        the scratch treatment instead.
        """
        Vxrt_nd = self._Vxrt_nd_uninit
        out = util.empty(self.shape)
        np.einsum("...i,...i->...", Vxrt_nd, Vxrt_nd, out=out)
        out *= 0.5
        return out

    @property
    def _halfVsq_rel_nd(self):
        """Nondimensional half relative velocity squared [-]."""
        Vxrt_nd = self._Vxrt_nd_uninit
        return 0.5 * (
            Vxrt_nd[..., 0] ** 2 + Vxrt_nd[..., 1] ** 2 + self._Vt_rel_nd_uninit**2
        )

    @property
    def _ho_rel_nd(self):
        """Nondimensional relative frame stagnation enthalpy [-]."""
        # Stagnation quantities are undefined without a velocity; require the
        # momenta (r is tolerated, matching the velocity getters).
        self._get_data_by_keys(("rhoVx", "rhoVr", "rhorVt"))
        return self.fluid.get_h(self._rho_nd_uninit, self.u_nd) + self._halfVsq_rel_nd

    @property
    def _rho_nd_uninit(self):
        """Nondimensional mass density, tolerating uninitialised data.

        For the raising counterpart, use the public :attr:`rho_nd`.
        """
        return self._get_data_by_keys(("rho",), raise_uninit=False)

    @property
    def _rhoo_nd(self):
        """Nondimensional stagnation density [-]."""
        return self.fluid.set_h_s(self.ho_nd, self.s_nd)[0]

    @property
    def _rhoo_rel_nd(self):
        """Nondimensional relative frame stagnation density [-]."""
        return self.fluid.set_h_s(self._ho_rel_nd, self.s_nd)[0]

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def _u_nd_uninit(self, out):
        """Nondimensional specific internal energy [-], tolerating uninitialised data.

        For the raising counterpart, use the public :attr:`u_nd`.
        """
        rhoe_nd = self._get_data_by_keys(("rhoe",), raise_uninit=False)
        out = _allocate_or_reuse(out, self.shape)
        np.divide(rhoe_nd, self._rho_nd_uninit, out=out)
        out -= self._halfVsq_nd_uninit
        return out

    @property
    def _uo_nd(self):
        """Nondimensional stagnation internal energy [-]."""
        return self.fluid.set_h_s(self.ho_nd, self.s_nd)[1]

    @property
    def _uo_rel_nd(self):
        """Nondimensional relative frame stagnation internal energy [-]."""
        return self.fluid.set_h_s(self._ho_rel_nd, self.s_nd)[1]

    def _isentropic_from(self, I_ref, s_ref):
        """Return the rothalpy reference and the isentropic state at the local
        static pressure, for :meth:`get_Vs_rel` and :meth:`get_Mas_rel`.

        `I_ref` [J/kg] broadcast to the block shape, and the nondimensional
        density and internal energy of the state at entropy `s_ref` and the
        local pressure. Raises if either reference is not finite.
        """
        I_ref = _bcast_if_needed(np.asarray(I_ref, dtype=np.float32), self.shape)
        s_ref = _bcast_if_needed(np.asarray(s_ref, dtype=np.float32), self.shape)
        if np.any(~np.isfinite(I_ref)) or np.any(~np.isfinite(s_ref)):
            raise ValueError("Reference rothalpy and entropy must be finite.")
        rho_nd, u_nd = self.fluid.set_P_s(self.P_nd, s_ref / self.fluid.Rgas_ref)
        return I_ref, rho_nd, u_nd

    def _Vs_rel_from(self, I_ref, rho_nd, u_nd):
        """Return the isentropic relative speed [m/s] given the reference
        rothalpy and the isentropic state from :meth:`_isentropic_from`."""
        h_is = self.fluid.get_h(rho_nd, u_nd) * self.fluid.u_ref
        return np.sqrt(np.maximum(2.0 * (I_ref + 0.5 * self.U**2 - h_is), 0.0))

    @property
    def _V_ref(self):
        """Velocity reference scale [m/s], falling back to 1.0 if no fluid is set.

        Allows set_Vx/set_Vr/set_Vt to store nondimensional momenta before a
        fluid is assigned. With V_ref=1 the stored value equals the dimensional
        velocity, which is consistent once a fluid is later set via set_fluid.
        """
        return self.fluid.V_ref if "fluid" in self._metadata else 1.0

    @property
    def _mu_ref(self):
        """Viscosity reference scale [kg/m/s], that of :attr:`mu_nd`.

        With no fluid set, its part of the scale is 1.0, as for :attr:`_V_ref`.
        """
        rhoV_ref = self.fluid.rhoV_ref if "fluid" in self._metadata else 1.0
        return rhoV_ref * self.L_ref

    def _rescale_mu_turb(self, old_mu_ref):
        """Keep the turbulent viscosity in kg/m/s after a change of scale."""
        mu_turb_nd = self._get_data_by_keys(("mu_turb",), raise_uninit=False)
        fac = np.float32(old_mu_ref / self._mu_ref)
        self._set_data_by_keys(("mu_turb",), mu_turb_nd * fac, store_init=False)

    @cached_array("mu_turb")
    def _mu_turb_cell_nd(self, out):
        """Turbulent viscosity of the cells on the scale of :attr:`mu_nd`, shape (ni-1, nj-1, nk-1).

        Where the solver keeps its own during a march. The viscous force writes it
        (:meth:`ember.grid.Grid.update_sources`), for the time step and the matrix of the
        implicit solver, and :meth:`_store_mu_turb` puts it on the nodes at the end. If
        the nodes are set it is the mean of the corners of each cell, until written again.
        """
        out = _allocate_or_reuse(out, self.shape_cell)
        ind = self._data_inds["mu_turb"]
        ember.fortran.node_to_cell(self._data[..., ind : ind + 1], out[..., np.newaxis])
        return out

    def _store_mu_turb(self):
        """Put the turbulent viscosity of the cells on the nodes, zero on viscous walls.

        A node takes the mean of the cells of this block that touch it.
        """
        nodes = self._mu_turb_cell_nd
        for axis in range(3):
            # Along one axis at a time, each time to one more: half the sum of the two
            # beside, and at the ends the one there is
            first, last = (
                nodes.take([i], axis=axis) for i in (0, nodes.shape[axis] - 1)
            )
            nodes = np.concatenate([first, nodes, last], axis=axis)
            n = nodes.shape[axis]
            below = nodes[(slice(None),) * axis + (slice(0, n - 1),)]
            above = nodes[(slice(None),) * axis + (slice(1, n),)]
            nodes = 0.5 * (below + above)
        ends = ((axis, end) for axis in range(3) for end in (0, -1))
        for (axis, end), wall in zip(ends, self.ijk_wall_visc.values()):
            # Each face at an end of the block, to its four nodes
            wall = np.pad(np.squeeze(wall, axis=axis) == 0.0, 1)
            touch = wall[1:, 1:] | wall[:-1, 1:] | wall[1:, :-1] | wall[:-1, :-1]
            nodes[(slice(None),) * axis + (end,)][touch] = 0.0
        self._set_data_by_keys(("mu_turb",), nodes)

    @property
    def _Vt_rel_nd_uninit(self):
        r"""Nondimensional relative tangential velocity [-], own contiguous buffer.

        :math:`V_\theta^\mathrm{rel} = V_\theta - \Omega r`, formed in the
        relative frame so the viscous kernels can differentiate it directly
        (see :meth:`ember.grid.Grid.update_sources`). Tolerates uninitialised
        momenta like :attr:`_Vxrt_nd_uninit`; requires r/Omega via
        :attr:`r_nd` and :attr:`Omega_nd` (blade speed ``U* = r* Omega*``).
        Public access is via :attr:`Vt_rel_nd`, which guards the momenta first.
        """
        out = util.empty(self.shape)
        # Form blade speed U* = r* Omega* in-place in the fresh buffer, then
        # Vt_rel = Vt - U* (subtract aliases its second input safely), avoiding
        # a separate r_nd * Omega_nd temporary.
        np.multiply(self.r_nd, self.Omega_nd, out=out)
        np.subtract(self._vel_nd_uninit("rhorVt"), out, out=out)
        return out

    def _vel_nd_uninit(self, key):
        """One nondimensional velocity component, derived from its momentum.

        The per-component counterpart to :attr:`_Vxrt_nd_uninit`, so an
        accessor that wants one component allocates one array rather than a
        three-component stack it immediately slices. Same tolerance of
        uninitialised data, and the same division order.
        """
        rho = self._get_data_by_keys(("rho",), raise_uninit=False)
        mom = self._get_data_by_keys((key,), raise_uninit=False)
        out = np.divide(mom, rho)
        if key == "rhorVt":
            out /= self._get_data_by_keys(("r",), raise_uninit=False)
        return out

    @property
    def _Vxrt_nd_uninit(self):
        """Nondimensional polar velocity (Vx, Vr, Vt) stacked on the last axis.

        Single source of truth for velocity on the PYTHON side, and derived
        rather than cached: every solver kernel that wanted a nodal velocity
        volume now forms it from ``cons`` as it goes, so caching this held 12.14 MB per
        block at 273x65x57 -- and ``Vt_rel`` another 4.05 MB -- for consumers
        that are all O(surface): the boundary conditions, the mixing planes and
        post-processing. Each access allocates; do not put one in a per-node
        loop over a full block.

        Tolerates uninitialised data (does not raise), so it is safe to call on
        a partially built block. Public access is via :attr:`Vxrt_nd` and the
        per-component :attr:`Vx_nd`, :attr:`Vr_nd`, :attr:`Vt_nd`, which guard
        against uninitialised momenta first.

        Vt = rhorVt / (r * rho) is split into two sequential divisions to
        avoid allocating the r*rho temporary array.
        """
        rho = self._get_data_by_keys(("rho",), raise_uninit=False)
        rhoVx = self._get_data_by_keys(("rhoVx",), raise_uninit=False)
        rhoVr = self._get_data_by_keys(("rhoVr",), raise_uninit=False)
        rhorVt = self._get_data_by_keys(("rhorVt",), raise_uninit=False)
        r = self._get_data_by_keys(("r",), raise_uninit=False)
        out = util.empty(self.shape + (3,))
        np.divide(rhoVx, rho, out=out[..., 0])
        np.divide(rhoVr, rho, out=out[..., 1])
        np.divide(rhorVt, rho, out=out[..., 2])  # Vt = rhorVt/rho ...
        out[..., 2] /= r  # ... then /r, avoiding the r*rho temp
        return out

    @derived_array
    def _Vxyz(self):
        """Cartesian velocity components [m/s, m/s, m/s]"""
        _, Vxyz = util.pol_to_cart(self.xrt, self.Vxrt)
        return Vxyz

    @property
    def _xrt_nd(self):
        """Raw nondimensional polar coordinates (x/L_ref, r/L_ref, t)."""
        return self._get_data_by_keys(("x", "r", "t"))

    def _primitive_buffer(self, cache_key, shape):
        """Existing cached buffer for `cache_key`, unlocked for writing.

        The buffers are the very ones :func:`ember._struct.cached_array` hands to
        its wrapped function as ``out``, so reusing them keeps every pointer
        stable and allocates nothing after the first step.
        """
        entry = self._store.get(cache_key)
        out = None
        if entry is not None:
            out = entry[1]
            out.flags.writeable = True
        return _allocate_or_reuse(out, shape)

    def _cusp_lim(self):
        """Absolute limits of this block's cusp, or None if it has none.

        The seam correction in the kernels couples this block's own ``k=0``
        and ``k=nk-1`` faces, so a cusp is only meaningful as a pair of
        CuspPatches on exactly those two faces. A cusp whose other side is on
        another block would have the kernels correct the block against itself
        across the wrong faces, so it is refused here, where every step reads
        it, rather than left to pairing, which a single-row grid never does.
        """
        cusps = list(self.patches.cusp)
        if not cusps:
            return None
        k_faces = sorted(int(p.ijk_lim_abs[2, 0]) for p in cusps)
        if k_faces != [0, self.nk - 1]:
            raise ValueError(
                f"Block {self.label!r} has CuspPatches on k faces {k_faces}, but "
                f"a cusp joins a block's own k=0 and k={self.nk - 1} faces: both "
                "sides of the trailing edge must be on the same block, with a "
                "CuspPatch on each."
            )
        return cusps[0].ijk_lim_abs

    def _get_face_wall_arrays(self, non_wall_patches=None):
        """Get face wall indicator arrays (iwall, jwall, kwall).

        Parameters
        ----------
        non_wall_patches : list, optional
            Patches to treat as non-wall. Defaults to self.patches.permeable.

        Returns
        -------
        tuple[Array, Array, Array]
            - iwall: shape self.shape_iface, 0=wall, >0=non-wall
            - jwall: shape self.shape_jface, 0=wall, >0=non-wall
            - kwall: shape self.shape_kface, 0=wall, >0=non-wall
        """
        if self.ndim != 3:
            raise ValueError(
                f"Wall indicator requires 3D block (ndim=3), got ndim={self.ndim}"
            )

        if non_wall_patches is None:
            non_wall_patches = self.patches.permeable

        iwall = np.zeros(self.shape_iface, dtype=np.uint8)
        jwall = np.zeros(self.shape_jface, dtype=np.uint8)
        kwall = np.zeros(self.shape_kface, dtype=np.uint8)

        # Set interior faces to non-wall
        iwall[1:-1, :, :] = 1
        jwall[:, 1:-1, :] = 1
        kwall[:, :, 1:-1] = 1

        # Process non-wall patches
        for patch in non_wall_patches:
            ijk_face = patch.get_ijk_face()
            if patch.const_dim == 0:  # i-face patch
                iwall[*ijk_face.T] += 1
            elif patch.const_dim == 1:  # j-face patch
                jwall[*ijk_face.T] += 1
            elif patch.const_dim == 2:  # k-face patch
                kwall[*ijk_face.T] += 1

        return iwall, jwall, kwall

    def _boundary_wall_masks(self, non_wall_patches):
        """Six boundary-face wall masks for a Fortran kernel call.

        Keys walli1, wallni, wallj1, wallnj, wallk1, wallnk, each a float32
        array (0.0=wall, 1.0=free) shaped for splatting into the kernels. The
        full-volume face arrays from :meth:`_get_face_wall_arrays` are only a
        temporary here: just their boundary layers are kept.
        """
        iwall, jwall, kwall = self._get_face_wall_arrays(non_wall_patches)

        def _f(arr):
            return (arr != 0).astype(np.float32, order="F")

        return {
            "walli1": _f(iwall[0])[np.newaxis, :, :],
            "wallni": _f(iwall[-1])[np.newaxis, :, :],
            "wallj1": _f(jwall[:, 0, :])[:, np.newaxis, :],
            "wallnj": _f(jwall[:, -1, :])[:, np.newaxis, :],
            "wallk1": _f(kwall[:, :, 0])[:, :, np.newaxis],
            "wallnk": _f(kwall[:, :, -1])[:, :, np.newaxis],
        }

    def set_conserved(self, conserved):
        r"""Store conserved variables.

        The conserved variables are density, axial momentum, radial momentum, angular momentum, and total energy:

        .. math::

            \mathcal{U} = \begin{bmatrix} \rho \\ \rho V_x \\ \rho V_r \\ \rho r V_\theta \\ \rho e \end{bmatrix}

        where :math:`e = u + \frac{1}{2}(V_x^2 + V_r^2 + V_\theta^2)` is the total specific energy.

        Together, the five conserved variables uniquely determine the
        thermodynamic state and velocity field, and being most convenient for
        computational fluid dynamics calculations, are the primary data stored
        in the block. Other variables like pressure and temperature are
        computed from the conserved variables via the equation of state in
        :py:attr:`Block.fluid <ember.block.Block.fluid>`.

        Parameters
        ----------
        conserved : array-like, shape (..., 5)
            Dimensional conserved variables with components along the last axis. Each component must broadcast to block shape and be finite. Density must be >0.

        """

        conserved = np.array(conserved, dtype=float)
        if conserved.shape[-1] != 5:
            raise ValueError(
                f"Expected conserved shape (..., 5), but got {conserved.shape}"
            )
        if np.any(conserved[..., 0] <= 0):
            raise ValueError("Density (conserved[..., 0]) must be positive.")
        if np.any(~np.isfinite(conserved)):
            raise ValueError("Conserved variables must be finite.")

        keys = ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
        conserved[..., 0] /= self.fluid.rho_ref
        conserved[..., 1] /= self.fluid.rhoV_ref
        conserved[..., 2] /= self.fluid.rhoV_ref
        conserved[..., 3] /= self.fluid.rhoV_ref * self.L_ref
        conserved[..., 4] /= self.fluid.P_ref
        self._set_data_by_keys(keys, conserved)

    def set_fac_lam(self, fac_lam):
        """Store the prescribed laminar fraction.

        See :py:attr:`Block.fac_lam <ember.block.Block.fac_lam>` for more details.

        Parameters
        ----------
        fac_lam : array-like
            Laminar fraction [-], 1 fully laminar and 0 fully turbulent. Must
            lie in [0, 1] and broadcast to block shape.

        """
        fac_lam = np.asarray(fac_lam)
        if np.any(~np.isfinite(fac_lam)) or np.any(fac_lam < 0) or np.any(fac_lam > 1):
            raise ValueError("fac_lam must be finite and in [0, 1].")
        self._set_data_by_keys(("fac_lam",), fac_lam)

    def set_field(self, name, value):
        """Store a nodal field under a name, to go with the block.

        It is then read from :attr:`fields`, and carried by slices, copies and files, by cuts and
        by interpolation to other grids. It is kept in the units given, whatever the
        reference scales.

        A new name takes a wider array for all the data, and one copy to it. So set new fields
        first, as views taken before then, such as ``block[0]``, raise when next used. A name
        that is there already is written over, and that can also be done through a view.

        To work on an array once, as with :meth:`grad`, there is no need of a name.

        Parameters
        ----------
        name : str
            A Python identifier with no leading underscore, that is not one of the names
            that the block uses for its raw data and metadata, such as ``rho`` or ``fluid``.
        value : array-like
            Must be finite, and broadcast to block shape.

        Examples
        --------
        ::

            # example: field
            from ember.block import Block
            import numpy as np

            b = Block((4,))
            b.set_field("c", np.linspace(0.0, 1.5, 4))
            print(b.fields["c"])      # [0.  0.5 1.  1.5]
            print(b[1:3].fields["c"]) # [0.5 1. ]
            print(list(b.fields))     # ['c']

        """
        self._raise_if_frozen("a field")
        self._check_layout()
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name.startswith("_")
            or name in self._data_keys
            or name in self._metadata
            or name in ("fluid", "patches", *self._defaults)
        ):
            raise ValueError(
                f"A field cannot be called {name!r}: it needs a Python identifier with no "
                f"leading underscore that the block does not use for its own data."
            )
        value = np.asarray(value, dtype=np.float32)
        if np.any(~np.isfinite(value)):
            raise ValueError(f"Field {name!r} must be finite.")
        if name not in self._data_inds:
            patches = self._metadata["patches"]
            if patches._block is not self:
                raise ValueError(
                    f"Field {name!r} is new, and cannot be added through a view: set it on "
                    f"the whole block, or on a copy() of this."
                )
            # Before anything is altered
            try:
                np.broadcast_to(value if self.ndim else value.squeeze(), self.shape)
            except ValueError:
                raise ValueError(
                    f"Cannot set {name!r} from a value of shape {value.shape}, which "
                    f"does not broadcast to the data shape {self.shape}."
                ) from None
            self._add_variable(name)
            # These go with the nodes before, and raise if used
            _, cells = self._store.pop("cells", (None, None))
            if cells is not None:
                cells._versions["_layout"] += 1
            for patch in patches:
                patch._take_views(self)
        self._set_data_by_keys((name,), value)

    def set_fluid(self, fluid_new):
        """Set equation of state preserving any existing flow field.

        An equation of state, encapsulated in a :class:`~ember.fluid.PerfectFluid` instance, must
        be set before any thermodynamic properties can be computed.

        If an old fluid is already set, dimensional density, temperature, and
        velocities are read out, the fluid instance is swapped, and the
        stored flow field is rewritten using the new fluid's reference scales and
        datum levels.

        Parameters
        ----------
        fluid_new : Fluid
            New fluid / equation of state object.

        See Also
        --------
        ember.grid.Grid.set_fluid : Apply to every block in a Grid at once.
            Prefer this when the block is part of a Grid, rather than looping
            over blocks and calling this method individually.

        """
        # Re-expressing the stored field is only meaningful when there is a
        # field to re-express: a block whose storage was allocated but never
        # written -- a boundary patch's average block, say -- holds arbitrary
        # values, which an equation of state that inverts numerically rightly
        # refuses. Radius is deliberately absent from this list; it is read
        # tolerantly below and takes no part in the thermodynamic state, so a
        # block with a flow field but no coordinates yet must still be
        # re-expressed onto the new fluid's reference scales.
        has_old = "fluid" in self._metadata and all(
            self._versions[key] for key in ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
        )
        if has_old:
            old = self.fluid
            # Read dimensional thermodynamic state
            rho_nd, u_nd = self._rho_nd_uninit, self._u_nd_uninit
            T_nd = old.get_T(rho_nd, u_nd)
            P_nd = old.get_P(rho_nd, u_nd)
            T = T_nd * old.T_ref
            P = P_nd * old.P_ref
            # Read dimensional velocities
            Vxrt_nd = self._Vxrt_nd_uninit
            Vx_nd, Vr_nd, Vt_nd = Vxrt_nd[..., 0], Vxrt_nd[..., 1], Vxrt_nd[..., 2]
            Vx = Vx_nd * old.V_ref
            Vr = Vr_nd * old.V_ref
            Vt = Vt_nd * old.V_ref

        old_mu_ref = self._mu_ref
        self._set_metadata_by_key("fluid", fluid_new)
        self._rescale_mu_turb(old_mu_ref)

        if has_old:
            # Recompute nondimensional state with new fluid
            rho_nd_new, u_nd_new = fluid_new.set_P_T(
                P / fluid_new.P_ref, T / fluid_new.T_ref
            )
            Vx_nd_new = Vx / fluid_new.V_ref
            Vr_nd_new = Vr / fluid_new.V_ref
            Vt_nd_new = Vt / fluid_new.V_ref
            r_nd = self._get_data_by_keys(("r",), raise_uninit=False)
            halfVsq = 0.5 * (Vx_nd_new**2 + Vr_nd_new**2 + Vt_nd_new**2)

            self._set_data_by_keys(("rho",), rho_nd_new, store_init=False)
            self._set_data_by_keys(("rhoVx",), rho_nd_new * Vx_nd_new, store_init=False)
            self._set_data_by_keys(("rhoVr",), rho_nd_new * Vr_nd_new, store_init=False)
            self._set_data_by_keys(
                ("rhorVt",), rho_nd_new * r_nd * Vt_nd_new, store_init=False
            )
            self._set_data_by_keys(
                ("rhoe",),
                rho_nd_new * (u_nd_new + halfVsq),
                store_init=False,
            )

            self.clear_cache()

        # The stored field now reads against the new scales; the patches still
        # hold values nondimensionalised against the old ones. Re-derive them
        # before anything can impose a stale target, which raises nothing and
        # shows up several steps into a march as a diverged boundary.
        self._update_ref_scales()

    def set_h_s(self, h, s):
        """Store enthalpy and entropy.

        Set the thermodynamic state by specifying static enthalpy and entropy per unit mass. The velocity field, if present, is preserved.

        Parameters
        ----------
        h : array-like
            Specific static enthalpy [J/kg]. Must be finite and broadcast to block shape.
        s : array-like
            Specific entropy [J/kg/K]. Must be finite and broadcast to block shape.

        """
        h, s = _listlike_to_array(h), _listlike_to_array(s)

        if np.any(~np.isfinite(h)):
            raise ValueError("Enthalpy must be finite.")
        if np.any(~np.isfinite(s)):
            raise ValueError("Entropy must be finite.")

        self._set_rho_u_nd(
            *self.fluid.set_h_s(h / self.fluid.u_ref, s / self.fluid.Rgas_ref)
        )

    def set_L_ref(self, L_ref):
        """Set reference length scale preserving existing dimensional values.

        The underlying block data is stored in a nondimensional form for
        reasons of numerical precision. For example, :py:attr:`Block.r <ember.block.Block.r>` is
        actually stored as radius normalised by the reference length scale
        with the raw value accessible as :py:attr:`Block.r_nd <ember.block.Block.r_nd>`.

        Note that the :py:attr:`Block.fluid <ember.block.Block.fluid>` instance specifies additional reference scales needed to make thermodynamic properties non-dimensional.

        This method sets a new reference length, rescaling stored
        nondimensional coordinates and angular momentum so that dimensional
        values are preserved.

        Parameters
        ----------
        L_ref : float
            Reference length scale [m]. Should be scalar, positive, and finite.

        """

        if not np.isscalar(L_ref) or L_ref <= 0 or not np.isfinite(L_ref):
            raise ValueError("L_ref must be a positive finite scalar.")

        old_L_ref, old_mu_ref = self.L_ref, self._mu_ref
        self._set_metadata_by_key("L_ref", np.float32(L_ref))
        self._rescale_mu_turb(old_mu_ref)
        L_fac = np.float32(old_L_ref / L_ref)

        q = self.conserved_nd
        q[..., 3] *= L_fac

        self._set_data_by_keys(
            ("x",),
            self._get_data_by_keys(("x",), raise_uninit=False) * L_fac,
            store_init=False,
        )
        self._set_data_by_keys(
            ("r",),
            self._get_data_by_keys(("r",), raise_uninit=False) * L_fac,
            store_init=False,
        )
        self._set_data_by_keys(
            ("wdist",),
            self._get_data_by_keys(("wdist",), raise_uninit=False) * L_fac,
            store_init=False,
        )

        self.clear_cache()

        # As in set_fluid: the patches hold values nondimensionalised against
        # the old length scale, including the coordinates of the averaged block
        # a surface-of-revolution patch carries. Only reachable by setting the
        # length scale after attaching the patches; attach_to_block builds those
        # at the right scale to begin with.
        self._update_ref_scales()

    def set_label(self, label):
        """Set a string label describing the block.

        Parameters
        ----------
        label : str
            Descriptive label for the block.

        """
        self._set_metadata_by_key("label", label)

    def set_mu_turb(self, mu_turb):
        """Store turbulent viscosity.

        See :py:attr:`Block.mu_turb <ember.block.Block.mu_turb>` for more details.

        Parameters
        ----------
        mu_turb : array-like
            Turbulent viscosity [kg/m/s]. Must be >=0 and finite, and broadcast to block shape.

        """
        mu_turb = _listlike_to_array(mu_turb)
        if np.any(mu_turb < 0) or np.any(~np.isfinite(mu_turb)):
            raise ValueError("mu_turb must be positive and finite.")
        self._set_data_by_keys(("mu_turb",), mu_turb / self._mu_ref)

    def set_Nb(self, Nb):
        """Set number of blades in the row containing this block.

        Used to determine circumferential periodicity.

        Parameters
        ----------
        Nb : int
            Number of blades in the row containing this block [-].

        """
        self._set_metadata_by_key("Nb", int(Nb))

    def set_Omega(self, Omega):
        """Set reference frame angular velocity.

        Properties suffixed ``_rel`` are defined in the rotating reference
        frame spinning at this angular velocity.

        Parameters
        ----------
        Omega : float
            Angular velocity of the rotating reference frame [rad/s].

        """
        self._set_metadata_by_key("Omega", np.float32(Omega))

    def set_P_h(self, P, h):
        """Store static pressure and enthalpy.

        Set the thermodynamic state by specifying static pressure and specific static
        enthalpy. The velocity field, if present, is preserved.

        Parameters
        ----------
        P : array-like
            Static pressure [Pa]. Must be positive, finite, and broadcast to block shape.
        h : array-like
            Specific static enthalpy [J/kg]. Must be finite and broadcast to block shape.

        """
        P, h = _listlike_to_array(P), _listlike_to_array(h)
        if np.any(P <= 0) or np.any(~np.isfinite(P)):
            raise ValueError("Pressure must be positive and finite.")
        if np.any(~np.isfinite(h)):
            raise ValueError("Enthalpy must be finite.")

        self._set_rho_u_nd(
            *self.fluid.set_P_h(P / self.fluid.P_ref, h / self.fluid.u_ref)
        )

    def set_P_rho(self, P, rho):
        """Store static pressure and density.

        Set the thermodynamic state by specifying static pressure and density. The
        velocity field, if present, is preserved.

        Parameters
        ----------
        P : array-like
            Static pressure [Pa]. Must be positive, finite, and broadcast to block shape.
        rho : array-like
            Density [kg/m^3]. Must be positive, finite, and broadcast to block shape.

        """
        P, rho = _listlike_to_array(P), _listlike_to_array(rho)
        if np.any(P <= 0) or np.any(~np.isfinite(P)):
            raise ValueError("Pressure must be positive and finite.")
        if np.any(rho <= 0) or np.any(~np.isfinite(rho)):
            raise ValueError("Density must be positive and finite.")

        self.set_P_rho_nd(P / self.fluid.P_ref, rho / self.fluid.rho_ref)

    def set_P_rho_nd(self, P_nd, rho_nd):
        """Store static pressure and density, nondimensional inputs.

        Set the thermodynamic state by specifying nondimensional static pressure and
        density. The velocity field, if present, is preserved.

        Parameters
        ----------
        P_nd : array-like
            Static pressure normalised by ``fluid.P_ref`` [--]. Should be positive and
            finite; no validation is performed as this setter is on the hot path for
            boundary condition application.
        rho_nd : array-like
            Density normalised by ``fluid.rho_ref`` [--]. Should be positive and
            finite; no validation is performed.

        """
        self._set_rho_u_nd(*self.fluid.set_P_rho(P_nd, rho_nd))

    def set_P_s(self, P, s):
        """Store static pressure and entropy.

        Set the thermodynamic state by specifying static pressure and entropy per
        unit mass. The velocity field, if present, is preserved.

        Parameters
        ----------
        P : array-like
            Static pressure [Pa]. Must be positive, finite, and broadcast to block shape.
        s : array-like
            Specific entropy [J/kg/K]. Must be finite and broadcast to block shape.

        """
        P, s = _listlike_to_array(P), _listlike_to_array(s)
        if np.any(P <= 0) or np.any(~np.isfinite(P)):
            raise ValueError("Pressure must be positive and finite.")
        if np.any(~np.isfinite(s)):
            raise ValueError("Entropy must be finite.")

        rho_nd, u_nd = self.fluid.set_P_s(P / self.fluid.P_ref, s / self.fluid.Rgas_ref)
        self._set_rho_u_nd(rho_nd, u_nd)

    def set_P_T(self, P, T):
        """Store static pressure and temperature.

        Set the thermodynamic state by specifying static pressure and temperature. The velocity field, if present, is preserved.

        Parameters
        ----------
        P : array-like
            Static pressure [Pa]. Must be positive, finite, and broadcast to block shape.
        T : array-like
            Temperature [K]. Must be positive, finite, and broadcast to block shape.

        """
        P, T = _listlike_to_array(P), _listlike_to_array(T)

        if np.any(P <= 0) or np.any(~np.isfinite(P)):
            raise ValueError("Pressure must be positive and finite.")
        if np.any(T <= 0) or np.any(~np.isfinite(T)):
            raise ValueError("Temperature must be positive and finite.")

        self._set_rho_u_nd(
            *self.fluid.set_P_T(P / self.fluid.P_ref, T / self.fluid.T_ref)
        )

    def set_r(self, r):
        """Store radial coordinates.

        Parameters
        ----------
        r : array-like
            Radial coordinates [m]. Must be >0 and finite, and broadcast to block shape.

        """
        r = _listlike_to_array(r)

        if np.any(r <= 0) or np.any(~np.isfinite(r)):
            raise ValueError("Radial coordinate must be positive and finite.")

        # Preserve angular momentum by scaling rhorVt
        # Both old and new r are nondim, so the ratio is L_ref-independent
        r_nd = r / self.L_ref
        r_old = self._get_data_by_keys(("r",), raise_uninit=False)
        rhorVt_old = self._get_data_by_keys(("rhorVt",), raise_uninit=False)
        rhorVt_new = rhorVt_old * r_nd / r_old

        self._set_data_by_keys(("rhorVt",), rhorVt_new, store_init=False)
        self._set_data_by_keys(("r",), r_nd)

    def set_rho_s(self, rho, s):
        """Store density and entropy.

        Set the thermodynamic state by specifying density and entropy per unit mass.
        The velocity field, if present, is preserved.

        Parameters
        ----------
        rho : array-like
            Density [kg/m^3]. Must be positive, finite, and broadcast to block shape.
        s : array-like
            Specific entropy [J/kg/K]. Must be finite and broadcast to block shape.

        """
        rho, s = _listlike_to_array(rho), _listlike_to_array(s)
        if np.any(rho <= 0) or np.any(~np.isfinite(rho)):
            raise ValueError("Density must be positive and finite.")
        if np.any(~np.isfinite(s)):
            raise ValueError("Entropy must be finite.")

        self._set_rho_u_nd(
            *self.fluid.set_rho_s(rho / self.fluid.rho_ref, s / self.fluid.Rgas_ref)
        )

    def set_rho_u(self, rho, u):
        """Store density and internal energy.

        Set the thermodynamic state by specifying density and internal energy
        per unit mass. The velocity field, if present, is preserved.

        Parameters
        ----------
        rho : array-like
            Density [kg/m^3]. Must be positive, finite, and broadcast to block shape.
        u : array-like
            Specific internal energy [J/kg]. Must be finite and broadcast to block shape.

        """
        rho, u = _listlike_to_array(rho), _listlike_to_array(u)

        if np.any(rho <= 0) or np.any(~np.isfinite(rho)):
            raise ValueError("Density must be positive and finite.")

        if np.any(~np.isfinite(u)):
            raise ValueError("Internal energy must be finite.")

        self._set_rho_u_nd(rho / self.fluid.rho_ref, u / self.fluid.u_ref)

    def set_rho_u_Vxrt_nd(self, rho_nd, u_nd, Vx_nd, Vr_nd, Vt_nd):
        r"""Write conserved variables from non-dimensional density, internal energy, and velocity components.

        Low-level, no-validation setter on the boundary-condition hot path: all
        inputs are non-dimensionalised by the fluid reference scales. The
        velocity components are supplied explicitly, so the internal energy
        follows from

        .. math::

            e = u + \tfrac{1}{2}(V_x^2 + V_r^2 + V_\theta^2).

        Boundary conditions own the physics that produces ``(rho, u)`` and the
        velocity vector (e.g. ``fluid.set_P_s`` or ``fluid.set_rho_s`` followed
        by a flow-angle or energy-equation reconstruction) and then call this
        primitive to store the result.

        Parameters
        ----------
        rho_nd : array-like
            Non-dimensional density. Must broadcast to block shape.
        u_nd : array-like
            Non-dimensional specific internal energy. Must broadcast to block shape.
        Vx_nd : array-like
            Non-dimensional axial velocity. Must broadcast to block shape.
        Vr_nd : array-like
            Non-dimensional radial velocity. Must broadcast to block shape.
        Vt_nd : array-like
            Non-dimensional tangential velocity. Must broadcast to block shape.

        """
        r_nd = self._get_data_by_keys(("r",), raise_uninit=False)

        keys = ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
        i0 = self._data_inds["rho"]  # rho..rhoe are consecutive at i0..i0+4

        # Fused Fortran pass into Block.scratch (see its docstring's consumer
        # list) rather than a chain of np.multiply(out=...): on the small,
        # patch-face-sized arrays this runs on, per-call numpy dispatch
        # dominates the arithmetic. The kernel cannot write _data directly --
        # for a patch's block_view it is a non-contiguous slice, which f2py
        # refuses as intent(inout) -- so it lands in scratch and this copies
        # once. _bcast_if_needed keeps the docstring's "inputs may
        # broadcast" contract while skipping the cost when they already match.
        shape = self.shape
        # The arena is flat, so carve the nodal view this kernel writes.
        # The kernel is pointwise, so it takes every input flat; order="F"
        # ravels a contiguous input as a free view, as `nodal` is read below.
        nodal = _buffers.carve_view(self.scratch, shape + (5,))
        ember.fortran.set_rho_u_vxrt_write(
            *(
                np.ravel(_bcast_if_needed(a, shape), order="F")
                for a in (rho_nd, u_nd, Vx_nd, Vr_nd, Vt_nd, r_nd)
            ),
            nodal.reshape(-1, 5, order="F"),
        )
        self._data[..., i0 : i0 + 5] = nodal

        for k in keys:
            self._versions[k] += 1

    def set_rpm(self, rpm):
        """Set reference frame angular velocity in revolutions per minute.

        Converts to rad/s and calls :meth:`set_Omega`.

        Parameters
        ----------
        rpm : float
            Angular velocity of the rotating reference frame [rpm].

        """
        self.set_Omega(rpm * np.pi / 30.0)

    def set_t(self, t):
        """Store circumferential coordinates.

        Parameters
        ----------
        t : array-like
            Circumferential coordinates [rad]. Must be finite and broadcast to block shape.

        """

        if np.any(~np.isfinite(t)):
            raise ValueError("Circumferential coordinates must be finite.")

        self._set_data_by_keys(("t",), t)

    def set_T_s(self, T, s):
        """Store temperature and entropy.

        Set the thermodynamic state by specifying static temperature and entropy per
        unit mass. The velocity field, if present, is preserved.

        Parameters
        ----------
        T : array-like
            Temperature [K]. Must be positive, finite, and broadcast to block shape.
        s : array-like
            Specific entropy [J/kg/K]. Must be finite and broadcast to block shape.

        """
        T, s = _listlike_to_array(T), _listlike_to_array(s)
        if np.any(T <= 0) or np.any(~np.isfinite(T)):
            raise ValueError("Temperature must be positive and finite.")
        if np.any(~np.isfinite(s)):
            raise ValueError("Entropy must be finite.")

        self._set_rho_u_nd(
            *self.fluid.set_T_s(T / self.fluid.T_ref, s / self.fluid.Rgas_ref)
        )

    def set_V_Alpha_Beta(self, V, Alpha, Beta):
        r"""Set the velocity vector from speed, yaw angle, and pitch angle.

        The velocity components are

        .. math::

            \begin{aligned}
            V_x      &= V \cos\beta\cos\alpha \\
            V_r      &= V \sin\beta\cos\alpha \\
            V_\theta &= V \sin\alpha
            \end{aligned}

        where :math:`\alpha` is the yaw angle and :math:`\beta` is the pitch
        angle. Trigonometric identities are used to avoid the
        :math:`\tan 90^\circ` singularity.

        Parameters
        ----------
        V : array-like
            Velocity magnitude [m/s]. Must broadcast to block shape.
        Alpha : array-like
            Yaw angle :math:`\alpha` [deg]. Must broadcast to block shape.
        Beta : array-like
            Pitch angle :math:`\beta` [deg]. Must broadcast to block shape.

        """
        V = np.asarray(V)
        # Use trigonometric identities to avoid tan(90 deg) singularity
        cosAlpha = np.cos(np.radians(Alpha))
        sinAlpha = np.sin(np.radians(Alpha))
        cosBeta = np.cos(np.radians(Beta))
        sinBeta = np.sin(np.radians(Beta))

        Vxrt = (
            np.stack(
                (
                    cosBeta * cosAlpha,
                    sinBeta * cosAlpha,
                    sinAlpha,
                ),
                axis=-1,
            )
            * V[..., None]
        )

        self.set_Vx(Vxrt[..., 0])
        self.set_Vr(Vxrt[..., 1])
        self.set_Vt(Vxrt[..., 2])

    def set_Vr(self, Vr):
        """Store radial velocity.

        The thermodynamic state (density and internal energy) is preserved, so
        this may be called before or after a thermodynamic setter such as
        :py:meth:`set_P_T` when building up a flow field.

        If you are setting all three velocity components, prefer
        :meth:`set_Vxrt`, which updates the internal energy only once instead
        of three times for all components.

        Parameters
        ----------
        Vr : array-like
            Radial velocity [m/s]. Must be finite and broadcast to block shape.
        """

        if np.any(~np.isfinite(Vr)):
            raise ValueError("Radial velocity must be finite.")

        rho_nd, u_nd = self._rho_nd_uninit, self._u_nd_uninit
        self._set_data_by_keys(("rhoVr",), rho_nd * Vr / self._V_ref)
        self._update_rhoe_nd(rho_nd, u_nd)

    def set_Vt(self, Vt):
        """Store circumferential velocity.

        The thermodynamic state (density and internal energy) is preserved, so
        this may be called before or after a thermodynamic setter such as
        :py:meth:`set_P_T` when building up a flow field.

        If you are setting all three velocity components, prefer
        :meth:`set_Vxrt`, which updates the internal energy only once instead
        of three times for all components.

        Parameters
        ----------
        Vt : array-like
            Circumferential velocity [m/s]. Must be finite and broadcast to block shape.
        """

        if np.any(~np.isfinite(Vt)):
            raise ValueError("Circumferential velocity must be finite.")

        rho_nd, u_nd = self._rho_nd_uninit, self._u_nd_uninit
        r_nd = self._get_data_by_keys(("r",), raise_uninit=False)
        self._set_data_by_keys(("rhorVt",), rho_nd * r_nd * Vt / self._V_ref)
        self._update_rhoe_nd(rho_nd, u_nd)

    def set_Vx(self, Vx):
        """Store axial velocity.

        The thermodynamic state (density and internal energy) is preserved, so
        this may be called before or after a thermodynamic setter such as
        :py:meth:`set_P_T` when building up a flow field.

        If you are setting all three velocity components, prefer
        :meth:`set_Vxrt`, which updates the internal energy only once instead
        of three times for all components.

        Parameters
        ----------
        Vx : array-like
            Axial velocity [m/s]. Must be finite and broadcast to block shape.
        """

        if np.any(~np.isfinite(Vx)):
            raise ValueError("Axial velocity must be finite.")

        rho_nd, u_nd = self._rho_nd_uninit, self._u_nd_uninit
        self._set_data_by_keys(("rhoVx",), rho_nd * Vx / self._V_ref)
        self._update_rhoe_nd(rho_nd, u_nd)

    def set_Vxrt(self, Vxrt):
        """Store polar velocity components from a single array.

        More efficient than three separate :meth:`set_Vx`, :meth:`set_Vr`,
        :meth:`set_Vt` calls as the energy update is performed only once.

        The thermodynamic state (density and internal energy) is preserved, so
        this may be called before or after a thermodynamic setter such as
        :py:meth:`set_P_T` when building up a flow field.

        Parameters
        ----------
        Vxrt : array-like, shape (..., 3)
            Polar velocity components [m/s], with Vx, Vr, Vt along the last
            axis. Must be finite and broadcast to block shape.

        """

        Vxrt = np.asarray(Vxrt)
        if Vxrt.shape[-1] != 3:
            raise ValueError(f"Expected Vxrt shape (..., 3), but got {Vxrt.shape}")

        if np.any(~np.isfinite(Vxrt)):
            raise ValueError("Velocity components must be finite.")

        Vx, Vr, Vt = Vxrt[..., 0], Vxrt[..., 1], Vxrt[..., 2]
        rho_nd, u_nd = self._rho_nd_uninit, self._u_nd_uninit
        r_nd = self._get_data_by_keys(("r",), raise_uninit=False)
        self._set_data_by_keys(("rhoVx",), rho_nd * Vx / self._V_ref)
        self._set_data_by_keys(("rhoVr",), rho_nd * Vr / self._V_ref)
        self._set_data_by_keys(("rhorVt",), rho_nd * r_nd * Vt / self._V_ref)
        self._update_rhoe_nd(rho_nd, u_nd)

    def set_wdist(self, wdist):
        """Store distance to nearest wall.

        See :py:attr:`Block.wdist <ember.block.Block.wdist>` for more details.

        Parameters
        ----------
        wdist : array-like
            Distance to nearest viscous wall [m]. Must be >=0 and finite,
            and broadcast to block shape.

        """
        wdist = _listlike_to_array(wdist)
        if np.any(wdist < 0) or np.any(~np.isfinite(wdist)):
            raise ValueError("wdist must be positive and finite.")
        self._set_data_by_keys(("wdist",), wdist / self.L_ref)

    def set_x(self, x):
        """Store axial coordinates.

        Parameters
        ----------
        x : array-like
            Axial coordinates [m]. Must be finite and broadcast to block shape.

        """
        if np.any(~np.isfinite(x)):
            raise ValueError("Axial coordinates must be finite.")
        self._set_data_by_keys(("x",), x / self.L_ref)

    def set_xrt(self, xrt):
        """Store polar coordinates from a single array.

        Parameters
        ----------
        xrt : array-like, shape (..., 3)
            Polar coordinates, with x [m], r [m], t [rad] along the last axis.
            Must be finite and broadcast to block shape.

        """

        xrt = np.asarray(xrt)
        if xrt.shape[-1] != 3:
            raise ValueError(f"Expected xrt shape (..., 3), but got {xrt.shape}")

        x, r, t = xrt[..., 0], xrt[..., 1], xrt[..., 2]
        self.set_x(x)
        self.set_r(r)
        self.set_t(t)

    def set_xyz(self, xyz):
        r"""Store Cartesian coordinates, converted to polar on write.

        Converts to polar coordinates via:

        .. math::

            r = \sqrt{y^2 + z^2}

            \theta = \mathrm{arctan2}(-z,\, y)

        Parameters
        ----------
        xyz : array-like, shape (..., 3)
            Cartesian coordinates [m], with x, y, z along the last axis. Must be finite and broadcast to block shape.

        """

        xyz = np.asarray(xyz)
        if xyz.shape[-1] != 3:
            raise ValueError(f"Expected xyz shape (..., 3), but got {xyz.shape}")

        if np.any(~np.isfinite(xyz)):
            raise ValueError("Cartesian coordinates must be finite.")

        x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
        # ember uses z = -r * sin(t), so t = arctan2(-z, y)
        r = np.sqrt(y**2 + z**2)
        t = np.arctan2(-z, y)
        self.set_x(x)
        self.set_r(r)
        self.set_t(t)

    def get_Mas_rel(self, I_ref, s_ref):
        r"""Isentropic relative Mach number :math:`\mathit{Ma}_s^\mathrm{rel}` [--], nodal array.

        :meth:`get_Vs_rel` over the sound speed of the same isentropic state,
        the one at entropy `s_ref` and the local static pressure:

        .. math::
            \mathit{Ma}_s^\mathrm{rel} = \frac{V_s^\mathrm{rel}}{a(p, s_\mathrm{ref})}

        Not over the local sound speed :attr:`a`, which at an adiabatic wall
        has recovered to nearly the stagnation value. For a perfect gas with
        :math:`\Omega = 0` this is the familiar

        .. math::
            \mathit{Ma}_s = \sqrt{\frac{2}{\gamma - 1}\left[
                \left(\frac{p_{0,\mathrm{ref}}}{p}\right)^{(\gamma-1)/\gamma}
                - 1\right]}

        Passing the block's own :attr:`I` and :attr:`s` returns
        :attr:`Ma_rel`. See :meth:`get_Vs_rel` for the choice of reference.

        Parameters
        ----------
        I_ref : array-like
            Reference rothalpy [J/kg], on the same fluid datum as this block
            (see :ref:`datum-state`). Must broadcast to block shape.
        s_ref : array-like
            Reference specific entropy [J/kg/K]. Must broadcast to block shape.

        Returns
        -------
        Array
            Isentropic relative Mach number [--], read-only, block shape.

        """
        I_ref, rho_nd, u_nd = self._isentropic_from(I_ref, s_ref)
        a_is = self.fluid.get_a(rho_nd, u_nd) * self.fluid.V_ref
        out = self._Vs_rel_from(I_ref, rho_nd, u_nd) / a_is
        out.flags.writeable = False
        return out

    def get_Vs_rel(self, I_ref, s_ref):
        r"""Isentropic relative velocity :math:`V_s^\mathrm{rel}` [m/s], nodal array.

        The relative speed the flow would reach expanding isentropically from
        a reference state of rothalpy `I_ref` and entropy `s_ref` to the local
        static pressure, in this block's frame:

        .. math::
            V_s^\mathrm{rel} = \sqrt{2\left(I_\mathrm{ref}
                + \tfrac{1}{2}U^2 - h(p, s_\mathrm{ref})\right)}

        Rothalpy rather than :attr:`ho_rel` or a stagnation pressure, because
        in steady adiabatic inviscid flow it is constant along a streamline in
        any frame, while :math:`h_0^\mathrm{rel} = I + \tfrac{1}{2}U^2` rises
        with radius. The reference is then valid wherever on the streamline it
        was taken, with no radius to carry alongside it. With
        :math:`\Omega = 0` it is the stagnation enthalpy :math:`h_0`.

        Typically the reference is the inlet state of a row, so that
        :math:`V_s^\mathrm{rel}` is the speed the flow would have reached with
        no loss. Passing the block's own :attr:`I` and :attr:`s` returns
        :attr:`V_rel`. Where the reference entropy exceeds what the local
        pressure allows, the expansion would need negative kinetic energy and
        the result is clipped to zero.

        Not a velocity component: :attr:`Vx`, :attr:`Vr`, :attr:`Vt` and
        :attr:`Vm` are, but the subscript here means isentropic.
        :meth:`get_Mas_rel` gives the corresponding Mach number.

        Parameters
        ----------
        I_ref : array-like
            Reference rothalpy [J/kg], on the same fluid datum as this block
            (see :ref:`datum-state`). Must broadcast to block shape.
        s_ref : array-like
            Reference specific entropy [J/kg/K]. Must broadcast to block shape.

        Returns
        -------
        Array
            Isentropic relative velocity [m/s], read-only, block shape.

        """
        # Straight from the equation of state, with no block copy, as P_rot
        out = self._Vs_rel_from(*self._isentropic_from(I_ref, s_ref))
        out.flags.writeable = False
        return out

    def copy(self, keep_patches=True):
        """Return an independent copy of this block.

        All data arrays, metadata, and derived-property caches are copied so
        that modifications to the returned block do not affect the original.
        Patches are copied by default with :meth:`~ember.patch.Patch.copy`, so
        each block owns its own patch objects carrying the same boundary
        conditions; pass ``keep_patches=False`` to get a copy with an empty
        patch collection instead.

        Parameters
        ----------
        keep_patches : bool, optional
            If True (default), all patches are copied onto the new block.
            If False, the returned block has no patches attached.

        Returns
        -------
        Block
            An independent copy of this block.

        """
        out = super().copy()

        if not keep_patches:
            out._set_metadata_by_key(
                "patches", ember.collections.BlockPatchCollection(out)
            )
            return out

        patches = ember.collections.BlockPatchCollection(out)
        patches.extend([patch.copy() for patch in self.patches])
        out._set_metadata_by_key("patches", patches)

        return out

    def empty(self, shape=()):
        """Create a new uninitialised block with the same metadata and no patches.

        Data all NaN and the other metadata shallow-copied, except that the
        patch collection is the new block's own and empty. Patches describe the faces
        of the block they were placed on, which a block of another shape does
        not have, and a shallow copy of the metadata would otherwise hand the
        new block the original's live collection: its patches then changed
        with the new block's, and a pickle of the new block carried the
        original.

        Parameters
        ----------
        shape : tuple, optional
            Shape of the new array. Defaults to scalar.

        Returns
        -------
        Block
            A new uninitialised block with copied metadata and no patches.

        """
        out = super().empty(shape)
        out._metadata["patches"] = ember.collections.BlockPatchCollection(out)
        return out

    def grad(self, f):
        r"""Gradient of a nodal array `f` in the cells of a 3D block.

        ::

            g = block.grad(block.P)  # Shape (ni-1, nj-1, nk-1, 3)
            g = block.grad(block.P / block.rho)

        The components are :math:`(\partial f/\partial x, \partial f/\partial r,
        (1/r)\,\partial f/\partial\theta)`, on the last axis as for :attr:`Vxrt`. The face areas
        :attr:`dAi`, :attr:`dAj` and :attr:`dAk` have theirs on the first. See
        :ref:`block-cells` for the calculation.

        .. warning::

            The result is the plain derivatives of the numbers given. For :attr:`Vr`,
            :attr:`Vt`, :attr:`Vt_rel`, or an array made from one that is still a component
            along :math:`r` or :math:`\theta`, such as :attr:`rhoVr`, these are not the gradient of
            the velocity: as those directions turn with :math:`\theta`, it has further terms
            such as :math:`V_\theta/r`. Use :attr:`vorticity` or :attr:`strain_rate`, or add the
            terms. :attr:`Vx`, magnitudes such as :attr:`V`, and the angular momentum
            :math:`r V_\theta` are scalars, and need none.

        With the terms added, the divergence of the velocity is::

            c = block.cells
            div = (block.grad(block.Vx)[..., 0] + block.grad(block.Vr)[..., 1]
                   + block.grad(block.Vt)[..., 2] + c.Vr / c.r)

        Parameters
        ----------
        f : Array, shape (ni, nj, nk)
            One number for each node.

        Returns
        -------
        Array, shape (ni-1, nj-1, nk-1, 3)
            Gradient, in the units of `f` per metre. Read-only, and not cached, so keep it if
            it is wanted again.

        """
        self._check_has_cells("grad")
        f = np.asarray(f)
        if f.shape != self.shape:
            raise ValueError(
                f"grad needs an array of one number for each node, of shape "
                f"{self.shape}, not {f.shape}."
            )
        out = util.empty((*self.shape_cell, 3))
        _cells.gradient(self, f, 1.0 / self.L_ref, out)
        out.flags.writeable = False
        return out

    def masked(self, mask):
        r"""Confine subsequent setters to the nodes where `mask` is True.

        Boolean indexing a block (``block[mask]``) cannot be used to write back
        into the original, because numpy advanced indexing returns a copy rather
        than a view. This method works around that: it returns a proxy whose
        ``set_*`` methods apply to the whole block and then roll back every node
        outside the mask, so only masked nodes are changed and all other state
        (including the velocity field preserved by thermodynamic setters) is
        untouched.

        Any setter of a nodal quantity is supported. Those of a property of the
        whole block, :meth:`set_fluid`, :meth:`set_L_ref`, :meth:`set_label`,
        :meth:`set_Nb`, :meth:`set_Omega` and :meth:`set_rpm`, raise an
        ``AttributeError``. The proxy snapshots this block's backing array
        on each setter call, so to keep the copy cheap on a large block, narrow
        it first with a basic-index slice -- a slice is a view, so writes still
        propagate to the parent::

            block[0].masked(mask).set_P_T(1e5, 600.0)

        Parameters
        ----------
        mask : array-like of bool
            Boolean array matching the block shape. Setters modify only the
            nodes where it is True.

        Returns
        -------
        _MaskedBlock
            Proxy whose ``set_*`` methods are confined to the masked nodes.

        Examples
        --------
        Heat only the cold nodes, leaving the rest of the field alone::

            # example: masked
            from ember.block import Block
            from ember.fluid import PerfectFluid
            import numpy as np

            fluid = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.7)
            b = Block((4,))
            b.set_fluid(fluid)
            b.set_x(0.0)
            b.set_r(1.0)
            b.set_t(0.0)
            b.set_P_T(1e5, 300.0)
            b.set_Vx(5.0)
            b.set_Vr(0.0)
            b.set_Vt(0.0)
            b.masked(np.array([True, False, True, False])).set_P_T(1e5, 600.0)
            print(b.T)   # [600. 300. 600. 300.]
            print(b.Vx)  # [5. 5. 5. 5.]

        """
        return _MaskedBlock(self, mask)

    def memory_usage(self):
        """Return memory usage of this block's data, metadata, and cached properties.

        Returns
        -------
        data_usage : dict
            Bytes per data key (equal share of the contiguous backing array).
        metadata_usage : dict
            Bytes per metadata key (nbytes for arrays, sys.getsizeof for others).
        cache_usage : dict
            Bytes per cached property (nbytes for arrays, sys.getsizeof for others).

        """
        import sys  # noqa: PLC0415 - only needed on this debug path

        # Data: each field occupies 1/nvar of the contiguous array
        bytes_per_field = self._data.nbytes // self.nvar
        data_usage = {key: bytes_per_field for key in self._data_inds}

        # Metadata
        metadata_usage = {}
        for key, val in self._metadata.items():
            if isinstance(val, np.ndarray):
                metadata_usage[key] = val.nbytes
            else:
                metadata_usage[key] = sys.getsizeof(val)

        # Cached properties in _store: tuple (version, result) entries from cached_array.
        cache_usage = {}
        for key, entry in self._store.items():
            result = entry[1]
            if isinstance(result, np.ndarray):
                cache_usage[key] = result.nbytes
            elif isinstance(result, Block):
                cache_usage[key] = result._data.nbytes
            else:
                cache_usage[key] = sys.getsizeof(result)

        return data_usage, metadata_usage, cache_usage

    def update_cached_conserved(self):
        """Refresh caches that depend on the conserved variables.

        Bumps the conserved-variable versions so every cached property keyed on
        them recomputes on next access. Only needed if you modify
        :attr:`conserved_nd` directly, as that bypasses the usual cache
        invalidation that happens in the setter methods.

        Unlike :meth:`clear_cache`, this does not clear cached geometry
        such as :attr:`vol_nd`.

        """
        for k in ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe"):
            self._versions[k] += 1

    def update_primitive(self):
        """Evaluate the primitive cache eagerly.

        Populates :attr:`P_nd`, :attr:`T_nd` and the internal energy behind
        :attr:`u_nd` together, which may save time when done in the solver hot
        loop. Lazily accessing any of those properties afterwards is a fast
        cache hit.

        Three things this forms are NOT published, each because a consumer
        derives it where it walks instead: the velocity and the kinetic energy,
        which the kernels needing them rebuild from the conserved state as they
        sweep rather than reading a stored copy, and the stagnation enthalpy
        (:attr:`ho_nd`, which the residual builds from ``cons`` and the
        pressure at its own face corners).

        Returns early when the caches are already current, so calling it
        more often than necessary costs a handful of dict lookups.

        """
        # Every cache filled here depends on the energy as well as the momenta;
        # the kinetic energy, which depended on the radius instead, is no
        # longer among them (it is borrowed below, not cached).
        ver_e = self._get_version(("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe"))
        stamps = (
            ("_u_nd_uninit", ver_e),
            ("P_nd", ver_e),
            ("T_nd", ver_e),
        )
        if all(self._store.get(k, (None,))[0] == v for k, v in stamps):
            return

        # Raise on uninitialised state exactly as the public properties do:
        # P_nd/T_nd need rho and rhoe, and the kinematic pass the momenta.
        for key in ("rho", "rhoe", "rhoVx", "rhoVr", "rhorVt"):
            self._get_data_by_keys((key,))

        shape = self.shape
        # One borrowed nodal buffer serves both passes in turn, their two
        # throwaways never coexisting: the kinetic energy exists only to make
        # `u` inside the kernel, the static enthalpy only because get_P_h_T
        # produces it beside the pressure and temperature that are wanted.
        # Neither is kept, so the second write lands on the first. The arena is
        # free at every call site, each calling this before carving anything of
        # its own (see Grid.update_sources, update_residual, update_timestep).
        scrap = _buffers.carve_view(self.scratch, shape)
        u = self._primitive_buffer("_u_nd_uninit", shape)
        P = self._primitive_buffer("P_nd", shape)
        T = self._primitive_buffer("T_nd", shape)

        # Pass 1: kinematics, fluid-agnostic (velocity is defined by the
        # conserved variables for any fluid).
        ember.fortran.set_primitive_kinematic(
            cons=self.conserved_nd, r=self.r_nd, u=u, halfvsq=scrap
        )
        # Pass 2: thermodynamics, behind the Fluid interface. The enthalpy is
        # written over the kinetic energy, which is dead by now.
        self.fluid.get_P_h_T(self._rho_nd_uninit, u, P, scrap, T)

        for (cache_key, versions), arr in zip(stamps, (u, P, T)):
            arr.flags.writeable = False
            self._store[cache_key] = (versions, arr)

    @derived_array
    def a(self):
        r"""Acoustic speed :math:`a` [m/s], nodal array.

        .. math::
            a^2 = \frac{\partial p}{\partial \rho}\Bigg|_s

        """
        return self.a_nd * self.fluid.V_ref

    @derived_array
    def a_nd(self):
        r"""Nondimensional acoustic speed :math:`a/V_\mathrm{ref}` [-], nodal array.

        Derived, not cached: each access allocates. The equation of state call
        is cheap next to a nodal buffer that would live for the whole run, and
        the solver's one whole-block consumer,
        :meth:`ember.grid.Grid.update_timestep`, does not come through here --
        it writes the same expression into :attr:`scratch` instead. What is
        left are the patch-average consumers (the mixing planes, the
        nonreflecting boundaries and the :mod:`ember.perturbation` matrices
        they drive), whose blocks are a surface rather than a volume. Do not
        put this in a per-node loop over a full block.
        """
        return self.fluid.get_a(self._rho_nd_uninit, self.u_nd)

    @derived_array
    def Alpha(self):
        r"""Absolute yaw angle :math:`\alpha` [deg], nodal array.

        Yaw is the angle between the absolute velocity and its projection onto
        the meridional (x-r) plane, i.e. the out-of-plane swirl angle.

        .. math::
            \tan\alpha = \frac{V_\theta}{V_m}

        """
        return np.degrees(np.arctan2(self.Vt, self.Vm))

    @derived_array
    def Alpha_rel(self):
        r"""Relative-frame yaw angle :math:`\alpha^\mathrm{rel}` [deg], nodal array.

        .. math::
            \tan\alpha^\mathrm{rel} = \frac{V_\theta^\mathrm{rel}}{V_m}

        """
        return np.degrees(np.arctan2(self.Vt_rel, self.Vm))

    @derived_array
    def ao(self):
        r"""Stagnation acoustic speed :math:`a_0` [m/s], nodal array."""
        return self.fluid.get_a(self._rhoo_nd, self._uo_nd) * self.fluid.V_ref

    @derived_array
    def Beta(self):
        r"""Pitch angle :math:`\beta` [deg], nodal array.

        Pitch is the angle between the meridional velocity and the axial
        direction, i.e. the inclination of the flow in the x-r plane.

        .. math::
            \tan\beta = \frac{V_r}{V_x}

        """
        return np.degrees(np.arctan2(self.Vr, self.Vx))

    @property
    def cells(self):
        r"""Flow and coordinates at the centres of the cells of a 3D block, a :class:`Block` of shape ``(ni-1, nj-1, nk-1)``.

        Everything that :class:`Block` gives at a point, in the usual units::

            c = block.cells
            T_mean = (c.T * c.rho * block.vol).sum() / (c.rho * block.vol).sum()

        Coordinates, density, momentum, :attr:`wdist`, :attr:`fac_lam` and :attr:`mu_turb` are
        the mean of the eight corners of each cell. So is the internal energy per volume
        :math:`\rho u`, and the total is this and the kinetic energy of the mean momentum.
        Averaging the total energy instead would count the variation of velocity across a cell
        as heat, and raise its pressure and temperature. As it is, :attr:`P` of a
        perfect gas is the mean of the corners, while :attr:`rhoe` is not.

        Other properties are those of this state, such as :attr:`s` or :attr:`Ma`. They
        differ from the mean of the nodal property to second order in the size of the cell.

        It is read-only, and kept up to date in place: what a variable holds from before a
        change to the flow also changes at the next access. Take a :meth:`copy` to keep a state,
        or to alter one.

        Volumes, areas and gradients are formed from the nodes of the grid, and are on the block
        itself: ``block.vol``, not ``block.cells.vol``, which raises.
        """
        if self.ndim != 3 or min(self.shape) < 2:
            raise ValueError(
                f"Only a 3D block with two or more nodes each way has cells, not one "
                f"of shape {self.shape}."
            )
        done, cells = self._store.get("cells", (None, None))
        if cells is None:
            done, cells = {}, _CellBlock(self.shape_cell)
            cells._take_variables(self)
            cells._versions.clear()
            cells._layout = 0
            self._store["cells"] = (done, cells)
        cells._data.flags.writeable = True
        try:
            self._update_cells(done, cells)
        finally:
            cells._data.flags.writeable = False
        return cells

    @derived_array
    def conserved(self):
        r"""Stacked conserved variables :math:`\mathcal{U}`, five-component nodal array.


        .. math::
            \mathcal{U} = \begin{bmatrix}
            \rho \\
            \rho V_x \\
            \rho V_r \\
             \rho r V_\theta \\
            \rho e
            \end{bmatrix}

        Shape ``(ni, nj, nk, 5)`` with components over the last axis.

        """
        # Guard initialisation, then rescale the nondimensional view in place
        # (a stack of five component temps would be the alternative).
        self._get_data_by_keys(("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe"))
        nd = self.conserved_nd
        out = np.empty_like(nd)
        out[..., 0] = nd[..., 0] * self.fluid.rho_ref
        out[..., 1] = nd[..., 1] * self.fluid.rhoV_ref
        out[..., 2] = nd[..., 2] * self.fluid.rhoV_ref
        out[..., 3] = nd[..., 3] * self.fluid.rhoV_ref * self.L_ref
        out[..., 4] = nd[..., 4] * self.fluid.P_ref
        return out

    @cached_array()
    def conserved_avg_nd(self, out):
        """Time-averaged nodal nondimensional conserved variables, shape (ni, nj, nk, 5).

        Running-mean accumulator built over the final ``n_step_avg`` steps of a
        march. Like :attr:`F_body_nd` this is a no-key cached buffer: allocated
        once, never invalidated, read-only to consumers. Zero-initialised here
        so accumulation starts from a clean slate; its owners
        (:meth:`ember.grid.Grid.accumulate_avg` and
        :meth:`ember.grid.Grid.finalise_average`) toggle ``flags.writeable``
        around their in-place writes.
        """
        cons_avg = _allocate_or_reuse(out, self.shape + (5,), dtype=np.float32)
        cons_avg.fill(0.0)
        return cons_avg

    @cached_array()
    def conserved_filt_nd(self, out):
        """Low-pass-filtered cell-centred conserved state, shape (ni-1, nj-1, nk-1, 5).

        Stateful selective-frequency-damping scratch: seeded to the current
        cell-averaged conserved state on first access, then read by the SFD
        body force and evolved each step, in that order, by
        :meth:`ember.grid.Grid.update_timestep`. Only allocated when
        ``Solver.gain_filt`` is nonzero, since nothing else touches it. The
        no-key ``cached_array`` allocates it once and never invalidates it;
        read-only to consumers, and its one writer
        (:meth:`~ember.grid.Grid.update_timestep`) toggles ``flags.writeable``
        around its writes.
        """
        out = _allocate_or_reuse(out, self.shape_cell + (5,))
        ember.fortran.node_to_cell(self.conserved_nd, out)
        return out

    @property
    def conserved_nd(self):
        r"""Stacked non-dimensional conserved variables :math:`\mathcal{U}^*`, nodal array with 5 components on last axis.

        .. math::
            \mathcal{U}^* = \begin{bmatrix}
            \rho / \rho_\mathrm{ref} \\
            \rho V_x / \rho_\mathrm{ref} V_\mathrm{ref} \\
            \rho V_r / \rho_\mathrm{ref} V_\mathrm{ref} \\
            \rho r V_\theta / \rho_\mathrm{ref} L_\mathrm{ref} V_\mathrm{ref} \\
            \rho e / \rho_\mathrm{ref} u_\mathrm{ref}
            \end{bmatrix}

        Note that this property is a writable view onto the raw storage array,
        so modifying it will change the flow field without flushing the cache
        of derived properties or performing any validation. It is the low-level
        access point used by the CFD solver hot paths, so it is designed for
        speed rather than safety. Use with caution!

        """
        return self._get_data_by_keys(
            ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe"),
            writeable=True,
            raise_uninit=False,
        )

    @derived_array
    def cp_nd(self):
        r"""Non-dimensional specific heat at constant pressure :math:`c_p / R_\mathrm{ref}` [-], nodal array.

        Derived, not cached, like :attr:`mu_nd` and :attr:`kappa_nd`; see
        :attr:`mu_nd` for why the three of them are not kept.
        """
        out = util.empty(self.shape)
        self._fill_transport_nd(cp=out)
        return out

    @derived_array
    def dA_quad(self):
        r"""Face area vectors for a 2D structured cut :math:`\delta A` [m^2], shape ``(ni-1, nj-1, 3)``.

        See :attr:`dA_quad_nd` for the nondimensional form and the geometry
        reference.
        """
        return self.dA_quad_nd * self.L_ref**2

    @derived_array
    def dA_quad_nd(self):
        r"""Face area vectors for a 2D structured cut :math:`\delta A / L_\mathrm{ref}^2` [-], shape ``(ni-1, nj-1, 3)``.

        Components on the trailing axis, as for :attr:`dA_quad`.

        See :ref:`face-areas` for the calculation.
        """
        if self.ndim != 2:
            raise ValueError("dA_quad is only defined for a two-dimensional cut.")
        return _get_da_quad(self._xrt_nd)

    @derived_array
    def dAi(self):
        r"""Constant-i face area vectors of a 3D block :math:`\delta A_i` [m^2], shape ``(ni, nj-1, nk-1, 3)``.

        See :attr:`dAi_nd` for the nondimensional form and the geometry reference.
        """
        return self.dAi_nd * self.L_ref**2

    @cached_array("x", "r", "t")
    def dAi_nd(self, out):
        r"""Constant-i face area vectors of a 3D block :math:`\delta A_i / L_\mathrm{ref}^2` [-], components on first axis.

        See :ref:`face-areas` for the calculation.
        """
        # The helper walks in slabs and writes this component-first buffer
        # directly, so neither a whole-block double array nor a transposed
        # copy of the result is ever materialised.
        out = _allocate_or_reuse(out, (3,) + self.shape_iface)
        return _get_da(self._xrt_nd, 0, out)

    @derived_array
    def dAj(self):
        r"""Constant-j face area vectors of a 3D block :math:`\delta A_j` [m^2], shape ``(ni-1, nj, nk-1, 3)``.

        See :attr:`dAj_nd` for the nondimensional form and the geometry reference.
        """
        return self.dAj_nd * self.L_ref**2

    @cached_array("x", "r", "t")
    def dAj_nd(self, out):
        r"""Constant-j face area vectors of a 3D block :math:`\delta A_j / L_\mathrm{ref}^2` [-], components on first axis.

        See :ref:`face-areas` for the calculation.
        """
        # The helper walks in slabs and writes this component-first buffer
        # directly, so neither a whole-block double array nor a transposed
        # copy of the result is ever materialised.
        out = _allocate_or_reuse(out, (3,) + self.shape_jface)
        return _get_da(self._xrt_nd, 1, out)

    @derived_array
    def dAk(self):
        r"""Constant-k face area vectors of a 3D block :math:`\delta A_k` [m^2], shape ``(ni-1, nj-1, nk, 3)``.

        See :attr:`dAk_nd` for the nondimensional form and the geometry reference.
        """
        return self.dAk_nd * self.L_ref**2

    @cached_array("x", "r", "t")
    def dAk_nd(self, out):
        r"""Constant-k face area vectors of a 3D block :math:`\delta A_k / L_\mathrm{ref}^2` [-], components on first axis.

        See :ref:`face-areas` for the calculation.
        """
        # The helper walks in slabs and writes this component-first buffer
        # directly, so neither a whole-block double array nor a transposed
        # copy of the result is ever materialised.
        out = _allocate_or_reuse(out, (3,) + self.shape_kface)
        return _get_da(self._xrt_nd, 2, out)

    @scratch_array
    def damp_rfac(self, out):
        """Change-limiter state, one reciprocal normaliser per conserved variable.

        Like :attr:`store` and unlike :attr:`scratch`, this carries meaning
        between kernel calls: it holds ``ncell * scale / (dampin * sum|dU|)``
        per variable, accumulated by one call to a scree/RK kernel and consumed
        by the next. The limiter multall applies to the assembled increment
        needs a block mean of that increment, and ember's multigrid scatter
        never materialises the increment full-volume, so the normaliser is
        lagged one call rather than costing a second traversal (see
        ``march`` in ``_march_c/march.c``). The ``scale`` factor makes the
        stored value independent of the march coefficient, so the lag carries
        across RK stages of differing ``alpha`` without mis-scaling.

        Seeded to zeros, which is the identity soft-clip: the first call of a
        march runs unlimited, and a march with ``Solver.dampin <= 0`` never
        leaves zero and so is bitwise identical to an undamped one.

        Returns
        -------
        Array, shape (5,)
        """
        return util.zeros((5,))

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def dhdP_rho_nd(self, out):
        r"""Nondimensional derivative of enthalpy wrt. pressure at constant density :math:`(\partial h/\partial p)_\rho \, \rho_\mathrm{ref}` [-]."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_dhdP_rho(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def dhdrho_P_nd(self, out):
        r"""Nondimensional derivative of enthalpy wrt. density at constant pressure :math:`(\partial h/\partial \rho)_p \, \rho_\mathrm{ref} / V_\mathrm{ref}^2` [-]."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_dhdrho_P(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def dsdP_rho_nd(self, out):
        r"""Nondimensional derivative of entropy wrt. pressure at constant density :math:`(\partial s/\partial p)_\rho \, p_\mathrm{ref} / R_\mathrm{ref}` [-]."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_dsdP_rho(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def dsdrho_P_nd(self, out):
        r"""Nondimensional derivative of entropy wrt. density at constant pressure :math:`(\partial s/\partial \rho)_p \, \rho_\mathrm{ref} / R_\mathrm{ref}` [-]."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_dsdrho_P(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array()
    def dt_vol_nd(self, out):
        """Unscaled volumetric time step (dt/vol) per cell, shape (ni-1, nj-1, nk-1).

        Persistent scratch buffer, not a cache keyed on the conserved state: the
        no-key ``cached_array`` allocates it once and never invalidates it, so
        the lagged ``rf`` relaxation in its writer can blend the new value into
        the previous one. Like every cached property it is read-only to
        consumers; its writer (:meth:`ember.grid.Grid.update_timestep`) toggles
        ``flags.writeable`` around the write (mirrors :attr:`F_body_nd`).
        """
        return _allocate_or_reuse(out, self.shape_cell)

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def dudP_rho_nd(self, out):
        r"""Nondimensional derivative of internal energy wrt. pressure at constant density :math:`(\partial u/\partial p)_\rho \, \rho_\mathrm{ref}` [-]."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_dudP_rho(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def dudrho_P_nd(self, out):
        r"""Nondimensional derivative of internal energy wrt. density at constant pressure :math:`(\partial u/\partial \rho)_p \, \rho_\mathrm{ref} / V_\mathrm{ref}^2` [-]."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_dudrho_P(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array()
    def F_body_nd(self, out):
        """Cell-volume-integrated body force, shape (ni-1, nj-1, nk-1, 5).

        Scratch accumulator, not a cached physical field: it is zeroed and
        rebuilt every pre-step (viscous + polar + prescribed + SFD). The no-key
        ``cached_array`` allocates the buffer once and never invalidates it.
        Like every cached property it is read-only to consumers; its owners
        (``Grid.update_sources`` and the FAS coarse-forcing assembly) toggle
        ``flags.writeable`` around their writes. Components are the
        cell-volume-integrated source terms
        ``(rho, rho*Vx, rho*Vr, rho*r*Vt, rho*E)``.
        """
        return _allocate_or_reuse(out, self.shape_cell + (5,))

    @derived_array
    def fac_lam(self):
        r"""Prescribed laminar fraction :math:`f_\mathrm{lam}` [-], nodal array.

        A turbulence prescription, 1 fully laminar and 0 fully turbulent, and
        zero unless :meth:`set_fac_lam` has been called. The viscous kernels
        weight both halves of the turbulence model by it, linearly:

        .. math::
            \mu_\mathrm{turb} = (1 - f_\mathrm{lam})\,\mu_\mathrm{mix},
            \qquad
            c_f = f_\mathrm{lam}\,\frac{2}{Re} + (1 - f_\mathrm{lam})\,c_{f,\mathrm{law}},

        with the mixing-length viscosity taken at the cell (eight-corner mean)
        and the skin friction at the wall face (four-corner mean). Weighting
        the wall shear as well as the eddy viscosity is what makes a region
        prescribed laminar actually laminar: suppressing the mixing length
        alone leaves a log-law wall shear under a laminar layer.

        Dimensionless, so it has no ``_nd`` counterpart and, unlike
        :attr:`wdist`, does not rescale with :attr:`L_ref`.
        """
        return self._get_data_by_keys(("fac_lam",), raise_uninit=False)

    @property
    def fields(self):
        """Fields that were set by name, a read-only mapping from each to a nodal array.

        ::

            block.set_field("c", value)
            block.fields["c"]
            list(block.fields)  # In the order that they were added

        On a slice each array is the part in the slice, and on :attr:`cells` it is the mean
        of the corners of each cell. Only what was set by :meth:`set_field` is here: pressure,
        say, is :attr:`P`.
        """
        self._check_layout()
        return _Fields(self)

    @property
    def flat(self):
        """Flatten all axes into a single axis, returning a view rather than a copy.

        This copies the metadata dict and but clears patches,
        since 2D spatial patches have no meaning on a 1D flattened layout.

        Points are ordered Fortran-style, with the first axis varying fastest,
        matching the column-major layout of the backing array. That ordering is
        what makes the result a view rather than a copy, so anything reshaping
        the result back must pass ``order="F"``. Raises ``ValueError`` if this
        instance is a non-contiguous view that cannot be flattened without
        copying.

        Returns
        -------
        out : Block, shape (npoints,)
            A new instance with all points in a single dimension and no patches.

        """
        out = ember._struct.StructuredData.flat.fget(self)
        out._metadata = self._metadata.copy()
        out._metadata["patches"] = ember.collections.BlockPatchCollection(out)
        return out

    @property
    def fluid(self):
        """:class:`~ember.fluid.PerfectFluid` object for equation of state calculations."""
        if "fluid" not in self._metadata:
            raise ValueError(
                "Working fluid must be set using set_fluid() before accessing fluid properties"
            )
        return self._get_metadata_by_key("fluid")

    @derived_array
    def ho(self):
        r"""Stagnation enthalpy :math:`h_0` [J/kg], nodal array.

        .. math::
            h_0 = h + \frac{1}{2}V^2

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes in :math:`h_0` are physically meaningful, so
        :math:`h_0 \neq c_p T_0`. See :ref:`datum-state`.

        """
        return self.ho_nd * self.fluid.u_ref

    @derived_array
    def ho_nd(self):
        r"""Nondimensional stagnation enthalpy :math:`h_0/u_\mathrm{ref}` [-].

        Derived, not cached: each access allocates. The solver's one whole-block
        consumer, the residual, does not come through here -- it forms the
        same quantity at the face corners it is already walking, from the
        conserved state and the pressure it is already handed:

        .. math::
            h_0 = u + p/\rho + \tfrac{1}{2}V^2 = e + p/\rho
                = (\rho e + p) / \rho

        which is exact for any fluid, :math:`h = u + p/\rho` being the
        definition of enthalpy rather than an approximation of it. What is left
        here are the patch-average and post-processing readers, whose blocks are
        a surface rather than a volume. Do not put this in a per-node loop over
        a full block.

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes are physically meaningful. See :ref:`datum-state`.
        """
        # Stagnation quantities are undefined without a velocity; require the
        # momenta (r is tolerated, matching the velocity getters).
        self._get_data_by_keys(("rhoVx", "rhoVr", "rhorVt"))
        return self.fluid.get_h(self._rho_nd_uninit, self.u_nd) + (
            self._halfVsq_nd_uninit
        )

    @derived_array
    def ho_rel(self):
        r"""Relative-frame stagnation enthalpy :math:`h_0^\mathrm{rel}` [J/kg], nodal array.

        .. math::
            h_0^\mathrm{rel} = h + \frac{1}{2}{V^\mathrm{rel}}^2

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes in :math:`h_0^\mathrm{rel}` are physically meaningful, so
        :math:`h_0^\mathrm{rel} \neq c_p T_0^\mathrm{rel}`. See
        :ref:`datum-state`.

        """
        return self._ho_rel_nd * self.fluid.u_ref

    @derived_array
    def I(self):
        r"""Rothalpy :math:`I` [J/kg], nodal array.

        .. math::
            I = h_0 - U V_\theta = h_0^\mathrm{rel} - \frac{1}{2}U^2

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes in :math:`I` are physically meaningful. See :ref:`datum-state`.

        """
        return self.ho - self.U * self.Vt

    @cached_object
    def i_cusp(self):
        """1-based start and end node indices of the cusp patch, (start, end).

        Returns (0, 0) if the block has no cusp patches. See :attr:`j_cusp` for
        the spanwise extent of the same patch.

        The first cusp patch found is the whole story:
        :py:meth:`ember.patch.CuspPatch.attach_to_block` requires every cusp
        patch on a block to cover the same i and j range.

        Raises
        ------
        ValueError
            If the block's cusp patches are not a pair on its own ``k=0`` and
            ``k=nk-1`` faces.
        """
        lim = self._cusp_lim()
        if lim is None:
            return (0, 0)
        return (int(lim[0, 0]) + 1, int(lim[0, 1]) + 1)

    @cached_object
    def i_perk(self):
        """1-based (i_LE, i_TE) bounding the k-periodic intervals of an H-mesh.

        For a block periodic to itself in k (k=1 coincident with k=nk) over an
        upstream interval at the leading edge and a downstream interval at the
        trailing edge, returns the inclusive end i of the upstream interval and
        the inclusive start i of the downstream interval. These bound the two
        streamwise ranges (1..i_LE and i_TE..ni) over which the k=1/k=nk faces
        are periodic to self; in between (the bladed region) they are not.

        Derived from k-face PeriodicPatches (const_dim == 2): a patch starting
        at i=0 sets the upstream end, a patch ending at i=ni-1 sets the
        downstream start. Returns (0, 0) if the block has no k-face
        PeriodicPatch.

        Cached: patches must not be modified after first access.
        """
        ni = self.shape[0]
        i_le, i_te = 0, 0
        for patch in self.patches.periodic:
            if patch.const_dim != 2:
                continue
            lim = patch.ijk_lim_abs
            ist, ien = int(lim[0, 0]), int(lim[0, 1])
            if ist == 0:  # upstream interval 1..i_le
                i_le = max(i_le, ien + 1)
            if ien == ni - 1:  # downstream interval i_te..ni
                i_te = ist + 1 if i_te == 0 else min(i_te, ist + 1)
        return (i_le, i_te)

    @cached_object
    def ijk_wall_conv(self):
        """Per-face wall indicator dict for the convective (inviscid) kernel.

        Treats all PERMEABLE_TYPES as non-wall. Keys walli1, wallni, wallj1,
        wallnj, wallk1, wallnk, each a float32 array (0.0=wall, 1.0=free) for
        the residual kernel.

        Cached: patches must not be modified after first access.
        """
        return self._boundary_wall_masks(self.patches.permeable)

    @cached_object
    def ijk_wall_visc(self):
        """Per-face wall indicator dict for the viscous kernel.

        Like the inviscid :attr:`ijk_wall_conv`, but treats slip (frictionless)
        patches as non-wall in addition to all PERMEABLE_TYPES, so slip walls
        carry zero shear. Keys walli1, wallni, wallj1, wallnj, wallk1, wallnk,
        each a float32 array (0.0=wall, 1.0=free) for splatting into the viscous
        Fortran kernel call.

        Cached: patches must not be modified after first access.
        """
        return self._boundary_wall_masks(self.patches.slip)

    @cached_object
    def j_cusp(self):
        """1-based start and end node indices of the cusp patch in j, (start, end).

        The spanwise companion to :attr:`i_cusp`, and (0, 0) on the same
        condition: a blade that does not run the full span leaves a hub or tip
        gap carrying no cusp, and the seam correction must skip it. Together
        the two give the kernels the (i, j) rectangle of the seam. Raises as
        :attr:`i_cusp` does.
        """
        lim = self._cusp_lim()
        if lim is None:
            return (0, 0)
        return (int(lim[1, 0]) + 1, int(lim[1, 1]) + 1)

    @derived_array
    def kappa_nd(self):
        r"""Non-dimensional thermal conductivity :math:`\kappa^*` [--], nodal array.

        .. math ::
            \kappa^* = \frac{\kappa}
                {\rho_\mathrm{ref} V_\mathrm{ref} R_\mathrm{ref} L_\mathrm{ref}}

        The scaling that leaves :math:`\mathit{Pr} = \mu^* c_p^* / \kappa^*`
        dimensionless, so this is what the viscous kernel's heat flux takes in
        place of the viscosity and Prandtl number it used to be handed.

        Derived, not cached, like :attr:`mu_nd` and :attr:`cp_nd`; see
        :attr:`mu_nd` for why the three of them are not kept.
        """
        out = util.empty(self.shape)
        self._fill_transport_nd(kappa=out)
        return out

    @property
    def L_ref(self):
        r"""Reference length for non-dimensionalisation :math:`L_\mathrm{ref}` [m]."""
        return self._get_metadata_by_key("L_ref")

    @property
    def label(self):
        """String label describing the block."""
        return self._get_metadata_by_key("label")

    @derived_array
    def Ma(self):
        r"""Absolute Mach number :math:`\mathit{M\kern-0.1ema}` [-], nodal array."""
        return self.V / self.a

    @derived_array
    def Ma_rel(self):
        r"""Relative-frame Mach number :math:`\mathit{M\kern-0.1ema}^\mathrm{rel}` [-], nodal array."""
        return self.V_rel / self.a

    @derived_array
    def Mam(self):
        r"""Meridional Mach number :math:`\mathit{M\kern-0.1ema}_m` [-], nodal array."""
        return self.Vm / self.a

    @derived_array
    def Max(self):
        r"""Axial Mach number :math:`\mathit{M\kern-0.1ema}_x` [-], nodal array."""
        return self.Vx / self.a

    @derived_array
    def mu_nd(self):
        r"""Non-dimensional dynamic viscosity :math:`\mu^*` [--], nodal array.

        .. math ::
            \mu^*  = \frac{\mu}{\rho_\mathrm{ref}  V_\mathrm{ref} L_\mathrm{ref}}

        May be thought of as a reciprocal Reynolds number based on the reference scales.

        Nodal rather than one number for the block, because a real gas's
        viscosity is a surface over the field. A perfect gas fills the same
        array with one repeated constant, as it already does for
        :attr:`cp_nd`.

        Derived, not cached: each access allocates. The transport trio (this,
        :attr:`kappa_nd` and :attr:`cp_nd`) is read in one phase of the step
        and nowhere else -- the two viscous kernels of
        :meth:`ember.grid.Grid.update_sources` -- and that phase borrows all
        three from the scratch arena instead of coming through here, so
        caching them meant three nodal volumes sitting allocated for a whole
        run to serve nothing but diagnostics. What is left here are those
        diagnostics and the tests. Do not put this in a per-node loop over a
        full block.
        """
        out = util.empty(self.shape)
        self._fill_transport_nd(mu=out)
        return out

    @derived_array
    def mu_turb(self):
        r"""Turbulent viscosity :math:`\mu_\mathrm{turb}` [kg/m/s], nodal array.

        The solver works with one value for each cell. At the end of a viscous run a node
        takes the mean of the cells of its block that touch it, or zero on a viscous wall. This
        is then a little smoother than what the solver used. It does not change during a
        run, so a run that is interrupted leaves it as it was.
        """
        return self._get_data_by_keys(("mu_turb",)) * self._mu_ref

    @property
    def n_levels_max(self):
        """Most multigrid levels this block's cell counts all divide into: the
        power of two in their greatest common divisor; ``int``.

        A fact about the shape alone. How many levels a march asks for, and the
        most it may, are the solver's: each block runs the lesser of what is
        asked and this.
        """
        g = math.gcd(*(n - 1 for n in self.shape))
        return (g & -g).bit_length() - 1 if g else 0

    @property
    def Nb(self):
        r"""Number of blades in the row containing this block :math:`N_\mathrm{b}` [-], scalar int."""
        return self._get_metadata_by_key("Nb")

    @property
    def Omega(self):
        r"""Reference frame angular velocity :math:`\Omega` [rad/s], scalar float."""
        return self._get_metadata_by_key("Omega")

    @property
    def Omega_nd(self):
        r"""Nondimensional angular velocity :math:`\Omega^*` [--], scalar float.

        .. math::
            \Omega^* = \frac{\Omega L_\mathrm{ref}}{V_\mathrm{ref}}

        """
        return self.Omega * self.L_ref / self.fluid.V_ref

    @property
    def Omega_wall(self):
        r"""Per-face wall angular velocity dict [rad/s].

        Keys omega_walli1, omega_wallni, etc., each a float32 array of the same
        shape as the corresponding :attr:`ijk_wall_visc` array, so the two can
        be read together to find each wall face and the speed it turns at.
        Defaults to :attr:`Omega` on all faces; overridden by RotatingPatch
        faces.

        See :attr:`Omega_wall_nd` for the nondimensional form.
        """
        scale = self.fluid.V_ref / self.L_ref
        return {
            key.removesuffix("_nd"): val * scale
            for key, val in self.Omega_wall_nd.items()
        }

    @cached_object
    def Omega_wall_nd(self):
        """Per-face wall angular velocity dict (nondimensional).

        Keys omega_walli1_nd, omega_wallni_nd, etc., each a float32 array of the
        same shape as the corresponding wall array. Defaults to Omega_nd on all
        faces; overridden by RotatingPatch faces.
        """
        ni, nj, nk = self.shape
        omega_nd = self.Omega_nd

        # Initialise all six face arrays to block Omega_nd
        # Shapes: iface boundary = (nj-1, nk-1), jface = (ni-1, nk-1), kface = (ni-1, nj-1)
        oi1 = np.full((nj - 1, nk - 1), omega_nd, dtype=np.float32)
        oni = np.full((nj - 1, nk - 1), omega_nd, dtype=np.float32)
        oj1 = np.full((ni - 1, nk - 1), omega_nd, dtype=np.float32)
        onj = np.full((ni - 1, nk - 1), omega_nd, dtype=np.float32)
        ok1 = np.full((ni - 1, nj - 1), omega_nd, dtype=np.float32)
        onk = np.full((ni - 1, nj - 1), omega_nd, dtype=np.float32)

        for patch in self.patches.rotating:
            patch_omega_nd = np.float32(patch.Omega * self.L_ref / self.fluid.V_ref)
            ijk_face = patch.get_ijk_face()
            if patch.const_dim == 0:  # i-face patch
                i_val = ijk_face[..., 0].flat[0]
                if i_val == 0:
                    oi1[*ijk_face.T[1:]] = patch_omega_nd
                else:
                    oni[*ijk_face.T[1:]] = patch_omega_nd
            elif patch.const_dim == 1:  # j-face patch
                j_val = ijk_face[..., 1].flat[0]
                if j_val == 0:
                    oj1[*ijk_face.T[[0, 2]]] = patch_omega_nd
                else:
                    onj[*ijk_face.T[[0, 2]]] = patch_omega_nd
            elif patch.const_dim == 2:  # k-face patch
                k_val = ijk_face[..., 2].flat[0]
                if k_val == 0:
                    ok1[*ijk_face.T[:2]] = patch_omega_nd
                else:
                    onk[*ijk_face.T[:2]] = patch_omega_nd

        def _f(arr):
            return np.asfortranarray(arr)

        return {
            "omega_walli1_nd": _f(oi1)[np.newaxis, :, :],
            "omega_wallni_nd": _f(oni)[np.newaxis, :, :],
            "omega_wallj1_nd": _f(oj1)[:, np.newaxis, :],
            "omega_wallnj_nd": _f(onj)[:, np.newaxis, :],
            "omega_wallk1_nd": _f(ok1)[:, :, np.newaxis],
            "omega_wallnk_nd": _f(onk)[:, :, np.newaxis],
        }

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def P_nd(self, out):
        r"""Nondimensional static pressure :math:`p^*` [-], nodal array.

        .. math::
            p^* = \frac{p}{p_\mathrm{ref}}

        """
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_P(self._rho_nd_uninit, self.u_nd, out=out)

    @cached_array()
    def P_offset_nd(self, out):
        """Nondimensional pressure datum for the flux/source kernels [-], scalar.

        Mean nondimensional pressure, computed once on first access and then
        frozen (no data keys, so the cache never invalidates). The flux
        divergence (march.c) and the polar source (polar.f90) both subtract
        this datum from the pressure, so a uniform offset cancels exactly and
        only reduces float32 round-off; the converged solution is independent of
        its value, which is why a fixed datum is fine and recomputing it every
        iteration would be needless cost. Returned as a 0-d array so it can be
        locked read-only like other cached properties.
        """
        out = _allocate_or_reuse(out, ())
        out[...] = self.P_nd.mean()
        return out

    @derived_array
    def P_rot(self):
        r"""Rotation-corrected static pressure :math:`p_\mathrm{rot}` [Pa], nodal array.

        Accounts for the pressure changes due to centrifugal and Coriolis forces in a rotating frame. Calculated by subtracting :math:`\frac{1}{2}U^2` from static enthalpy and then using the equation of state to get the corresponding pressure in an isentropic process.

        """
        # Isentropic pressure at enthalpy reduced by the blade-speed dynamic
        # head, evaluated directly from the equation of state (no block copy).
        h_rot_nd = (
            self.fluid.get_h(self._rho_nd_uninit, self.u_nd)
            - 0.5 * (self.r_nd * self.Omega_nd) ** 2
        )
        rho_nd, u_nd = self.fluid.set_h_s(h_rot_nd, self.s_nd)
        return self.fluid.get_P(rho_nd, u_nd) * self.fluid.P_ref

    @property
    def patches(self):
        """Boundary conditions for the block."""
        return self._get_metadata_by_key("patches")

    @property
    def pitch(self):
        r"""Circumferential pitch [rad].

        .. math::

            \Delta\theta = \frac{2\pi}{N_\mathrm{b}}
        """
        return np.float32(2.0 * np.pi / self.Nb)

    @derived_array
    def Po(self):
        r"""Stagnation pressure :math:`p_0` [Pa], nodal array."""
        return self.fluid.get_P(self._rhoo_nd, self._uo_nd) * self.fluid.P_ref

    @derived_array
    def Po_rel(self):
        r"""Relative-frame stagnation pressure :math:`p_0^\mathrm{rel}` [Pa], nodal array."""
        return self.fluid.get_P(self._rhoo_rel_nd, self._uo_rel_nd) * self.fluid.P_ref

    @derived_array
    def r(self):
        r"""Radial coordinate :math:`r` [m], nodal array."""
        return self.r_nd * self.L_ref

    @cached_object
    def r_mid_nd(self):
        r"""Midspan nondimensional radius, :math:`\tfrac12(\min r_\mathrm{nd} + \max r_\mathrm{nd})` [-].

        Derived from the block's own coordinates (a representative radius for
        this block), not a user-set reference scale -- hence ``_mid`` rather than
        the ``_ref`` suffix carried by the arbitrary fluid/length scales. Used to
        rescale the angular-momentum (``rhorVt``) residual by a radius so its
        magnitude is comparable to the linear-momentum residuals.

        Cached once: the block geometry is fixed for the lifetime of a solve.
        """
        return 0.5 * (self.r_nd.min() + self.r_nd.max())

    @derived_array
    def r_nd(self):
        r"""Nondimensional radial coordinate :math:`r / L_\mathrm{ref}` [-], nodal array"""
        return self._get_data_by_keys(("r",))

    @cached_array()
    def residual_nd(self, out):
        r"""Unintegrated net-flow residual + body forces, shape (ni-1, nj-1, nk-1, 5).

        Sign convention: the residual is the net flux **into** the control volume
        (sum of face flows entering minus those leaving) plus body-force sources,
        i.e. the rate of accumulation :math:`\mathrm{d}U/\mathrm{d}t` of each
        conserved quantity within the cell. It is *unintegrated* -- not yet scaled
        by the local timestep or cell volume.

        Because it points in the direction of accumulation, the increment is
        **added** to (never subtracted from) the conserved variables to take a
        time step::

            conserved_nd += cfl * dt_vol_nd * residual_nd

        At steady state the residual tends to zero. See :ref:`march-schemes`
        for the integrators that consume it.
        """
        return _allocate_or_reuse(out, self.shape_cell + (5,))

    @derived_array
    def rho(self):
        r"""Mass density :math:`\rho` [kg/m^3], nodal array."""
        return self.rho_nd * self.fluid.rho_ref

    @derived_array
    def rho_nd(self):
        r"""Non-dimensional mass density :math:`\rho/\rho_\mathrm{ref}` [-], nodal array."""
        return self._get_data_by_keys(("rho",))

    @derived_array
    def rhoe(self):
        r"""Volumetric total energy :math:`\rho e` [J/m^3], nodal array.

        .. math::
            e = u + \tfrac{1}{2}(V_x^2 + V_r^2 + V_\theta^2)

        """
        return self._get_data_by_keys(("rhoe",)) * self.fluid.P_ref

    @derived_array
    def rhoo(self):
        r"""Stagnation density :math:`\rho_0` [kg/m^3], nodal array."""
        return self._rhoo_nd * self.fluid.rho_ref

    @derived_array
    def rhoo_rel(self):
        r"""Relative-frame stagnation density :math:`\rho_0^\mathrm{rel}` [kg/m^3], nodal array."""
        return self._rhoo_rel_nd * self.fluid.rho_ref

    @derived_array
    def rhorVt(self):
        r"""Volumetric angular momentum :math:`\rho r V_\theta` [kg/m^2/s], nodal array."""
        return self._get_data_by_keys(("rhorVt",)) * self.fluid.rhoV_ref * self.L_ref

    @derived_array
    def rhoVm(self):
        r"""Meridional mass flux :math:`\rho V_m` [kg/m^2/s], nodal array."""
        return self.rho * self.Vm

    @derived_array
    def rhoVr(self):
        r"""Volumetric radial momentum :math:`\rho V_r` [kg/m^2/s], nodal array."""
        return self._get_data_by_keys(("rhoVr",)) * self.fluid.rhoV_ref

    @derived_array
    def rhoVx(self):
        r"""Volumetric axial momentum :math:`\rho V_x` [kg/m^2/s], nodal array."""
        return self._get_data_by_keys(("rhoVx",)) * self.fluid.rhoV_ref

    @property
    def rpm(self):
        """Reference frame revolutions per minute [rpm]"""
        return self.Omega * np.float32(30.0 / np.pi)

    @derived_array
    def rt(self):
        r"""Pseudo-Cartesian circumferential coordinate :math:`r\theta` [m], nodal array."""
        return self.r * self.t

    @derived_array
    def s_nd(self):
        r"""Nondimensional entropy :math:`s / R_\mathrm{ref}` [-].

        Defined relative to an arbitrary datum where :math:`u = s = 0` at
        :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only changes are physically
        meaningful. See :ref:`datum-state`.
        """
        return self.fluid.get_s(self._rho_nd_uninit, self.u_nd)

    @scratch_array
    def scratch(self, out):
        """Shared scratch arena, flat, sized to the most demanding phase of a step.

        PURE TRANSIENT SCRATCH, NOT a cached value: shared, throwaway kernel
        workspace, allocated once and never invalidated. Its contents are
        meaningless between kernel calls -- every consumer overwrites it on
        entry and nothing may rely on what it holds after a kernel returns.
        Left writeable so callers can pass it straight to an ``intent(inout)``
        kernel without toggling ``flags.writeable``.

        THE ONE ARENA. Every throwaway buffer in the step comes from here,
        including the six boundary tau/q face buffers (:attr:`tau_q_faces`), the
        nodal transport trio of the viscous force, the nodal acoustic speed
        ``set_timestep_sources`` reads, and what the kernels of
        the viscous force, residual and march carry from layer to layer. It is sized from whichever phase needs
        most, so every phase fits without it being resized.

        THE RULE, and it is the whole safety argument. Buffers that reach the
        same kernel call must be carved in ONE call, which packs
        them end to end and guarantees they alias distinct storage. Buffers in
        different phases may reuse the same span freely, because no two phases
        are live at once -- that invariant is what makes the arena small, and
        it is a contract, not something the code can check. Never carve a
        second view during a phase that is already using the arena.

        This buffer is flat: consumers carve views of any rank from it, so
        needing a particular rank is not a reason to allocate separately. For
        storage that must survive *alongside* this one within a kernel call or
        between calls, see the persistent buffer :attr:`store`.
        """
        # First touch only: scratch_array calls this once per block, and the
        # arena is one of the two big solver allocations.
        n = _scratch_len(self.shape)
        logger.debug(
            "alloc: scratch arena %d elements (%.1f MB) for block %s",
            n,
            n * 4 / 1024**2,
            self.shape,
        )
        return _allocate_or_reuse(out, (n,))

    @derived_array
    def sinBeta(self):
        r"""Sine of pitch angle :math:`\sin\beta` [-], nodal array.

        .. math::
            \sin\beta = \frac{V_r}{V_m}

        """
        return self.Vr / self.Vm

    @scratch_array
    def store(self, out):
        """Persistent cross-step solver buffer, nodal shape (ni, nj, nk, 5).

        Counterpart to :attr:`scratch`: a buffer that does carry meaning between
        kernel calls. Unlike :attr:`scratch` its value must survive across calls,
        so no consumer may treat it as throwaway. Used by time integrators to
        carry state between stages.

        Seeded to zeros on first access.

        Returns
        -------
        Array, shape (ni, nj, nk, 5)
        """
        # First touch only, like scratch: the other big solver allocation.
        logger.debug(
            "alloc: store buffer %.1f MB for block %s",
            int(np.prod(self.shape)) * 5 * 4 / 1024**2,
            self.shape,
        )
        return util.zeros(self.shape + (5,))

    @scratch_array
    def store_coarse(self, out):
        """Persistent buffer of the coarse multigrid levels, flat.

        Laid out by the march: the sums of the residual, which
        :meth:`ember.grid.Grid.update_residual` leaves here for the march to use, the
        time steps of the coarse levels, and the sums of the step before. Sized for
        the most levels there may be.

        Returns
        -------
        Array, 1D
        """
        return util.zeros(_march.coarse_len(self.shape, _multigrid.MAX_LEVELS))

    @scratch_array
    def store_mgrid(self, out):
        """Persistent buffer of the lagged multigrid correction, flat.

        Like :attr:`store` it carries meaning from step to step, and like
        :attr:`scratch` the integrators carve what they need from it. The first
        step of a march writes it before any reads it, so nothing passes from one
        march to the next. Allocated only if :attr:`ember.solver.Solver.lag_mgrid`
        is on.

        Sized for the scree march, which keeps a nodal state and two arrays on the
        first coarse level. The Runge--Kutta march keeps one such array and another
        for each stage, so there is room for nine stages.

        Returns
        -------
        Array, 1D
        """
        n_coarse = math.prod((n - 1) // 2 for n in self.shape)
        return util.zeros(5 * (math.prod(self.shape) + 2 * n_coarse))

    @derived_array
    def strain_rate(self):
        r"""Magnitude of the strain rate :math:`\dot\gamma` [1/s], cell array of a 3D block.

        .. math::
            \dot\gamma = \sqrt{2 S_{ij} S_{ij}}, \qquad
            S_{ij} = \tfrac{1}{2}\left(\nabla V + \nabla V^\mathrm{T}\right)_{ij}

        with the terms in :math:`V_r/r` and :math:`V_\theta/r` of polar coordinates. It is the same
        in a rotating frame. In incompressible flow :math:`\mu \dot\gamma^2` is the dissipation
        per volume. The stress of the solver has simpler normal components, so its work is
        not exactly this. See :ref:`block-cells` for the gradients.
        """
        out = util.empty(self.shape_cell if self.ndim == 3 else ())
        self._rates("strain_rate", rate=out)
        return out

    @derived_array
    def t(self):
        r"""Circumferential coordinate :math:`\theta` [rad], nodal array."""
        return self._get_data_by_keys(("t",))

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def T_nd(self, out):
        r"""Nondimensional temperature :math:`T / T_\mathrm{ref}` [-], nodal array."""
        out = _allocate_or_reuse(out, self.shape)
        return self.fluid.get_T(self._rho_nd_uninit, self.u_nd, out=out)

    @derived_array
    def tanAlpha(self):
        r"""Tangent of absolute yaw angle :math:`\tan\alpha` [-], nodal array.

        .. math::
            \tan\alpha = \frac{V_\theta}{V_m}

        """
        return self.Vt / self.Vm

    @derived_array
    def tanAlpha_rel(self):
        r"""Tangent of relative-frame yaw angle :math:`\tan\alpha^\mathrm{rel}` [-], nodal array.

        .. math::
            \tan\alpha^\mathrm{rel} = \frac{V_\theta^\mathrm{rel}}{V_m}

        """
        return self.Vt_rel / self.Vm

    @derived_array
    def tanBeta(self):
        r"""Tangent of pitch angle :math:`\tan\beta` [-], nodal array.

        .. math::
            \tan\beta = \frac{V_r}{V_x}

        """
        return self.Vr / self.Vx

    @property
    def tau_q_faces(self):
        """Boundary tau/q as six surface buffers: ``(i1, ini, j1, jnj, k1, knk)``.

        WARNING -- PURE TRANSIENT SCRATCH, and a VIEW into :attr:`scratch`, not
        its own allocation. Valid only within a single
        :meth:`ember.grid.Grid.update_sources`, which uses only the ends of a block
        that have a periodic neighbour or a cusp.

        Each face carries TWO layers on its trailing axis:

        * layer 0, the block's own edge-cell tau/q;
        * layer 1, that beyond the block, which the viscous force reads. It
          starts as ``(2*wall - 1) * layer0`` -- ``+edge`` for a permeable or
          slip face, so the boundary face takes the single-sided stress,
          ``-edge`` for a viscous wall, so the face average is zero -- and the
          periodic exchange then overwrites it wherever a patch connects.

        Keeping the layers apart makes that exchange a one-directional copy,
        layer 0 to layer 1, needing no temporary and tolerating a face paired to
        itself.

        Returns
        -------
        tuple of Array
            ``(i1, ini, j1, jnj, k1, knk)``, shapes ``(nj-1, 9, nk-1, 2)``,
            ``(ni-1, 9, nk-1, 2)`` and ``(ni-1, 9, nj-1, 2)`` respectively,
            all carved from one allocation and therefore mutually disjoint.
        """
        return _carve_viscous(self)[0]

    @derived_array
    def To(self):
        r"""Stagnation temperature :math:`T_0` [K], nodal array."""
        return self.fluid.get_T(self._rhoo_nd, self._uo_nd) * self.fluid.T_ref

    @derived_array
    def To_rel(self):
        r"""Relative-frame stagnation temperature :math:`T_0^\mathrm{rel}` [K], nodal array."""
        return self.fluid.get_T(self._rhoo_rel_nd, self._uo_rel_nd) * self.fluid.T_ref

    @derived_array
    def U(self):
        r"""Blade speed :math:`U` [m/s], nodal array.

        .. math::
            U = \Omega r

        """
        return self.r_nd * self.Omega_nd * self.fluid.V_ref

    @derived_array
    def u(self):
        r"""Specific internal energy :math:`u` [J/kg], nodal array.

        Defined relative to an arbitrary datum where :math:`u = s = 0` at
        :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only changes in :math:`u` are
        physically meaningful, so :math:`u \neq c_v T`. See :ref:`datum-state`.
        """
        return self.u_nd * self.fluid.u_ref

    @derived_array
    def u_nd(self):
        r"""Nondimensional specific internal energy :math:`u/u_\mathrm{ref}` [-], nodal array.

        Raises if the thermodynamic state is unset.
        """
        self._get_data_by_keys(("rho",))
        self._get_data_by_keys(("rhoe",))
        return self._u_nd_uninit

    @derived_array
    def uo(self):
        r"""Stagnation internal energy :math:`u_0` [J/kg], nodal array.

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes in :math:`u_0` are physically meaningful, so
        :math:`u_0 \neq c_v T_0`. See :ref:`datum-state`.
        """
        return self._uo_nd * self.fluid.u_ref

    @derived_array
    def uo_rel(self):
        r"""Relative-frame stagnation internal energy :math:`u_0^\mathrm{rel}` [J/kg], nodal array.

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes in :math:`u_0^\mathrm{rel}` are physically meaningful, so
        :math:`u_0^\mathrm{rel} \neq c_v T_0^\mathrm{rel}`. See
        :ref:`datum-state`.
        """
        return self._uo_rel_nd * self.fluid.u_ref

    @derived_array
    def V(self):
        r"""Absolute velocity magnitude :math:`V` [m/s], nodal array."""
        return self.V_nd * self._V_ref

    @derived_array
    def V_nd(self):
        r"""Nondimensional absolute velocity magnitude :math:`V/V_\mathrm{ref}` [-], nodal array."""
        # V = sqrt(2 * half|V|^2), reusing the cached kinetic energy. half|V|^2
        # is tolerant, so guard the momenta here (r tolerated, as for Vx/Vr/Vt).
        self._get_data_by_keys(("rhoVx", "rhoVr", "rhorVt"))
        return np.sqrt(2.0 * self._halfVsq_nd_uninit)

    @derived_array
    def V_rel(self):
        r"""Relative velocity magnitude :math:`V^\mathrm{rel}` [m/s], nodal array.

        .. math::
            V^\mathrm{rel} = \sqrt{V_x^2 + V_r^2 + (V_\theta - \Omega r)^2}

        """
        return np.sqrt(self.Vm**2 + self.Vt_rel**2)

    @derived_array
    def Vm(self):
        r"""Meridional velocity magnitude :math:`V_m` [m/s], nodal array.

        .. math::
            V_m = \sqrt{V_x^2 + V_r^2}

        """
        return np.sqrt(self.Vx**2 + self.Vr**2)

    @derived_array
    def vol(self):
        r"""Volume elements for a 3D block :math:`\delta \mathcal{V}` [m^3], cell array.

        See :attr:`vol_nd` for the nondimensional form and the geometry reference.
        """
        return self.vol_nd * self.L_ref**3

    @cached_array("x", "r", "t")
    def vol_nd(self, out):
        r"""Nondimensional volume elements for a 3D block :math:`\delta \mathcal{V}^*` [-], cell array.

        .. math::
            \delta \mathcal{V}^* = {\delta \mathcal{V}}/{L_\mathrm{ref}^3}

        See :ref:`cell-volumes` for the calculation.
        """
        if self.ndim != 3:
            raise ValueError("volume is only defined for a three-dimensional block.")
        out = _get_vol(self._xrt_nd, self.dAi_nd, self.dAj_nd, self.dAk_nd, out)
        return out

    @derived_array
    def vorticity(self):
        r"""Vorticity of the absolute velocity :math:`\nabla\times\mathbf{V}` [1/s], cell array of a 3D block with three components on the last axis.

        .. math::
            \nabla\times\mathbf{V} = \begin{bmatrix}
            \dfrac{\partial V_\theta}{\partial r} + \dfrac{V_\theta}{r}
            - \dfrac{1}{r}\dfrac{\partial V_r}{\partial\theta} \\[1em]
            \dfrac{1}{r}\dfrac{\partial V_x}{\partial\theta}
            - \dfrac{\partial V_\theta}{\partial x} \\[1em]
            \dfrac{\partial V_r}{\partial x} - \dfrac{\partial V_x}{\partial r}
            \end{bmatrix}

        The components are along :math:`x`, :math:`r` and :math:`\theta`. See :ref:`block-cells` for
        the gradients, and :attr:`vorticity_rel` for the frame of the block.
        """
        out = util.empty((*self.shape_cell, 3) if self.ndim == 3 else ())
        self._rates("vorticity", curl=out)
        return out

    @derived_array
    def vorticity_rel(self):
        r"""Vorticity in the frame of the block :math:`\nabla\times\mathbf{V}^\mathrm{rel}` [1/s], cell array of a 3D block with three components on the last axis.

        :attr:`vorticity` less :math:`2\Omega` in the axial component. This is what the mixing
        length of the solver uses.
        """
        out = self.vorticity.copy(order="F")
        out[..., 0] -= 2.0 * self.Omega
        return out

    @derived_array
    def Vr(self):
        """Radial velocity [m/s]."""
        return self.Vr_nd * self._V_ref

    @derived_array
    def Vr_nd(self):
        r"""Non-dimensional radial velocity :math:`V_r^*` [-], nodal array.

        .. math::
            V_r^* = \frac{V_r}{V_\mathrm{ref}}

        """
        self._get_data_by_keys(("rhoVr",))  # raise if velocity uninitialised
        return self._vel_nd_uninit("rhoVr")

    @derived_array
    def Vt(self):
        r"""Tangential velocity :math:`V_\theta` [m/s], nodal array."""
        # Guard rhorVt but tolerate uninitialised r, so velocities may be read
        # before coordinates are set (matching Vx and Vr).
        self._get_data_by_keys(("rhorVt",))
        return self._vel_nd_uninit("rhorVt") * self._V_ref

    @derived_array
    def Vt_nd(self):
        r"""Non-dimensional tangential velocity :math:`V_\theta/V_\mathrm{ref}` [-], nodal array."""
        # Guard rhorVt before r so uninitialised velocity surfaces as rhorVt.
        self._get_data_by_keys(("rhorVt",))
        self._get_data_by_keys(("r",))
        return self._vel_nd_uninit("rhorVt")

    @derived_array
    def Vt_rel(self):
        r"""Relative-frame tangential velocity :math:`V_\theta^\mathrm{rel}` [m/s], nodal array.

        .. math::
            V_\theta^\mathrm{rel} = V_\theta - \Omega r

        """
        return self.Vt_rel_nd * self.fluid.V_ref

    @derived_array
    def Vt_rel_nd(self):
        r"""Non-dimensional relative tangential velocity :math:`(V_\theta - \Omega r)/V_\mathrm{ref}` [-], nodal array."""
        # Mirror Vt_nd's guards: raise on uninitialised velocity, then coords.
        self._get_data_by_keys(("rhorVt",))
        self._get_data_by_keys(("r",))
        return self._Vt_rel_nd_uninit

    @derived_array
    def Vx(self):
        """Axial velocity :math:`V_x` [m/s], nodal array."""
        return self.Vx_nd * self._V_ref

    @derived_array
    def Vx_nd(self):
        r"""Non-dimensional axial velocity :math:`V_x/V_\mathrm{ref}` [-], nodal array."""
        self._get_data_by_keys(("rhoVx",))  # raise if velocity uninitialised
        return self._vel_nd_uninit("rhoVx")

    @derived_array
    def Vxrt(self):
        r"""Stacked polar velocity vector :math:`\mathbf{V}` [m/s, m/s, m/s], three-component nodal array."""
        # Require velocity, then scale the cached nondimensional stack in a
        # single allocation (no stack of three component temps).
        self._get_data_by_keys(("rhoVx", "rhoVr", "rhorVt"))
        return self._Vxrt_nd_uninit * self._V_ref

    @derived_array
    def Vxrt_nd(self):
        r"""Stacked nondimensional polar velocity :math:`\mathbf{V}/V_\mathrm{ref}` [-], three-component nodal array."""
        # Guard the momenta and r before returning the cached values.
        self._get_data_by_keys(("rho", "rhoVx", "rhoVr", "rhorVt"))
        self._get_data_by_keys(("r",))
        return self._Vxrt_nd_uninit

    @derived_array
    def Vxrt_rel(self):
        r"""Stacked relative-frame velocity vector :math:`\mathbf{V}^\mathrm{rel}` [m/s, m/s, m/s], nodal array of three components."""
        return np.stack((self.Vx, self.Vr, self.Vt_rel), axis=-1)

    @derived_array
    def Vy(self):
        r"""Cartesian y-velocity :math:`V_y` [m/s], nodal array.

        .. math::

            V_y = V_r \cos\theta - V_\theta \sin\theta
        """
        return self._Vxyz[..., 1]

    @derived_array
    def Vz(self):
        r"""Cartesian z-velocity :math:`V_z` [m/s], nodal array.

        .. math::

            V_z = -V_r \sin\theta - V_\theta \cos\theta
        """
        return self._Vxyz[..., 2]

    @derived_array
    def wdist(self):
        """Distance to nearest wall :math:`w` [m], nodal array.

        Defined as the distance from each grid node to the nearest viscous
        wall. Used by the turbulence models to compute turbulent viscosity;
        only required for viscous runs. Usually populated automatically by
        :meth:`~ember.grid.Grid.calculate_wdist` rather than called directly.

        """

        return self.wdist_nd * self.L_ref

    @derived_array
    def wdist_nd(self):
        r"""Nondimensional distance to nearest wall :math:`w/L_\mathrm{ref}` [-], nodal array."""
        return self._get_data_by_keys(("wdist",))

    @cached_array("x")
    def x(self, out):
        """Axial coordinate :math:`x` [m], nodal array."""
        x_nd = self._get_data_by_keys(("x",))
        out = _allocate_or_reuse(out, x_nd.shape)
        np.multiply(x_nd, self.L_ref, out=out)
        return out

    @derived_array
    def xr(self):
        """Stacked meridional coordinates :math:`(x, r)` [m, m], two-component nodal array."""
        return np.stack((self.x, self.r), axis=-1)

    @derived_array
    def xrrt(self):
        r"""Stacked pseudo-Cartesian coordinates :math:`(x, r, r\theta)` [m, m, m], three-component nodal array."""
        return pol_to_pseudocart(self.xrt)

    @derived_array
    def xrt(self):
        r"""Stacked polar coordinates :math:`(x, r, \theta)` [m, m, rad], three-component nodal array."""
        xrt = self._get_data_by_keys(("x", "r", "t")).copy()
        xrt[..., :2] *= self.L_ref
        return xrt

    @property
    def xrt_nd(self):
        r"""Stacked nondimensional polar coordinates :math:`(x/L_\mathrm{ref}, r/L_\mathrm{ref}, \theta)` [-, -, rad], nodal array of three components."""
        return self._get_data_by_keys(("x", "r", "t"))

    @derived_array
    def y(self):
        r"""Cartesian y-coordinate :math:`y` [m], nodal array.

        .. math::
            y = r \cos\theta

        """
        r = self.xrt[..., 1]
        t = self.xrt[..., 2]
        return r * np.cos(t)

    @derived_array
    def z(self):
        r"""Cartesian z-coordinate :math:`z` [m], nodal array.

        .. math::
            z = -r \sin\theta

        """
        r = self.xrt[..., 1]
        t = self.xrt[..., 2]
        return -r * np.sin(t)

    _data_keys = (
        "x",
        "r",
        "t",
        "rho",
        "rhoVx",
        "rhoVr",
        "rhorVt",
        "rhoe",
        "wdist",
        "mu_turb",
        "fac_lam",
    )

    _defaults = MappingProxyType(
        {
            "Nb": 1,
            "Omega": np.float32(0.0),
            "label": None,
            "L_ref": np.float32(1.0),
        }
    )

    cp = _make_fluid_property(
        "cp",
        r"""Specific heat at constant pressure :math:`c_p` [J/kg/K], nodal array.

        .. math::
            c_p = \frac{\partial h}{\partial T}\Bigg|_p

        """,
        "Rgas",
    )

    cv = _make_fluid_property(
        "cv",
        r"""Specific heat at constant volume :math:`c_v` [J/kg/K], nodal array.

        .. math::
            c_v = \frac{\partial u}{\partial T}\Bigg|_\rho

        """,
        "Rgas",
    )

    gamma = _make_fluid_property(
        "gamma",
        r"""Ratio of specific heats :math:`\gamma` [-].

    .. math::
        \gamma = \frac{c_p}{c_v}

    """,
    )

    h = _make_fluid_property(
        "h",
        r"""Static enthalpy :math:`h` [J/kg], nodal array.

        Carries an offset dependent on the arbitrary datum state where
        :math:`u = s = 0` at :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only
        changes in :math:`h` are physically meaningful, so :math:`h \neq c_p T`.
        See :ref:`datum-state`.
        """,
        "u",
    )

    kappa = _make_fluid_property(
        "kappa",
        r"Thermal conductivity :math:`\kappa` [W/m/K], nodal array.",
        "kappa",
    )

    mu = _make_fluid_property(
        "mu", r"Dynamic viscosity :math:`\mu` [kg/m/s], nodal array.", "rhoV"
    )

    P = _make_fluid_property("P", "Static pressure :math:`p` [Pa], nodal array", "P")

    Pr = _make_fluid_property(
        "Pr",
        r"""Prandtl number [-], nodal array.

    .. math ::
        \mathit{Pr} = \frac{c_p \mu}{k}

    """,
    )

    Rgas = _make_fluid_property("Rgas", "Specific gas constant [J/kg/K].", "Rgas")

    s = _make_fluid_property(
        "s",
        r"""Specific entropy :math:`s` [J/kg/K], nodal array.

        Defined relative to an arbitrary datum where :math:`u = s = 0` at
        :math:`(p_\mathrm{dtm}, T_\mathrm{dtm})`; only changes in :math:`s` are
        physically meaningful. See :ref:`datum-state`.
        """,
        "Rgas",
    )

    T = _make_fluid_property("T", "Temperature [K], nodal array.", "T")


def _not_at_cells(name, advice):
    """Property that refuses `name`, for :class:`_CellBlock`."""

    def getter(self):
        raise AttributeError(f"Block.cells has no {name}: {advice}.")

    return property(getter, doc=f"Not at cells: {advice}.")


class _CellBlock(Block):
    """What :attr:`Block.cells` gives: a block whose points are centres of cells.

    It has all that is at a point. What is formed from the grid would take the centres for nodes
    and be wrong, with no error, and what is of walls, patches or the solver belongs to
    the block. All of that raises here, and on slices and copies.
    """

    @cached_array("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
    def _u_nd_uninit(self, out):
        """As for any block, but for rounding: transport equations need it at each step."""
        keys = ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
        cons = self._get_data_by_keys(keys, raise_uninit=False)
        r = self._get_data_by_keys(("r",), raise_uninit=False)
        out = _allocate_or_reuse(out, self.shape)
        _cells.internal(cons, r, out)
        return out

    cells = _not_at_cells("cells", "its points are the cells already")


_NODES = ("vol", "dAi", "dAj", "dAk", "dA_quad")
_NODES += tuple(f"{name}_nd" for name in _NODES)
_NODES += ("grad", "vorticity", "vorticity_rel", "strain_rate")
_NODES += ("shape_cell", "shape_iface", "shape_jface", "shape_kface")
for _name in _NODES:
    _advice = f"it is formed from the nodes of the grid, so use block.{_name}"
    setattr(_CellBlock, _name, _not_at_cells(_name, _advice))

_OWN = ("ijk_wall_conv", "ijk_wall_visc", "Omega_wall", "Omega_wall_nd")
_OWN += ("i_cusp", "j_cusp", "i_perk", "n_levels_max", "tau_q_faces")
_OWN += ("residual_nd", "F_body_nd", "dt_vol_nd", "scratch", "damp_rfac")
_OWN += ("conserved_avg_nd", "conserved_filt_nd", "store", "store_coarse")
_OWN += ("store_mgrid",)
for _name in _OWN:
    _advice = f"it belongs to the block itself, so use block.{_name}"
    setattr(_CellBlock, _name, _not_at_cells(_name, _advice))
