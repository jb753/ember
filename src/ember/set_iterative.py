r"""Iterative setter functions for :class:`~ember.block.Block` objects.

This module provides iterative solvers for initialising
:class:`~ember.block.Block` objects with flow fields from combined
thermodynamic and kinematic variable sets that do not have a closed-form
solution for the corresponding conserved variables. For example, stagnation
pressure depends on both velocity and static pressure. These functions run a
fixed-point iteration on density to solve the ensuing implicit equations, then
modify the block in place with the converged flow field. Like the non-iterative
setters such as :func:`~ember.block.Block.set_P_T`, inputs must be
broadcastable to the block shape.

The prescribed stagnation enthalpy and flow angles are in the absolute
(stationary) frame; the velocity magnitude is closed by a Mach number, a
meridional mass flux, or a fixed swirl.

.. autosummary::

   set_ho_s_Ma_Alpha_Beta
   set_ho_s_rhoVm_Alpha_Beta
   set_ho_s_rhoVm_Vt_Beta

For rotating rows: rothalpy (or relative total conditions) and relative flow
angles are prescribed, and the energy balance is closed with the absolute
velocity through the local blade speed :math:`U = r\,\Omega`. The block must
carry its radial coordinate before these are called (angular velocity defaults
to zero if not set).

.. autosummary::

   set_I_s_Ma_rel_Alpha_rel_Beta
   set_Po_To_Ma_rel_Alpha_rel_Beta

Example usage
=============

Initialise a block from stagnation conditions, a relative Mach number that
ramps along the block, and flow angles:

.. code-block:: python

    import numpy as np
    import ember.block
    import ember.fluid
    import ember.set_iterative

    fluid = ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.7)
    block = ember.block.Block(shape=(4,))
    block.set_fluid(fluid)
    block.set_r(1.0)  # blade speed is U = r * Omega, so the radius is required
    block.set_Omega(100.0)

    # Absolute Po [Pa] and To [K], relative Mach, yaw and pitch [deg]. Scalars
    # broadcast across the block; Ma_rel here is a profile.
    ember.set_iterative.set_Po_To_Ma_rel_Alpha_rel_Beta(
        block, Po=1.0e5, To=300.0, Ma_rel=np.linspace(0.2, 0.6, 4),
        Alpha_rel=0.0, Beta=0.0,
    )
    # block.Po ~ 1e5, block.To ~ 300, block.Ma_rel ~ [0.2 ... 0.6];
    # block.Ma (absolute) differs from Ma_rel by the wheel speed

"""

import numpy as np

from ember.util import angles_to_components

f32 = np.float32

# Default convergence parameters for iterative setters
_DEFAULT_MAX_ITER = 200
_DEFAULT_TOL = 1e-6
# set_ho_s_rhoVm_Vt_Beta: most fixed-point steps a Newton step may take
# before its root is bracketed, a floor on the squared velocity that keeps
# the log finite, and the mass flux residual at float32 round-off, before
# the cancellation in ho_m - h that scales it up
_NEWTON_STEP_CAP = f32(4.0)
_TINY = f32(1e-30)
_G_FLOOR = f32(4.0) * np.finfo(f32).eps


def _iterate_rho(
    block,
    H_nd,
    s_nd,
    Alpha,
    Beta,
    speed,
    max_iter,
    tol,
    U_nd=0.0,
    rothalpy=False,
):
    r"""Solve for density along an isentrope and store the converged flow.

    The speed :math:`V` returned by ``speed(rho, u)`` is in the frame turning
    at blade speed ``U_nd``, zero for the absolute frame, and is split there by
    ``Alpha`` and ``Beta``. The static enthalpy then closes the energy equation
    with the absolute velocity, :math:`V_\theta = V_{\theta,\mathrm{rel}} + U`,

    .. math::
        h = H - \tfrac12 V_\mathrm{abs}^2 + W V_\theta ,

    where :math:`H` is the stagnation enthalpy and :math:`W = 0`, or with
    ``rothalpy`` the rothalpy and :math:`W = U`. Density and internal energy
    are under-relaxed by a half, which holds the map contracting at Mach
    numbers where the bare map would diverge, and the first guess is that same
    half step from the stagnation state.

    All inputs are nondimensional except the angles [deg]. Returns ``block``.
    """
    fluid = block.fluid
    H_nd = np.asarray(H_nd, dtype=f32)
    s_nd = np.asarray(s_nd, dtype=f32)
    Alpha = np.asarray(Alpha, dtype=f32)
    Beta = np.asarray(Beta, dtype=f32)
    W_nd = U_nd if rothalpy else f32(0.0)
    half = f32(0.5)

    def static_enthalpy(rho, u):
        V = speed(rho, u)
        Vx, Vr, Vt_rel = angles_to_components(V, Alpha, Beta)
        Vt = Vt_rel + U_nd
        h = H_nd - half * (Vx**2 + Vr**2 + Vt**2) + W_nd * Vt
        return h, (Vx, Vr, Vt)

    rho, u = fluid.set_h_s(H_nd, s_nd)
    h, _ = static_enthalpy(rho, u)
    rho, u = fluid.set_h_s(half * (H_nd + h), s_nd)

    for _ in range(max_iter):
        h, V = static_enthalpy(rho, u)
        rho_new, u_new = fluid.set_h_s(h, s_nd)
        change = np.abs(rho_new - rho)
        if np.all(change < tol * np.minimum(rho_new, rho)):
            rho, u = rho_new, u_new
            break
        rho = half * (rho_new + rho)
        u = half * (u_new + u)
    else:
        raise RuntimeError(
            f"Iterative setter did not converge after {max_iter} iterations"
        )

    V_ref = fluid.V_ref
    block._set_rho_u_nd(rho, u)
    block.set_Vx(V[0] * V_ref)
    block.set_Vr(V[1] * V_ref)
    block.set_Vt(V[2] * V_ref)
    return block


def _speed_at_mach(fluid, Ma):
    """The speed constraint of a Mach number: ``Ma`` times the speed of sound."""

    def speed(rho, u):
        return Ma * fluid.get_a(rho, u)

    return speed


def _blade_speed(block):
    r"""Nondimensional blade speed :math:`r\,\Omega` [--], once the radius is set."""
    if not block._versions.get("r", False):
        raise ValueError(
            "Radial coordinates (r) must be initialized before using relative "
            "frame quantities. Use block.set_x() / block.set_r() to set "
            "coordinates first."
        )
    return block.r_nd * block.Omega_nd


def set_ho_s_Ma_Alpha_Beta(
    block,
    ho,
    s,
    Ma,
    Alpha=0.0,
    Beta=0.0,
    max_iter=_DEFAULT_MAX_ITER,
    tol=_DEFAULT_TOL,
):
    """Set the flow field from stagnation enthalpy, entropy, absolute Mach number and flow angles.

    Entropy is held constant while density is iterated until the static state
    and the velocity implied by the Mach number satisfy the stagnation
    enthalpy. Velocities are in the absolute (stationary) frame.

    Parameters
    ----------
    block : Block
        Block to modify in place.
    ho : array-like
        Stagnation enthalpy [J/kg]. Must broadcast to block shape.
    s : array-like
        Specific entropy [J/kg/K]. Must broadcast to block shape.
    Ma : array-like
        Absolute Mach number [-]. Must broadcast to block shape.
    Alpha : array-like, default 0.0
        Absolute yaw angle [deg]. Must broadcast to block shape.
    Beta : array-like, default 0.0
        Pitch angle [deg]. Must broadcast to block shape.
    max_iter : int, default 200
        Maximum number of iterations before a :class:`RuntimeError` is raised.
    tol : float, default 1e-6
        Relative convergence tolerance on density.
    """
    fluid = block.fluid
    return _iterate_rho(
        block,
        ho / fluid.u_ref,
        s / fluid.Rgas_ref,
        Alpha,
        Beta,
        _speed_at_mach(fluid, Ma),
        max_iter,
        tol,
    )


def set_ho_s_rhoVm_Alpha_Beta(
    block,
    ho,
    s,
    rhoVm,
    Alpha=0.0,
    Beta=0.0,
    max_iter=_DEFAULT_MAX_ITER,
    tol=_DEFAULT_TOL,
):
    """Set the flow field from stagnation enthalpy, entropy, meridional mass flux and flow angles.

    Entropy is held constant while density is iterated until the static state
    and the velocity implied by the meridional mass flux satisfy the stagnation
    enthalpy. Velocities are in the absolute (stationary) frame.

    Parameters
    ----------
    block : Block
        Block to modify in place.
    ho : array-like
        Stagnation enthalpy [J/kg]. Must broadcast to block shape.
    s : array-like
        Specific entropy [J/kg/K]. Must broadcast to block shape.
    rhoVm : array-like
        Meridional mass flux (momentum density) [kg/m^2/s]. Must broadcast to
        block shape.
    Alpha : array-like, default 0.0
        Absolute yaw angle [deg]. Must broadcast to block shape.
    Beta : array-like, default 0.0
        Pitch angle [deg]. Must broadcast to block shape.
    max_iter : int, default 200
        Maximum number of iterations before a :class:`RuntimeError` is raised.
    tol : float, default 1e-6
        Relative convergence tolerance on density.
    """
    fluid = block.fluid
    rhoV_nd = rhoVm / fluid.rhoV_ref / np.cos(np.radians(Alpha))

    def speed(rho, u):
        return rhoV_nd / rho

    return _iterate_rho(
        block,
        ho / fluid.u_ref,
        s / fluid.Rgas_ref,
        Alpha,
        Beta,
        speed,
        max_iter,
        tol,
    )


def set_ho_s_rhoVm_Vt_Beta(
    block,
    ho,
    s,
    rhoVm,
    Vt,
    Beta=0.0,
    max_iter=_DEFAULT_MAX_ITER,
    tol=_DEFAULT_TOL,
    supersonic=False,
):
    r"""Set the flow field from stagnation enthalpy, entropy, meridional mass flux and fixed swirl.

    The stagnation enthalpy, entropy and tangential velocity are held fixed
    while the meridional velocity and static state adjust to carry the
    prescribed meridional mass flux :math:`\rho V_m`. Holding :math:`V_\theta`
    rather than the yaw angle conserves angular momentum at fixed radius, unlike
    :func:`set_ho_s_rhoVm_Alpha_Beta`.

    :math:`\rho V_m` is maximised at meridional Mach number unity, so below
    that maximum two states carry it, one subsonic and one supersonic;
    `supersonic` selects which. A :class:`RuntimeError` is raised if the
    requested value exceeds the sonic maximum.

    Parameters
    ----------
    block : Block
        Block to modify in place.
    ho : array-like
        Stagnation enthalpy [J/kg]. Must broadcast to block shape.
    s : array-like
        Specific entropy [J/kg/K]. Must broadcast to block shape.
    rhoVm : array-like
        Meridional mass flux (momentum density) [kg/m^2/s]. Must broadcast to
        block shape.
    Vt : array-like
        Tangential (swirl) velocity, held fixed [m/s]. Must broadcast to block
        shape.
    Beta : array-like, default 0.0
        Pitch angle [deg]. Must broadcast to block shape.
    max_iter : int, default 200
        Maximum number of iterations before a :class:`RuntimeError` is raised.
    tol : float, default 1e-6
        Relative convergence tolerance on density.
    supersonic : bool or array-like of bool, default False
        Solve for the supersonic meridional branch rather than the subsonic,
        everywhere or element by element. Must broadcast to block shape.
    """

    # Nondimensionalise inputs
    fluid = block.fluid
    ho_nd = np.asarray(ho / fluid.u_ref, dtype=f32)
    s_nd = np.asarray(s / fluid.Rgas_ref, dtype=f32)
    rhoVm_nd = np.asarray(rhoVm / fluid.rhoV_ref, dtype=f32)
    Vt_nd = np.asarray(Vt / fluid.V_ref, dtype=f32)
    Beta = np.asarray(Beta, dtype=f32)

    # Meridional stagnation enthalpy: kinetic energy of the fixed swirl is
    # always present, so the meridional component sees a reduced stagnation
    # enthalpy ho_m = ho - 0.5*Vt^2. Note ho is referenced to the fluid datum
    # (u = s = 0 at the datum state), so ho_m may be negative without being
    # unphysical; feasibility is governed by the sonic limit below, not by the
    # sign of ho_m.
    ho_m_nd = ho_nd - f32(0.5) * Vt_nd**2

    # Solve flat, over the broadcast shape of the inputs, so that each
    # branch's map below can run on its own elements alone: the supersonic map
    # on a subsonic state, or the reverse, can leave a real fluid's fit box.
    shape = np.broadcast_shapes(
        ho_m_nd.shape, s_nd.shape, rhoVm_nd.shape, np.shape(supersonic)
    )
    ho_m_nd, s_nd, rhoVm_nd = (
        np.broadcast_to(q, shape).ravel() for q in (ho_m_nd, s_nd, rhoVm_nd)
    )
    sup = np.broadcast_to(np.asarray(supersonic, dtype=bool), shape).ravel()
    sub = ~sup

    # The meridional mass flux rho*Vm is maximised at meridional Mach number
    # unity. Locate the sonic state (Vm = a) to check for choking. At the sonic
    # point, h_static = ho_m - 0.5*a^2 with a^2 = a(h_static, s)^2, solved by
    # simple fixed-point iteration.
    rho_stag, u_stag = fluid.set_h_s(ho_m_nd, s_nd)
    rho_sonic, u_sonic = rho_stag, u_stag
    for _ in range(max_iter):
        a_sonic = fluid.get_a(rho_sonic, u_sonic)
        h_sonic = ho_m_nd - f32(0.5) * a_sonic**2
        rho_new, u_new = fluid.set_h_s(h_sonic, s_nd)
        if np.all(np.abs(rho_new - rho_sonic) <= tol * rho_new):
            rho_sonic, u_sonic = rho_new, u_new
            break
        rho_sonic = f32(0.5) * rho_new + f32(0.5) * rho_sonic
        u_sonic = f32(0.5) * u_new + f32(0.5) * u_sonic
    Vm_sonic = fluid.get_a(rho_sonic, u_sonic)
    rhoVm_max = rho_sonic * Vm_sonic

    if np.any(rhoVm_nd > rhoVm_max):
        raise RuntimeError(
            "Meridional flow chokes: requested mass flux exceeds the sonic "
            f"maximum (rhoVm={rhoVm_nd * fluid.rhoV_ref}, "
            f"rhoVm_max={rhoVm_max * fluid.rhoV_ref} [kg/m^2/s])."
        )

    # Newton on x = ln(rho) for G(x) = ln(rho Vm) - ln(rhoVm), with Vm from the
    # energy, sqrt(2 (ho_m - h)). Along the isentrope dG/dx = 1 - 1/Ma_m^2, and
    # G is concave for any classical gas, so seeded on the stagnation side of a
    # subsonic root Newton converges without crossing it, and seeded on the
    # sonic side of a supersonic root it overshoots, then converges from below.

    # No meridional flow is the stagnation state on the subsonic branch, where
    # G is singular, and no state at all on the supersonic one.
    still = rhoVm_nd <= 0.0
    if np.any(still & sup):
        raise RuntimeError(
            "No supersonic state carries zero meridional mass flux "
            f"(rhoVm={rhoVm_nd[still & sup] * fluid.rhoV_ref} [kg/m^2/s])."
        )
    lnm = np.log(np.where(still, f32(1.0), rhoVm_nd))
    x_sonic = np.log(rho_sonic)
    x = np.empty_like(lnm)
    if sub.any():
        # One step of the subsonic fixed-point map from stagnation, velocity
        # from the mass flux then density from the energy: it lands between the
        # root and stagnation, and away from Vm = 0, where G is singular.
        Vm = rhoVm_nd[sub] / rho_stag[sub]
        rho_sub, _ = fluid.set_h_s(ho_m_nd[sub] - f32(0.5) * Vm**2, s_nd[sub])
        x[sub] = np.log(rho_sub)
    if sup.any():
        # One step of the supersonic fixed-point map from sonic, which lands
        # between the root and sonic.
        x[sup] = lnm[sup] - np.log(Vm_sonic[sup])
    x_lo = np.where(sup, -np.inf, x_sonic).astype(f32)
    x_hi = np.where(sup, x_sonic, np.log(rho_stag)).astype(f32)
    slope_sign = np.where(sup, f32(1.0), f32(-1.0))

    rho = np.empty_like(lnm)
    u = np.empty_like(lnm)
    G_last = np.zeros_like(lnm)
    dG_last = np.ones_like(lnm)
    G_tol_last = np.full_like(lnm, _G_FLOOR)
    rho[still], u[still] = rho_stag[still], u_stag[still]
    active = ~still
    for _ in range(max_iter):
        i = np.flatnonzero(active)
        if not i.size:
            break
        rho_i = np.exp(x[i])
        _, u_i = fluid.set_rho_s(rho_i, s_nd[i])
        rho[i], u[i] = rho_i, u_i
        h_i = fluid.get_h(rho_i, u_i)
        a_i = fluid.get_a(rho_i, u_i)
        Vm2 = np.maximum(f32(2.0) * (ho_m_nd[i] - h_i), _TINY)
        G = f32(0.5) * np.log(Vm2) + x[i] - lnm[i]
        dG = f32(1.0) - a_i**2 / Vm2
        # Round-off in G, from the cancellation in ho_m - h, which grows as the
        # kinetic energy becomes small against the enthalpy
        G_tol = _G_FLOOR * (f32(1.0) + (np.abs(ho_m_nd[i]) + np.abs(h_i)) / Vm2)
        G_last[i], dG_last[i], G_tol_last[i] = G, dG, G_tol

        # Narrow the bracket on the side this point turned out to be
        below = slope_sign[i] * G > 0.0
        x_hi[i] = np.where(below, x[i], x_hi[i])
        x_lo[i] = np.where(below, x_lo[i], x[i])

        # A step leaving the bracket bisects instead. Until a supersonic state
        # has a point below its root, a step is capped at _NEWTON_STEP_CAP
        # fixed-point steps, the fixed-point step being G itself, so overshoot
        # is at most (_NEWTON_STEP_CAP - 1) times the distance to the root.
        # Near the low-density edge of a real fluid's fit box that can still
        # leave the box, and the fluid raises.
        with np.errstate(divide="ignore", invalid="ignore"):
            step = G / dG
        capped = ~np.isfinite(x_lo[i]) & ~(np.abs(step) <= _NEWTON_STEP_CAP * np.abs(G))
        step = np.where(capped, _NEWTON_STEP_CAP * G, step)
        x_new = x[i] - step
        outside = ~((x_new > x_lo[i]) & (x_new < x_hi[i]))
        bisect = outside & np.isfinite(x_lo[i])
        x_new = np.where(bisect, f32(0.5) * (x_lo[i] + x_hi[i]), x_new)

        # Done on a step below the tolerance, or on a mass flux matched to
        # round-off: near sonic, where dG/dx vanishes, the density is
        # ill-conditioned in the mass flux and no step test can be met. Either
        # way the state kept is the one just evaluated.
        done = (np.abs(x_new - x[i]) < tol) | (np.abs(G) < G_tol)
        x[i] = np.where(done, x[i], x_new)
        active[i] = ~done
    else:
        raise RuntimeError(
            f"set_ho_s_rhoVm_Vt_Beta did not converge after {max_iter} iterations"
        )

    # A step can fall below the tolerance without the mass flux being matched,
    # on a bracket that missed its root because the sonic state bounding it is
    # a little out: raise rather than hand that state back.
    missed = np.abs(G_last) > np.maximum(G_tol_last, f32(2.0) * tol * np.abs(dG_last))
    if np.any(missed):
        idx = np.flatnonzero(missed)
        raise RuntimeError(
            f"set_ho_s_rhoVm_Vt_Beta matched no state to the mass flux at "
            f"{idx.size} of {missed.size} points, worst relative mass flux "
            f"residual {float(np.max(np.abs(np.expm1(G_last[idx])))):.3e}."
        )

    # Back to the broadcast shape. Decompose the converged meridional velocity
    # by the pitch angle and apply the fixed swirl. Vt is set in dimensional
    # form below.
    rho, u, rhoVm_nd = (q.reshape(shape) for q in (rho, u, rhoVm_nd))
    Vm = rhoVm_nd / rho
    beta_rad = np.radians(Beta)
    Vx = Vm * np.cos(beta_rad)
    Vr = Vm * np.sin(beta_rad)

    V_ref = fluid.V_ref
    block._set_rho_u_nd(rho, u)
    block.set_Vx(Vx * V_ref)
    block.set_Vr(Vr * V_ref)
    block.set_Vt(Vt_nd * V_ref)

    return block


def set_I_s_Ma_rel_Alpha_rel_Beta(
    block,
    I,
    s,
    Ma_rel,
    Alpha_rel,
    Beta,
    max_iter=_DEFAULT_MAX_ITER,
    tol=_DEFAULT_TOL,
):
    r"""Set the flow field from rothalpy, entropy, relative Mach number and relative flow angles.

    Entropy is held constant while density is iterated until the static state
    and the relative velocity satisfy the rothalpy
    :math:`I = h + \tfrac12 V^2 - U V_\theta`, where :math:`V_\theta` is the
    absolute tangential velocity and :math:`U = r\,\Omega` the blade speed. Set
    the block radius (and rotation rate, if rotating) first.

    Parameters
    ----------
    block : Block
        Block to modify in place.
    I : array-like
        Rothalpy [J/kg]. Must broadcast to block shape.
    s : array-like
        Specific entropy [J/kg/K]. Must broadcast to block shape.
    Ma_rel : array-like
        Relative-frame Mach number [-]. Must broadcast to block shape.
    Alpha_rel : array-like
        Relative yaw angle [deg]. Must broadcast to block shape.
    Beta : array-like
        Pitch angle [deg]. Must broadcast to block shape.
    max_iter : int, default 200
        Maximum number of iterations before a :class:`RuntimeError` is raised.
    tol : float, default 1e-6
        Relative convergence tolerance on density.

    Raises
    ------
    ValueError
        If the block radius has not been set.
    """
    U_nd = _blade_speed(block)
    fluid = block.fluid
    return _iterate_rho(
        block,
        I / fluid.u_ref,
        s / fluid.Rgas_ref,
        Alpha_rel,
        Beta,
        _speed_at_mach(fluid, Ma_rel),
        max_iter,
        tol,
        U_nd=U_nd,
        rothalpy=True,
    )


def set_Po_To_Ma_rel_Alpha_rel_Beta(
    block,
    Po,
    To,
    Ma_rel,
    Alpha_rel,
    Beta,
    max_iter=_DEFAULT_MAX_ITER,
    tol=_DEFAULT_TOL,
):
    r"""Set the flow field from absolute total conditions, relative Mach number and relative flow angles.

    The total pressure and temperature fix the absolute stagnation enthalpy and
    entropy. Entropy is held constant while density is iterated until the static
    state and the relative velocity satisfy
    :math:`h_0 = h + \tfrac12 V^2`, with :math:`V` the absolute velocity and
    blade speed :math:`U = r\,\Omega`. Set the block radius (and rotation rate,
    if rotating) first.

    Parameters
    ----------
    block : Block
        Block to modify in place.
    Po : array-like
        Absolute total pressure [Pa]. Must be positive and broadcast to block
        shape.
    To : array-like
        Absolute total temperature [K]. Must be positive and broadcast to block
        shape.
    Ma_rel : array-like
        Relative-frame Mach number [-]. Must broadcast to block shape.
    Alpha_rel : array-like
        Relative yaw angle [deg]. Must broadcast to block shape.
    Beta : array-like
        Pitch angle [deg]. Must broadcast to block shape.
    max_iter : int, default 200
        Maximum number of iterations before a :class:`RuntimeError` is raised.
    tol : float, default 1e-6
        Relative convergence tolerance on density.

    Raises
    ------
    ValueError
        If the block radius has not been set, or ``Po`` or ``To`` is not
        positive and finite.
    """
    for name, value in (("Po", Po), ("To", To)):
        value = np.asarray(value)
        if not (np.isfinite(value) & (value > 0.0)).all():
            raise ValueError(f"{name} must be positive and finite.")
    U_nd = _blade_speed(block)

    fluid = block.fluid
    rhoo_nd, uo_nd = fluid.set_P_T(Po / fluid.P_ref, To / fluid.T_ref)
    return _iterate_rho(
        block,
        fluid.get_h(rhoo_nd, uo_nd),
        fluid.get_s(rhoo_nd, uo_nd),
        Alpha_rel,
        Beta,
        _speed_at_mach(fluid, Ma_rel),
        max_iter,
        tol,
        U_nd=U_nd,
    )
