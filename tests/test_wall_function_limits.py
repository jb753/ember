r"""Physical limits of the wall function in ``_visc_c/visc.c``.

It is the single point where the solver decides what a wall does, and two of its
choices are consequential but almost invisible in the source:

* the length scale ``d = vol/|dA|`` -- the wall-adjacent cell thickness. That
  is the right length for this cell-vertex scheme, because the velocity fed
  to the closure is the first off-wall *node*, a distance ``vol/A_wall`` away.
  A cell-centred code sampling its centroid would need ``d/2``. Substituting
  one for the other still yields a plausible, converging solution with the skin
  friction wrong by a factor of two.

* the laminar switch ``Re < 127.53373025``, which is the *root* of the two
  ``cf`` branches for the coefficients of the fit. Nothing in the source
  computes it, so editing the coefficients without recomputing it opens a
  silent discontinuity in ``cf``.

Below the switch ``cf = 2/Re``, and the closure collapses to the discrete
no-slip stress exactly -- not asymptotically::

    tau = cf*0.5*rho*V^2 = (2*mu/(rho*V*d))*0.5*rho*V^2 = mu*V/d
    y+  = Re*sqrt(cf/2)  = sqrt(Re)

which is what makes a point assertion possible here, with no refinement study
and no analytic reference flow. It also pins ``d`` *physically*: change the
length scale and ``tau == mu*V/d`` fails with a diagnosable message rather
than a numerical diff.

Method: the friction factor is called by itself (:func:`ember._visc.friction`),
and the stress, y+ and the choice of cell and face are taken from a block in
uniform flow. The direction of the stress, its moment about the axis and its work
at a wall that turns are in ``tests/test_visc.py``, against the definition.
"""

import numpy as np
import pytest
import viscous_util

import ember.block
import ember.block_util
import ember.solver
from ember import _visc, util
from ember.cases import build_duct_grid
from ember.fluid import PerfectFluid
from ember.inviscid import InviscidPatch

# Root of cf_lam = 2/Re and the turbulent curve fit, transcribed from
# friction_fit. Used only to place test points relative to the switch and as a
# vacuity guard -- never as an expected value.
RE_SWITCH = 127.53373025

# float32 kernel; the identities below were measured to hold at ~1e-7.
RTOL = 1e-5


@pytest.mark.parametrize("Re", [5.0, 30.0, 100.0])
def test_laminar_branch_is_two_over_re(Re):
    np.testing.assert_allclose(_visc.friction(Re), 2.0 / Re, rtol=RTOL)


def test_cf_continuous_across_laminar_switch():
    r"""``cf`` has no jump at ``Re = 127.53373025``.

    That constant is the root of ``2/Re`` and the turbulent fit for the
    current ``a1/a2/a3``; it is written as a literal and derived nowhere. Edit
    the coefficients without recomputing it and ``cf`` -- and so ``y+`` --
    steps discontinuously, with every existing test still green.

    Both values are read from the C on either side of the switch, so
    this asserts nothing about what the coefficients *are*, only that the two
    branches still meet. Across a bracket of +-1e-4 in Re the true jump is
    1.4e-4, which is just ``cf``'s own smooth variation over that interval; a
    1% error in ``a3`` raises it to 6.8e-3 and in ``a2`` to 4.0e-3. The 1e-3
    threshold therefore keeps ~7x headroom while still catching a coefficient
    edit of more than roughly 0.15%.
    """
    Re_lam, Re_turb = RE_SWITCH * (1.0 - 1e-4), RE_SWITCH * (1.0 + 1e-4)
    cf_lam, cf_turb = _visc.friction([Re_lam, Re_turb]).astype(np.float64)
    # The low side is laminar and the high side is not, so they do straddle it
    assert cf_lam == pytest.approx(2.0 / Re_lam, rel=3e-7), "low side is not laminar"
    assert cf_turb != pytest.approx(2.0 / Re_turb, rel=1e-6), "high side is not the fit"

    jump = abs(cf_turb - cf_lam) / cf_lam
    assert jump < 1e-3, (
        f"cf jumps by {jump:.3e} across Re={RE_SWITCH}: the switch constant no "
        "longer matches the curve-fit coefficients a1/a2/a3 and must be "
        "recomputed as the root of cf_lam = cf_turb"
    )


def test_fit_tracks_log_law():
    r"""Above the switch the fit is a log law, to within a few percent.

    With ``u_tau = V*sqrt(cf/2)``, the fit's ``cf`` at a given ``Re`` implies
    ``u+ = sqrt(2/cf)`` at ``y+ = Re/u+``. Across the log layer that pair
    should satisfy ``u+ = ln(y+)/0.41 + 5.0``. Measured, the fit sits 2-3%
    above it in ``u+`` over this range, so 5% leaves headroom and still fails
    on a coefficient edit that bends the curve away from the log law.
    """
    Re = np.geomspace(500.0, 2e4, 9)
    cf = _visc.friction(Re).astype(np.float64)
    uplus = np.sqrt(2.0 / cf)
    yplus = Re / uplus

    assert yplus.min() > 30.0 and yplus.max() < 1500.0, "not in the log layer"
    np.testing.assert_allclose(
        uplus,
        np.log(yplus) / 0.41 + 5.0,
        rtol=0.05,
        err_msg="the turbulent fit no longer follows the log law",
    )


def test_fit_cf_decreases_with_re():
    """Friction coefficient falls monotonically with Re, through the switch.

    A wall whose ``cf`` rose with Re over some interval would have a local
    stress growing faster than ``V^2``, which no smooth-wall law does.
    """
    Re = np.geomspace(1.0, 1e9, 400)
    cf = _visc.friction(Re).astype(np.float64)
    assert np.all(np.diff(cf) < 0.0)


# --------------------------------------------------------------------------
# Block level: the tests above are of the friction factor alone. They cannot
# catch a wrong cell or face, e.g. the volume of the far cell instead of the
# wall-adjacent one.
# --------------------------------------------------------------------------

SHAPE = (7, 9, 9)
NB = 36
# Three orders above production mu (1.8e-5), which puts the whole field on
# the laminar branch. Every other viscous fixture in the suite sits at
# Re ~ 1e5-1e7 and so has never executed that branch.
MU_LAMINAR = 0.05
VX_UNIFORM = 100.0


def _build_uniform_block():
    """Uniform axial flow, stationary, frictionless i-faces and default
    no-slip j/k walls.

    Geometry follows ``tests/test_wall_yplus.py``'s fixture; the flow field is
    reduced to a uniform one so that rho and V are identical on every wall
    face and the only thing varying across the k1 face is the cell geometry
    -- which is what this test is about.
    """
    pitch = 2.0 * np.pi / NB

    block = ember.block.Block(shape=SHAPE)
    block.set_Nb(NB)
    xrt = util.linmesh3((0.0, 0.15), (0.5, 0.9), (0.0, pitch), SHAPE)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=MU_LAMINAR, Pr=0.72))

    block.set_P_T(101325.0, np.full(SHAPE, 300.0, dtype=np.float32))
    block.set_Vx(np.full(SHAPE, VX_UNIFORM, dtype=np.float32))
    block.set_Vr(np.zeros(SHAPE, dtype=np.float32))
    block.set_Vt(np.zeros(SHAPE, dtype=np.float32))
    block.set_Omega(0.0)
    block.set_wdist(np.full(SHAPE, 0.008, dtype=np.float32))

    block.patches.append(InviscidPatch(i=0))
    block.patches.append(InviscidPatch(i=-1))
    # j and k faces carry no patch -> default no-slip walls.
    return block


def _wall_yplus_with(block, mu):
    """``ember.block_util.wall_yplus`` with a viscosity field of our choosing.

    The public helper reads ``block.mu_nd``, which a perfect gas fills with one
    repeated constant; this is the same call with a field that varies.
    """
    k1 = _visc.yplus(block, (mu, block.kappa_nd, block.cp_nd))[4]
    return {"yplus_k1": k1}


def test_wall_yplus_reads_the_local_viscosity():
    """y+ follows the viscosity at its own wall face, not a block constant.

    The wall function takes the mean of ``mu`` over the same nodes as of rho. In the laminar
    branch y+ = sqrt(Re) = sqrt(rho*V*d/mu), so quadrupling the viscosity over
    part of the wall halves y+ exactly there and leaves the rest untouched --
    which a block-wide constant could not reproduce, and which one
    taking mu at the wall plane instead of the interior one would shift by a
    cell.
    """
    block = _build_uniform_block()
    half = SHAPE[1] // 2
    mu = np.array(block.mu_nd)
    mu[:, half:, :] *= 4.0

    base = np.asarray(_wall_yplus_with(block, block.mu_nd)["yplus_k1"])
    got = np.asarray(_wall_yplus_with(block, np.asfortranarray(mu))["yplus_k1"])

    # The helper called with the block's own field must reproduce the public
    # one exactly -- otherwise the comparison below means nothing.
    np.testing.assert_array_equal(
        base, np.asarray(ember.block_util.wall_yplus(block)["yplus_k1"])
    )

    # Cell j spans nodes j and j+1, so cells from `half` on see the scaling
    # whole and cells below `half - 1` do not see it at all. The cell between
    # straddles the step and is left out.
    assert base.max() > 0.0, "fixture has no k1 wall to measure"
    np.testing.assert_allclose(got[:, half:], base[:, half:] / 2.0, rtol=RTOL)
    np.testing.assert_array_equal(got[:, : half - 1], base[:, : half - 1])


def test_block_yplus_matches_first_cell_reynolds():
    r"""On a real block, ``y+`` on the k1 wall is ``sqrt(Re)`` built from
    *that* cell's volume over *that* face's area.

    Every input is read from the block's own ``_nd`` accessors -- the same
    ones ``block_util.wall_yplus`` feeds to the kernel -- so this checks the
    plumbing rather than the formula: that the wall-adjacent cell volume and
    the wall face area reaching the wall function are the ones this face's
    geometry implies. Indexing the far cell, or the opposite face, moves ``d``
    and breaks it.

    The ``Re < RE_SWITCH`` guard is not decoration. ``test_wall_yplus.py``'s
    reference handles both branches but its laminar arm has never been
    evaluated, because the fixture sits three orders above the switch; without
    this assertion the same drift would silently empty this test too.
    """
    block = _build_uniform_block()
    got = np.asarray(ember.block_util.wall_yplus(block)["yplus_k1"], dtype=np.float64)

    rho = np.asarray(block.conserved_nd, dtype=np.float64)[..., 0]
    Vx = np.asarray(block.Vx_nd, dtype=np.float64)
    Vr = np.asarray(block.Vr_nd, dtype=np.float64)
    Vt = np.asarray(block.Vt_rel_nd, dtype=np.float64)
    vol = np.asarray(block.vol_nd, dtype=np.float64)
    dAk = np.asarray(block.dAk_nd, dtype=np.float64)
    mu = np.asarray(block.mu_nd, dtype=np.float64)

    def mean4(a, node):
        """kface corner average at a node plane: (i,j)/(i+1,j)/(i,j+1)/(i+1,j+1)."""
        return 0.25 * (
            a[:-1, :-1, node] + a[1:, :-1, node] + a[:-1, 1:, node] + a[1:, 1:, node]
        )

    # k1 wall: face plane 0, wall-adjacent cell 0, velocity at node plane 1.
    V = np.sqrt(mean4(Vx, 1) ** 2 + mean4(Vr, 1) ** 2 + mean4(Vt, 1) ** 2 + 1e-9)
    d = vol[:, :, 0] / np.sqrt((dAk[:, :, :, 0] ** 2).sum(axis=0))
    # mu is faced at the same node plane as rho -- it is a property of the
    # same state -- which is what the kernel does.
    Re = mean4(rho, 1) * V * d / mean4(mu, 1)

    assert Re.max() < RE_SWITCH, (
        f"Re reaches {Re.max():.1f}, above the switch at {RE_SWITCH}: this "
        "fixture no longer exercises the laminar branch and the identity "
        "below is vacuous -- lower MU_LAMINAR"
    )
    np.testing.assert_allclose(
        got,
        np.sqrt(Re),
        rtol=RTOL,
        err_msg="block y+ does not match sqrt(Re) built from vol/|dAk| on this face",
    )


def test_laminar_wall_drag_is_the_discrete_no_slip_stress():
    r"""Below the switch the wall function *is* a no-slip wall: ``tau = mu*V/d``.

    That is the viscous stress across the first cell for a linear profile from
    zero at the wall to ``V`` at ``d``, so the closure carries no modelling once
    the near-wall mesh is fine enough, and its mesh dependence vanishes there.

    The drag is the axial force on the cells beside the k1 wall less that with the
    wall made free. The flow is uniform and the faces have no axial area, so a
    free face has none, and the difference is the wall's alone.
    """
    drag = []
    for free in (True, False):
        block = _build_uniform_block()
        if free:
            block.patches.append(InviscidPatch(k=0))
        drag.append(viscous_util.run_pair(block, 1.0)[:, 1:-1, 0, 0])
    drag = drag[0] - drag[1]
    area = np.sqrt((block.dAk_nd[:, :, 1:-1, 0].astype(np.float64) ** 2).sum(axis=0))
    d = block.vol_nd[:, 1:-1, 0] / area
    V = float(block.Vx_nd[0, 0, 0])
    np.testing.assert_allclose(
        np.abs(drag),
        float(block.mu_nd[0, 0, 0]) * V / d * area,
        rtol=1e-4,
        err_msg="laminar-branch tau is not the discrete no-slip stress mu*V/d",
    )


# --------------------------------------------------------------------------
# Reichardt's law (law = 1). No switch and no closed form: the C inverts the
# law by Newton, so these check the law itself and that the fixed iteration
# count has converged.
# --------------------------------------------------------------------------

LAW_REICHARDT, LAW_SPALART, LAW_SST = 1, 2, 3


def _uplus_reichardt(s):
    """Reichardt's u+(y+), kappa = 0.41, in float64."""
    return np.log1p(0.41 * s) / 0.41 + 7.8 * (
        1.0 - np.exp(-s / 11.0) - s / 11.0 * np.exp(-s / 3.0)
    )


@pytest.mark.parametrize("Re", np.geomspace(1.0, 1e7, 15))
def test_reichardt_satisfies_the_law(Re):
    r"""The pair ``(y+, u+)`` that ``cf`` implies lies on Reichardt's law.

    ``u+ = V/u_tau = sqrt(2/cf)`` and ``y+ = Re/u+``, so the law holds at the
    returned ``cf`` only if the inversion has converged. The fit it starts
    from misses the law by up to 25%.
    """
    uplus = np.sqrt(2.0 / _visc.friction(Re, LAW_REICHARDT).astype(np.float64))
    yplus = Re / uplus
    np.testing.assert_allclose(uplus, _uplus_reichardt(yplus), rtol=RTOL)


def test_reichardt_sublayer_is_near_no_slip_stress():
    r"""Deep in the sublayer Reichardt tends to ``u+ = y+``, so ``tau`` tends to
    the discrete no-slip stress ``mu*V/d``.

    Not the exact identity of the fit's laminar branch: at ``Re = 1``
    (``y+ ~ 1``) the law's ``u+`` is 1% above ``y+``, so ``tau`` sits 1%
    below ``mu*V/d``.
    """
    np.testing.assert_allclose(_visc.friction(1.0, LAW_REICHARDT), 2.0, rtol=0.02)


def test_spalart_is_the_profile_of_the_model():
    """Of a layer of constant stress, integrated here, at any Reynolds number."""
    yplus = np.r_[0, np.geomspace(1e-4, 3e5, 400_001)]
    x = 0.41 * yplus
    slope = 1 / (1 + x**4 / (x**3 + 7.1**3))
    uplus = np.r_[0, np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(yplus))]
    Re = np.geomspace(0.01, 1e7, 400)
    found = np.sqrt(2.0 / _visc.friction(Re, LAW_SPALART).astype(np.float64))
    np.testing.assert_allclose(found, np.interp(Re / found, yplus, uplus), rtol=5e-5)


@pytest.mark.parametrize("law", [0, LAW_REICHARDT, LAW_SPALART, LAW_SST])
def test_friction_is_finite_at_any_reynolds_number(law):
    """A face of no area has ``Re ~ 1e21``, past the fit's zero at ``ln(Re) = 24``.

    That is also where the Newton start is floored. ``tests/test_visc.py`` has the
    force on such a face.
    """
    cf = _visc.friction([1e9, 1e12, 1e21], law)
    assert np.all(np.isfinite(cf)) and np.all(cf >= 0.0)


@pytest.mark.parametrize("other", ["reichardt", "spalart", "sst"])
def test_the_law_reaches_the_march(other):
    """``Solver.wall_law`` changes the marched solution, and stays finite.

    A short viscous march of a small duct under each law: the two must both
    stay finite and must differ, or the option is not reaching the kernel.
    """
    cons = {}
    for law in ("fit", other):
        grid = build_duct_grid(8000, nj=17, nk=17)
        hist = ember.solver.Solver(
            n_step=6, n_step_log=6, n_levels=0, fac_mgrid=0.0, wall_law=law
        ).run(grid)
        assert not hist.diverged
        cons[law] = np.array(grid[0].conserved_nd)
        assert np.all(np.isfinite(cons[law]))
    assert not np.array_equal(cons["fit"], cons[other])
