r"""Equations for fields that the flow carries, such as a tracer.

A :class:`Transport` says which named :attr:`~ember.block.Block.fields` the solver is to
find, and what is in the equation of each,

.. math::
    \frac{\partial \rho \phi}{\partial t} + \nabla \cdot (\rho \mathbf{V} \phi)
    = \nabla \cdot (\Gamma \nabla \phi) + S

with a diffusivity :math:`\Gamma` and a source :math:`S` that are functions of a block.
:class:`~ember.implicit.ImplicitSolver` takes one as its
:attr:`~ember.implicit.ImplicitSolver.transport`, and solves for the fields along with the
flow::

    from ember.implicit import ImplicitSolver
    from ember.transport import Transport

    class Tracer(Transport):
        names = ("c",)

        def diffusivity(self, block):
            c = block.cells
            return {"c": c.mu / 0.7 + c.mu_turb / 0.9}

    for block in grid:
        block.set_field("c", 0.0)
        for patch in block.patches.inlet:
            patch.set_field("c", 1.0)

    ImplicitSolver(n_step=1000, transport=Tracer()).run(grid)
    grid[0].fields["c"]

The flow does not depend on the fields.

**Functions of a block.** They are called at each step, for each block, with the flow as it
is then. What they return is at the cells, so read values from :attr:`Block.cells
<ember.block.Block.cells>`, and derivatives from :meth:`Block.grad <ember.block.Block.grad>`,
:attr:`~ember.block.Block.vorticity`, :attr:`~ember.block.Block.vorticity_rel` and
:attr:`~ember.block.Block.strain_rate`. During a march ``block.cells.mu_turb`` is up to date,
while ``block.mu_turb`` is only set at the end. They should not alter the block.

**Boundaries.** An inlet holds each node at the value from :meth:`InletPatch.set_field
<ember.patch.InletPatch.set_field>`. Nothing crosses a wall, unless :attr:`Transport.at_wall` has
a value for the field there, and at an outlet the field leaves with the flow. Mixing planes are
not covered yet.

**Accuracy.** The fields are carried upwind to first order along the lines of the mesh. So a
field that has settled does not go beyond the values that come in and what the source
makes, but a sharp edge is spread over some cells where the flow crosses those lines. On the
way there a field may go a little beyond, by up to a tenth of its range in the first steps,
so a function that needs one above zero should allow for that.
Diffusion is between neighbours along the lines of the mesh. That leaves out part of it where
the lines are not at right angles, and is right near a wall, where a field changes
mostly across it.

**Turbulence.** :class:`SpalartAllmaras` is the equation of that model. So far it is solved
for beside the flow, which takes its turbulent viscosity from a mixing length as before.

.. autosummary::

   SpalartAllmaras
   Transport
"""

import numpy as np

from ember import block_util

__all__ = ["SpalartAllmaras", "Transport"]


class Transport:
    """Fields that the flow carries, and what is in the equation of each.

    Make a subclass with :attr:`names`, and either function that the equations need. With
    neither, the fields are only carried.
    """

    names = ()
    """Names of the fields to solve for. Each is to be set on every block, as the first
    guess, and on every inlet."""

    at_wall = {}  # noqa: RUF012
    """Values to hold fields at on walls that the flow sticks to, by name. Nothing of any
    other field crosses a wall."""

    def diffusivity(self, block):
        r"""Diffusivity :math:`\Gamma` of each field at the cells of a block.

        Parameters
        ----------
        block : Block

        Returns
        -------
        dict
            From name to :math:`\Gamma` [kg/m/s], not below zero, as a number or an array of
            the shape of the cells. Any field left out has none.
        """
        del block
        return {}

    def source(self, block):
        r"""Source of each field at the cells of a block, and how fast it is used up.

        The source is all of :math:`S`, with any part that uses the field up. So that this
        part is stable at any time step, its rate :math:`D = -\partial S / \partial \phi` is
        given too. For decay at a rate :math:`k`, that is ``(-c.rho * k * phi, c.rho * k)``,
        with ``phi = c.fields["phi"]``.

        Each node takes :math:`S + D (\phi_\mathrm{cell} - \phi)` of the cells round it, as
        the source is wanted at the value of the node itself. The difference is of second
        order in the size of the cells. A field that has settled is then above zero, if its
        sinks are in :math:`D`.

        Parameters
        ----------
        block : Block

        Returns
        -------
        dict
            From name to a pair: :math:`S` per volume, in the units of the field times
            kg/m\ :sup:`3`/s, and :math:`D` [kg/m\ :sup:`3`/s], not below zero. Each is a
            number or an array of the shape of the cells. Any field left out has none.
        """
        del block
        return {}


_KAPPA, _SIGMA = 0.41, 2 / 3
_CB1, _CB2 = 0.1355, 0.622
_CW1 = _CB1 / _KAPPA**2 + (1 + _CB2) / _SIGMA
_CW2, _CW3, _CV1 = 0.3, 2.0, 7.1


class SpalartAllmaras(Transport):
    r"""The one-equation turbulence model of Spalart and Allmaras, without its trip terms.

    The field ``nu_sa`` is :math:`\tilde\nu` [m\ :sup:`2`/s], in

    .. math::
        \frac{D \tilde\nu}{D t} = c_{b1} \tilde S \tilde\nu
        - c_{w1} f_w \left(\frac{\tilde\nu}{d}\right)^2
        + \frac{1}{\sigma} \left[ \nabla \cdot \left( (\nu + \tilde\nu) \nabla \tilde\nu \right)
        + c_{b2} |\nabla \tilde\nu|^2 \right]

    with the constants and functions of the `Turbulence Modeling Resource
    <https://tmbwg.github.io/turbmodels/spalart.html>`_, where it is SA-noft2. It is zero on
    walls. An inlet with turbulent flow has three to five times :math:`\nu`::

        for block in grid:
            nu = block.mu / block.rho
            block.set_field("nu_sa", 3 * nu)
            for patch in block.patches.inlet:
                patch.set_field("nu_sa", 3 * nu.mean())

    :math:`\tilde S` is the vorticity of the absolute velocity and a correction that makes it
    :math:`u_\tau/\kappa d` in the inner part of a boundary layer, down to the wall. In cells on a
    wall it is set to that, with the friction velocity of the wall function: the flow slips on
    wall nodes, and so its velocity does not give the gradient there.

    :math:`d` is :attr:`~ember.block.Block.wdist`. It should have no limit, which
    :meth:`Grid.calculate_wdist <ember.grid.Grid.calculate_wdist>` can put on it for a mixing length.
    Nothing is produced where :attr:`~ember.block.Block.fac_lam` is one.
    """

    names = ("nu_sa",)
    at_wall = {"nu_sa": 0.0}  # noqa: RUF012

    @staticmethod
    def _get_nu_sa(cells):
        """The field where it is above zero, as it may not be in the first steps."""
        return np.maximum(cells.fields["nu_sa"], 0)

    @staticmethod
    def _get_strain(block, nu_sa, nu, d):
        r"""The :math:`\tilde S` of production and destruction, and its rate with the field."""
        curl = np.sqrt((block.vorticity**2).sum(-1))
        x = nu_sa / nu
        below = 1 + x * _get_fv1(x)
        out = curl + nu_sa / (_KAPPA * d) ** 2 * (1 - x / below)
        # The change of f_v1 with x is 3 x^2 c_v1^3 / (x^3 + c_v1^3)^2
        bend = 3 * x**4 * _CV1**3 / (x**3 + _CV1**3) ** 2
        rate = (1 - x / below - x * (1 - bend) / below**2) / (_KAPPA * d) ** 2
        # By the friction velocity on walls, and in a corner that of the wall with the most
        friction = np.zeros_like(out)
        yplus = block_util.wall_yplus(block)
        for axis, letter in enumerate("ijk"):
            area = np.sqrt((getattr(block, f"dA{letter}") ** 2).sum(0))
            for end, name in ((0, f"yplus_{letter}1"), (-1, f"yplus_n{letter}")):
                cell = (*(slice(None),) * axis, end)
                height = block.vol[cell] / area[cell]
                found = yplus[name].reshape(height.shape) * nu[cell] / height
                friction[cell] = np.maximum(friction[cell], found)
        out = np.where(friction > 0, friction / (_KAPPA * d), out)
        rate[(friction > 0) | (out < 0.3 * curl)] = 0
        return np.maximum(out, 0.3 * curl), rate

    def diffusivity(self, block):
        """That of the laminar and turbulent flow together; see :meth:`Transport.diffusivity`."""
        c = block.cells
        return {"nu_sa": (c.mu + c.rho * self._get_nu_sa(c)) / _SIGMA}

    def mu_turb(self, block):
        r"""Turbulent viscosity :math:`\rho \tilde\nu f_{v1}` at the cells of a block [kg/m/s]."""
        c = block.cells
        nu_sa = self._get_nu_sa(c)
        return (1 - c.fac_lam) * c.rho * nu_sa * _get_fv1(nu_sa * c.rho / c.mu)

    def source(self, block):
        """Production, destruction and the rest; see :meth:`Transport.source`."""
        c = block.cells
        rho, d, nu = c.rho, c.wdist, c.mu / c.rho
        nu_sa = self._get_nu_sa(c)
        S, dS = self._get_strain(block, nu_sa, nu, d)
        # The bound on r comes first where there is no vorticity
        r = nu_sa / np.maximum(S * (_KAPPA * d) ** 2, 0.1 * nu_sa + 1e-30)
        g = r + _CW2 * (r**6 - r)
        fw = g * ((1 + _CW3**6) / (g**6 + _CW3**6)) ** (1 / 6)
        # Relative change of f_w with r, and of r with the field
        steep = (r + _CW2 * (6 * r**6 - r)) / (g**6 / _CW3**6 + 1)
        steep *= (
            (1 - dS * nu_sa / np.maximum(S, 1e-30)) * (r < 9.99) / np.maximum(g, 1e-30)
        )
        make = rho * (1 - c.fac_lam) * _CB1 * S
        use = rho * _CW1 * fw * nu_sa / d**2
        grad = block.grad(block.fields["nu_sa"])
        # The last is as the diffusivity has the density in it
        rest = _CB2 * rho * (grad**2).sum(-1)
        rest -= (nu + nu_sa) * (grad * block.grad(block.rho)).sum(-1)
        turn = rho * (1 - c.fac_lam) * _CB1 * dS * nu_sa
        D = np.maximum((2 + steep) * use - make - turn, 0)
        return {"nu_sa": ((make - use) * nu_sa + rest / _SIGMA, D)}


def _get_fv1(x):
    return x**3 / (x**3 + _CV1**3)
