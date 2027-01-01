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

The flow does not depend on the fields, but for a :meth:`Transport.mu_turb` that does.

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

**Turbulence.** :class:`SpalartAllmaras` is the model of that name, which then gives the flow
its turbulent viscosity in place of the mixing length. A model of your own can do so with
:meth:`Transport.mu_turb`.

.. autosummary::

   SpalartAllmaras
   Transport
"""

from ember import _cells, _visc, block_util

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

    wall_law = None
    """The :attr:`ImplicitSolver.wall_law <ember.implicit.ImplicitSolver.wall_law>` that the
    equations go with, or None for any. A solver with another one raises an error."""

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

    def mu_turb(self, block):
        """Turbulent viscosity that the flow is to have, at the cells of a block.

        Parameters
        ----------
        block : Block

        Returns
        -------
        Array or None
            In kg/m/s, or None for that of the mixing length.
        """
        del block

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
    walls. An inlet with turbulent flow has three to five times :math:`\nu`, which will do for a first
    guess too::

        for block in grid:
            nu = block.mu / block.rho
            block.set_field("nu_sa", 3 * nu)
            for patch in block.patches.inlet:
                patch.set_field("nu_sa", 3 * nu.mean())
            for patch in block.patches.outlet:
                patch.set_backflow_Po_To(P, To)  # P is the static pressure there

        solver = ImplicitSolver(n_step=1000, transport=SpalartAllmaras(), wall_law="spalart")
        solver.run(grid)

    The backflow state is for flow that turns back at an outlet, as it can near a wall in the first steps.
    What comes in there depends on what is downstream, so the state is yours to choose. Fluid
    at rest has the static pressure of the exit as its stagnation pressure. With that of the
    main stream it is driven in as fast as the main stream goes out, and the march may fail.

    :math:`\tilde S` is the vorticity of the absolute velocity and a correction that makes it
    :math:`u_\tau/\kappa d` in the inner part of a boundary layer, down to the wall. In cells on a
    wall it is set to that, with the friction velocity of the wall function: the flow slips on
    wall nodes, and so its velocity does not give the gradient there. For the same reason, these
    cells have the turbulent viscosity by which their stress is that on the wall.

    The wall function has to be ``"spalart"``, which is the profile that the model has itself near
    a wall. With another one the friction is about 5% too low.

    :math:`d` is :attr:`~ember.block.Block.wdist`. It should have no limit, which
    :meth:`Grid.calculate_wdist <ember.grid.Grid.calculate_wdist>` can put on it for a mixing length.
    Nothing is produced where :attr:`~ember.block.Block.fac_lam` is one.
    """

    names = ("nu_sa",)
    at_wall = {"nu_sa": 0.0}  # noqa: RUF012
    wall_law = "spalart"

    def _yplus(self, block):
        transport = (block.mu_nd, block.kappa_nd, block.cp_nd)
        return _visc.yplus(block, transport, block_util._wall_law_code(self.wall_law))

    def diffusivity(self, block):
        """That of the laminar and turbulent flow together; see :meth:`Transport.diffusivity`."""
        field = block.fields["nu_sa"]
        return {"nu_sa": _cells.spalart_visc(block, field, diffusivity=True)}

    def mu_turb(self, block):
        r"""That of the model, :math:`\rho \tilde\nu f_{v1}`, but in cells on walls.

        See :meth:`Transport.mu_turb`.
        """
        mu_turb = _cells.spalart_visc(block, block.fields["nu_sa"])
        _cells.spalart_wall(block, self._yplus(block), mu_turb)
        return mu_turb

    def source(self, block):
        """Production, destruction and the rest; see :meth:`Transport.source`."""
        return {
            "nu_sa": _cells.spalart(block, block.fields["nu_sa"], self._yplus(block))
        }
