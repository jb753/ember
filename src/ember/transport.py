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
<ember.patch.InletPatch.set_field>`. Nothing crosses a wall, and at an outlet the field leaves
with the flow. Mixing planes are not covered yet.

**Accuracy.** The fields are carried upwind to first order along the lines of the mesh. So a
field that has settled does not go beyond the values that come in and what the source
makes, but a sharp edge is spread over some cells where the flow crosses those lines. On the
way there a field may go a little beyond, by up to a tenth of its range in the first steps,
so a function that needs one above zero should allow for that.
Diffusion is between neighbours along the lines of the mesh. That leaves out part of it where
the lines are not at right angles, and is right near a wall, where a field changes
mostly across it.

.. autosummary::

   Transport
"""

__all__ = ["Transport"]


class Transport:
    """Fields that the flow carries, and what is in the equation of each.

    Make a subclass with :attr:`names`, and either function that the equations need. With
    neither, the fields are only carried.
    """

    names = ()
    """Names of the fields to solve for. Each is to be set on every block, as the first
    guess, and on every inlet."""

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
