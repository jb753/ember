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
a value for the field there, and at an outlet the field leaves with the flow.

At a mixing plane the flow takes the mean over the pitch with it, by mass flow, into the next row,
where it is the same over the pitch. So a wake is mixed out there, and the flux of the field is the
same on both sides. :attr:`Transport.mix_weights` is for fields that are better weighted by another
one too. Where the flow is reversed at part of the span, the mean goes the other way, and where
only some of it over the pitch comes back, it has the mean too.

**Accuracy.** The fields are carried upwind to first order along the lines of the mesh. So a
field that has settled does not go beyond the values that come in and what the source
makes, but a sharp edge is spread over some cells where the flow crosses those lines. On the
way there a field may go a little beyond, by up to a tenth of its range in the first steps,
so a function that needs one above zero should allow for that.
Diffusion is between neighbours along the lines of the mesh. That leaves out part of it where
the lines are not at right angles, and is right near a wall, where a field changes
mostly across it.

**Turbulence.** :class:`SpalartAllmaras` and :class:`MenterSST` are turbulence models, which give
the flow its turbulent viscosity in place of the mixing length. A model of your own can do so
with :meth:`Transport.mu_turb`.

Any march of a coarser grid for the solver to start from has the mixing length, and the fields of
these models start from its turbulent viscosity. So the first guess set on the blocks is not used,
but by a march with no coarser grid. See :attr:`ImplicitSolver.mixing_length_start
<ember.implicit.ImplicitSolver.mixing_length_start>`, and :meth:`Transport.from_mu_turb` for a model
of your own.

**Settling.** The march stops when the mass flow, work and loss have settled, and the mass average
of each field at the exit. A field may still be changing then where little flow goes, as in
a separation. To march every step, set :attr:`~ember.implicit.ImplicitSolver.tol_settle` to 0.

.. autosummary::

   MenterSST
   SpalartAllmaras
   Transport
"""

import numpy as np

from ember import _cells, _visc, block_util, util

__all__ = ["MenterSST", "SpalartAllmaras", "Transport"]


def _yplus(block, wall_law):
    """y+ of the first nodes off each wall, by the wall function that the solver has."""
    transport = (block.mu_nd, block.kappa_nd, block.cp_nd)
    return _visc.yplus(block, transport, block_util._wall_law_code(wall_law))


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

    mix_weights = {}  # noqa: RUF012
    """Fields to weight the mean of another by at a mixing plane, as well as by mass flow, from the
    name of the one to that of its weight. That keeps the flux of their product."""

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

    def from_mu_turb(self, block, inlet):
        """First guess of the fields, at the nodes of a block that has a turbulent viscosity.

        With one, coarser grids that the solver starts on are marched with the mixing length,
        and not with this model. The guess is made on the last of them, and put onto the grid given.

        Parameters
        ----------
        block : Block
            With the flow and the :attr:`~ember.block.Block.mu_turb` of the mixing length.
        inlet : dict
            From each name to the mean of what the inlets have.

        Returns
        -------
        dict or None
            From name to values at the nodes. Any field left out keeps the first guess that
            was set. None if there is no such guess, as here.
        """
        del block, inlet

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

    def diffusivity(self, block):
        """That of the laminar and turbulent flow together; see :meth:`Transport.diffusivity`."""
        field = block.fields["nu_sa"]
        return {"nu_sa": _cells.spalart_visc(block, field, diffusivity=True)}

    def from_mu_turb(self, block, inlet):
        r"""The :math:`\tilde\nu` that gives the viscosity, and no less than comes in.

        See :meth:`Transport.from_mu_turb`.
        """
        nu = np.asarray(block.mu / block.rho, "f8")
        ratio = np.asarray(block.mu_turb / block.mu, "f8")
        # Newton's method for x^4 = ratio (x^3 + cv1^3), down from a bound on the root
        least = ratio * 7.1**3
        x = ratio + least**0.25
        for _ in range(8):
            slope = (4 * x - 3 * ratio) * x**2
            x -= (x**3 * (x - ratio) - least) / np.where(slope > 0, slope, 1)
        return {"nu_sa": np.maximum(x * nu, inlet["nu_sa"])}

    def mu_turb(self, block):
        r"""That of the model, :math:`\rho \tilde\nu f_{v1}`, but in cells on walls.

        See :meth:`Transport.mu_turb`.
        """
        mu_turb = _cells.spalart_visc(block, block.fields["nu_sa"])
        _cells.wall_visc(block, _yplus(block, self.wall_law), mu_turb)
        return mu_turb

    def source(self, block):
        """Production, destruction and the rest; see :meth:`Transport.source`."""
        yplus = _yplus(block, self.wall_law)
        return {"nu_sa": _cells.spalart(block, block.fields["nu_sa"], yplus)}


class MenterSST(Transport):
    r"""The k-omega turbulence model of Menter with shear stress transport.

    It is that of 2003, which is SST-2003m in the `Turbulence Modeling Resource
    <https://tmbwg.github.io/turbmodels/sst.html#sst-2003>`_, with the constants and functions
    there. The turbulent kinetic energy is not in the pressure or the energy of the flow.

    The fields are ``tke``, the turbulent kinetic energy :math:`k` [m\ :sup:`2`/s\ :sup:`2`], and
    ``omega_inv``, which is :math:`\tau = 1/\omega` [s]. In place of the equation of
    :math:`\omega`, the model has the same one for :math:`\tau`,

    .. math::
        \rho \frac{D \tau}{D t} = \beta \rho - \frac{\gamma P}{\nu_t} \tau^2
        + \nabla \cdot \left( (\mu + \sigma_\omega \mu_t) \nabla \tau \right)
        - 8 (\mu + \sigma_\omega \mu_t) |\nabla \sqrt\tau|^2
        + 2 (1 - F_1) \rho \sigma_{\omega 2} \tau \nabla k \cdot \nabla \tau

    as :math:`\omega` is without limit at a wall, where :math:`\tau` is zero.

    What an inlet has follows from the intensity of its turbulence, over the velocity
    :math:`V`, and its ratio of viscosities :math:`\mu_t/\mu`. They will do for a first guess too::

        tke = 1.5 * (0.01 * V) ** 2  # For an intensity of 1%
        omega_inv = 10 * nu / tke  # For a ratio of 10, with nu the kinematic viscosity
        for block in grid:
            block.set_field("tke", tke)
            block.set_field("omega_inv", omega_inv)
            for patch in block.patches.inlet:
                patch.set_field("tke", tke)
                patch.set_field("omega_inv", omega_inv)
            for patch in block.patches.outlet:
                patch.set_backflow_Po_To(P, To)  # P is the static pressure there

        solver = ImplicitSolver(n_step=1000, transport=MenterSST(), wall_law="sst")
        solver.run(grid)

    For the backflow state, see :class:`SpalartAllmaras`.

    The wall function has to be ``"sst"``, the profile that the model has itself near a wall. With
    that of :class:`SpalartAllmaras` the friction is up to 5% lower where :math:`y^+` is from 10 to 30.
    In cells on a wall, :math:`k` and :math:`\omega` are those of the same profile at the first node
    off the wall, and the turbulent viscosity is that by which their stress is that on the wall.

    Keep to the :attr:`~ember.implicit.ImplicitSolver.cfl` of 1000 that is the default. With a
    much higher one :math:`k` may never settle at the edge of a boundary layer, and the friction is
    then a few percent low.

    At a mixing plane :math:`\tau` is weighted by :math:`k`, so that the mean of :math:`k / \omega` is
    the same on both sides. By mass flow alone it would be mostly that of the stream between the
    wakes, where there is little turbulence, and too much viscosity would enter the next row, by up
    to a third in a turbine.
    The energy of the wakes that are mixed out there is not put into :math:`k`.

    The distance from a wall is :attr:`~ember.block.Block.wdist`, which should have no limit.
    Nothing is produced where :attr:`~ember.block.Block.fac_lam` is one.
    """

    names = ("tke", "omega_inv")
    at_wall = {"omega_inv": 0.0}  # noqa: RUF012
    mix_weights = {"omega_inv": "tke"}  # noqa: RUF012
    wall_law = "sst"

    def _terms(self, block, *names):
        fields = [block.fields[name] for name in self.names]
        return _cells.sst(block, fields, _yplus(block, self.wall_law), names)

    def diffusivity(self, block):
        """Those of the laminar and turbulent flow together; see :meth:`Transport.diffusivity`."""
        tke, omega_inv = self._terms(block, "diff_k", "diff_t")
        return {"tke": tke, "omega_inv": omega_inv}

    def from_mu_turb(self, block, inlet):
        r"""Fields that give the viscosity, and no less of either it or :math:`k` than comes in.

        The energy is that by which the stress is :math:`\rho a_1 k`, as in a boundary layer.
        See :meth:`Transport.from_mu_turb`.
        """
        nu_turb = np.asarray(block.mu_turb / block.rho)
        strain_rate = util.cell_to_node(block.strain_rate)
        tke = np.maximum(nu_turb * strain_rate / 0.31, inlet["tke"])
        nu_turb = np.maximum(nu_turb, inlet["tke"] * inlet["omega_inv"])
        return {"tke": tke, "omega_inv": nu_turb / tke}

    def mu_turb(self, block):
        r"""That of the model, :math:`\rho a_1 k / \max(a_1 \omega, S F_2)`, but in cells on walls.

        See :meth:`Transport.mu_turb`.
        """
        (mu_turb,) = self._terms(block, "mu_turb")
        _cells.wall_visc(block, _yplus(block, self.wall_law), mu_turb)
        return mu_turb

    def source(self, block):
        """Production, destruction and the rest; see :meth:`Transport.source`."""
        names = ("source_k", "sink_k", "source_t", "sink_t")
        source_k, sink_k, source_t, sink_t = self._terms(block, *names)
        return {"tke": (source_k, sink_k), "omega_inv": (source_t, sink_t)}
