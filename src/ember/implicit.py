r"""Implicit solver for a structured multi-block grid.

:class:`ImplicitSolver` marches a :class:`~ember.grid.Grid` in place to a steady
solution, as :class:`~ember.solver.Solver` does, and to the same equations: the
fluxes, viscous terms, smoothing and boundary conditions are those of that solver.
What differs is the step. The change of the flow at every node is found together,
from linear equations that hold how the residual at each node depends on the flow
round it, so the CFL number can be of order 1000 and a solution takes some hundreds of
steps and not thousands::

    hist = ImplicitSolver(n_step=1000).run(grid)

Each step solves

.. math::
    \left(\frac{1}{\mathit{CFL} \, \Delta t} - \frac{\partial R}{\partial U}\right)
    \Delta U = R(U)

by one multigrid cycle of Gauss-Seidel sweeps. The matrix on the left is upwind to
first order, with the flux of each wave at its own speed, and only an approximation to
the derivative of :math:`R`. The converged flow has :math:`R = 0` and does not depend
on it.

Once a march is under way each step sweeps the grid one way only, forwards and backwards
in turn, which saves a third of the time of the solve. The first
:attr:`n_step_both <ImplicitSolver.n_step_both>` steps from a guess sweep both ways, and
so do all of those on a coarser grid, as a flow that is still finding itself can diverge
otherwise.

Three costs are spread over steps. The matrix is built every :attr:`n_step_matrix
<ImplicitSolver.n_step_matrix>` steps, viscous terms are updated every
:attr:`n_step_visc <ImplicitSolver.n_step_visc>`, and the mean flow that the inlet,
outlet and mixing conditions are linear about every
:attr:`n_step_ref <ImplicitSolver.n_step_ref>`.

**Start.** A first march begins on a grid of half the nodes each way, at an eighth of the
cost of a step, and its flow is interpolated onto the grid given. Most of the slow
settling is then done where it is cheap. :attr:`~ImplicitSolver.n_levels` is the number
of times to halve, as in :meth:`ember.solver.Solver.run_full_mgrid`, and
:meth:`~ImplicitSolver.restart` sets it to none.

A coarse grid is marched until it has settled, by a looser test than the grid given, or
for 1000 steps. The means of two chunks in a row are each to be within the tolerance of
that of the chunk before. One that is stopped sooner hands on the swing that it was in.
With no test, :attr:`~ImplicitSolver.tol_settle` of 0, it is marched 200 steps. Each part
of a block between patches keeps at least 4 cells.

**Real gases.** The pressure derivatives and viscosity in the matrix are those of the
fluid at each node, so any :class:`~ember.fluid.Fluid` will do. A
:class:`~ember.fluid.RealFluid` means nothing outside the box it was fitted over, and a
march from a crude guess can leave that in its first steps, where a perfect gas would
recover. If so, start with a lower :attr:`~ImplicitSolver.cfl_start`, such as 1, or widen
the box.

**Throttle.** An outlet with a target mass flow answers an error in proportion at each
step, as in :meth:`ember.patch.OutletPatch.set_throttle`, but there is no integral of the
error and ``Ki`` is not used. Every 25 steps the pressure is moved to where the mass flow
should be on target. That uses the change in mass flow that the last move made or, at
first, an estimate from the dynamic head at the exit. The pressure found on half the
grid is where the full one begins, and a flow off its target is not settled.

**Transport.** With :attr:`~ImplicitSolver.transport`, fields that the flow carries are
solved for too; see :mod:`ember.transport`. Each time that the viscous terms are updated, and
so the turbulent viscosity, each field takes a step of its own, from linear equations on the
same nodes, by two cycles of both sweeps and the same multigrid.
They start on the coarser grid as the flow does, but for those of a turbulence model, for
which see :attr:`~ImplicitSolver.mixing_length_start`. The march goes on until they have
settled at the exit as well: the mass average of each over the outlets is held to
:attr:`~ImplicitSolver.tol_settle` of its root mean square there.

**End.** The march of the grid given stops when it has settled, or after
:attr:`~ImplicitSolver.n_step` steps. It has settled when the mass flow, the work and
the entropy rise of each row have a small enough slope: their means over the last 50
steps are within a tolerance of those of 100 steps before. That is tested every 25 steps,
or as :attr:`n_step_settle <ImplicitSolver.n_step_settle>` has it. A slow drift shows over
that many steps, and so does a swing, unless its period is near 100. The flow returned is
that of the last step, not a mean.

At a large CFL number a slow swing in the flow can be left, which each step barely
damps. Selective frequency damping, which is off by default, takes it out: once the start
is over, the flow is drawn to its running mean, by more as the changes get smaller. A
settled flow is its own mean and is not altered. But a slow drift is slowed further, so
use it only for a flow that swings. See :attr:`gain_filt <ImplicitSolver.gain_filt>`.

Limits
------

* Blocks of at least 5 nodes each way, and joins that match node for node.
  Non-matching and cooling patches are refused.
* Compiled code for x86-64 processors with AVX2 on Linux and Windows, for 64-bit ARM
  ones on macOS and Linux, and for web browsers with Pyodide. Elsewhere :meth:`~ImplicitSolver.run` raises an error.

Threads are set by ``OMP_NUM_THREADS``, and memory is about 2.4 GB per million nodes.

.. autosummary::

   ImplicitSolver
"""

import logging
from dataclasses import dataclass, replace

import numpy as np

import ember.average
import ember.block_util
from ember import _implicit
from ember.convergence_history import ConvergenceHistory
from ember.grid import DivergenceError, _limit_wdist
from ember.patch import CoolingPatch, NonMatchPatch
from ember.solver import BaseSolver, _apply_bcond_relaxation, _validate_throttle
from ember.transport import Transport

__all__ = ["ImplicitSolver"]

logger = logging.getLogger(__name__)

_N_START = 5  # Steps at the start with nothing held from the step before
_N_RAMP_MATRIX = 4  # Steps between matrices while the CFL number rises
_FIRST_MATRICES = (0, 5, 20)  # And without a rise, before the regular ones
_MIN_NODES = 5  # Fewest across a block that the smoothing can take
_N_SAMPLE = 5  # Steps between the monitors averaged
_N_COARSE = 1000  # Most steps on each coarse grid, which stops when it has settled
_N_COARSE_UNTESTED = 200  # And all of them with no test for that
_MULT_COARSE = _MIN_NODES - 1  # Cells in each segment of a coarse grid go by this
# To tell if a grid has settled: chunks to average, chunks from one mean to the other,
# and times in a row that they are to agree
_SETTLE = (2, 4, 1)
_SETTLE_COARSE = (1, 1, 2)
_LIMIT_PITCH = 0.1  # Cap on the wall distance for the mixing length on coarse grids
_N_ADJUST = 10  # Steps between calls to alter the boundary conditions
_N_THROTTLE = 25  # Steps between corrections, in which mass flow answers the last
_N_THROTTLE_MEAN = 5  # And at the end of them to average over
_N_THROTTLE_WAIT = 50  # Steps before the first, for the start to work its way out
_FAC_SLOPE = (0.3, 10.0)  # Limits on a measured slope of the throttle, of the estimate
_FAC_TOL_FLOW = 0.2  # Tighter one for mass flow and work than for entropy


@dataclass(frozen=True)
class ImplicitSolver(BaseSolver):
    """Configuration and driver of the implicit march.

    The defaults have been tried on turbine and compressor stages and passages of up
    to a million nodes. The CFL number, not the number of steps, is what to lower for
    a case that diverges, or see :meth:`soft`.
    """

    n_step: int
    """Most steps to march the grid given. It stops sooner if the flow has settled."""

    tol_settle: float = 0.005
    """Relative change in the entropy rise of a row, over 100 steps by default, that
    counts as settled; 0 to march every step. Mass flow and work are held to a fifth of
    it. On coarser grids the change is from one chunk of :attr:`n_step_settle` steps to
    the next."""

    n_step_settle: int = 25
    """Steps in each chunk between tests of whether the flow has settled, a multiple of
    5. The mean of the last two chunks is compared with that of the two that ended four
    chunks before, so a march is of at least six. Coarser grids go by it too, and compare
    each chunk with the one before."""

    n_levels: int = 1
    """Times to halve the grid for a first march to start from; 0 for none."""

    n_step_log: int = 10
    """Steps between records in the convergence history."""

    cfl: float = 1000.0
    """CFL number, once risen."""

    cfl_start: float = 10.0
    """CFL number of the first step, which rises to :attr:`cfl` in equal ratios. A real gas
    with a narrow fit may need less, such as 1."""

    n_step_ramp: int = 40
    """Steps over which the CFL number rises, for a poor first guess; 0 for none. Only on
    the coarsest grid, if there are any."""

    n_step_both: int = 50
    """Steps at the start that sweep the grid both ways, for a poor first guess; after
    them each sweeps one way, in turn. Coarser grids always sweep both ways, and the
    grid given never does after one."""

    sf4: float = 0.005
    """Fourth-order smoothing factor. As :attr:`ember.solver.Solver.sf4`."""

    sf2: float = 1.0
    """Second-order smoothing factor, where the shock sensor asks for it. As
    :attr:`ember.solver.Solver.sf2` with adaptive smoothing."""

    inviscid: bool = False
    """Skip viscous terms."""

    wall_law: str = "fit"
    """Wall function. As :attr:`ember.solver.Solver.wall_law`. Has to be that of
    :attr:`transport`, if it asks for one."""

    dampin: float = 25.0
    """Limit on changes far above the mean; 0 for none. As
    :attr:`ember.solver.Solver.dampin`."""

    gain_filt: float = 0.0
    """Damping of slow swings; 0 for none, and 0.0125 is a good value for a flow that has
    them. It slows the last of the settling of one that only drifts.

    The part of the way to its running mean that the flow is moved each step, for each
    tenfold fall in the change per step since the damping began, up to
    :attr:`gain_filt_max`."""

    gain_filt_max: float = 0.05
    """Most that the damping rises to."""

    n_step_filt: int = 30
    """Steps over which the running mean follows the flow."""

    transport: Transport | None = None
    """Fields to solve for along with the flow, if any."""

    mixing_length_start: bool = True
    """March coarser grids with the mixing length in place of a turbulence model in
    :attr:`transport`, and start the fields of the model from its viscosity, and not from
    what the blocks have. The model may fail from a poor first guess, where the mixing
    length needs none. On those grids the wall distance is no more than 10% of the pitch.
    It is for models with a :meth:`~ember.transport.Transport.from_mu_turb`."""

    n_step_matrix: int = 40
    """Steps between builds of the matrix."""

    n_step_visc: int = 3
    """Steps between updates of the viscous terms. Above 4 it can diverge."""

    n_step_ref: int = 8
    """Steps between updates of the mean flow that the inlet, outlet and mixing
    conditions are linear about. The conditions themselves advance every step."""

    rf_inlet: float | None = 0.3
    """As :attr:`ember.solver.Solver.rf_inlet`, but larger, as steps are fewer."""

    rf_outlet: float | None = 0.3
    """As :attr:`ember.solver.Solver.rf_outlet`."""

    rf_mix: float | None = 0.1
    """The part of the change that would balance the fluxes across a mixing plane that
    each side makes in a step. There is no ``rf_exchange`` as in
    :class:`~ember.solver.Solver`: two relaxations in series can ring."""

    def __post_init__(self):
        """Reject settings that the march cannot honour."""
        ember.block_util._wall_law_code(self.wall_law)
        for name in ("n_step_log", "n_step_filt", "n_step_matrix"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}.")
        for name in ("n_step_visc", "n_step_ref"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}.")
        for name in (
            "n_levels",
            "tol_settle",
            "n_step_ramp",
            "n_step_both",
            "gain_filt",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}.")
        if self.n_step_settle < 1 or self.n_step_settle % _N_SAMPLE:
            raise ValueError(
                f"n_step_settle must be a positive multiple of {_N_SAMPLE}, "
                f"got {self.n_step_settle}."
            )
        if not isinstance(self.transport, Transport | None):
            raise TypeError(
                f"transport must be an instance of Transport, got {self.transport!r}."
            )
        needs = None if self.transport is None else self.transport.wall_law
        if needs is not None and self.wall_law != needs:
            raise ValueError(
                f"{type(self.transport).__name__} needs wall_law={needs!r}, which has the "
                f"velocity profile of its own near a wall, got {self.wall_law!r}."
            )
        for name in ("cfl", "cfl_start"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")

    def _get_cfl(self, i_step):
        """The CFL number of a step, and whether it is to have a new matrix."""
        n = self.n_step_ramp
        if n and i_step <= n:
            cfl = self.cfl_start * (self.cfl / self.cfl_start) ** (i_step / n)
            return cfl, i_step % _N_RAMP_MATRIX == 0 or i_step == n
        new = i_step in _FIRST_MATRICES or i_step % self.n_step_matrix == 0
        return self.cfl, new

    def _has_mixing_length_start(self, grid):
        """Whether coarser grids are marched with the mixing length, for the model to start from."""
        return bool(
            self.mixing_length_start
            and not self.inviscid
            and self.transport is not None
            and type(self.transport).from_mu_turb is not Transport.from_mu_turb
            and grid.patches.inlet
        )

    def _run_level(self, grid, adjust=None, coarse=False):
        """March one grid until it settles; return the history."""
        _apply_bcond_relaxation(grid, self)
        history = ConvergenceHistory.from_grid(-(-self.n_step // self.n_step_log), grid)
        march = _March(grid, self)
        settling = _Settling(grid, self.tol_settle, coarse)
        stations = grid.row_station_bid_pid
        throttle = _Throttle(grid, _FAC_TOL_FLOW * self.tol_settle)
        adjusted = True

        for i_step in range(self.n_step):
            march.update_bconds(i_step)
            cfl, new_matrix = self._get_cfl(i_step)
            try:
                # Not while the CFL number rises, as that is from a guess
                if adjust and i_step >= self.n_step_ramp and i_step % _N_ADJUST == 0:
                    grid.check_nan()
                    adjusted = adjust(grid)
                march.update_residual(i_step, new_matrix)
            except DivergenceError as err:
                logger.error("Solver diverged at step %d: %s", i_step, err)
                history.diverged = True
                break

            sample = (i_step + 1) % _N_SAMPLE == 0
            log = i_step % self.n_step_log == 0
            if sample or log:
                conv = grid.get_convergence(residual=log, stations=stations)
            if log:
                history.record_convergence(i_step, conv)
                logger.info("%s", history.format_message(n_step=self.n_step))
            try:
                march.step(i_step, cfl, new_matrix)
            except DivergenceError as err:
                logger.error("Solver diverged at step %d: %s", i_step, err)
                history.diverged = True
                break

            if sample:
                names = self.transport.names if self.transport else ()
                settling.add(conv, *_at_exit(grid, names))
            throttle.step(i_step)
            if (i_step + 1) % self.n_step_settle == 0:
                on_target = throttle.on_target() and adjusted
                if settling.end_chunk() and on_target:
                    logger.info("Settled after %d steps", i_step + 1)
                    break
        else:
            if self.tol_settle:
                logger.info("Not settled after %d steps", self.n_step)

        if not history.diverged:
            grid.update_cached_conserved()
        if self.n_step and not self.inviscid:
            for block in grid:
                block._store_mu_turb()
        return history.trim()

    def restart(self):
        """Return a copy to go on from a solution.

        It has no coarser grids, no rise in CFL number and no steps that sweep both ways.
        A turbulence model goes on from its own fields, and so would it with coarser grids.
        """
        return replace(
            self,
            n_levels=0,
            n_step_ramp=0,
            n_step_both=0,
            mixing_length_start=False,
        )

    def run(self, grid, workdir=None, adjust=None):
        """March `grid` in place until it settles; return the history.

        The history is as :meth:`ember.solver.Solver.run` returns it, of the steps
        logged on `grid` itself. It is marked as diverged if the march stopped on a flow
        that is not valid, which is left in the grid. If that was on a coarser grid, the
        history is of that one, and `grid` is as it was given. `workdir` is ignored.

        `adjust` is a function to alter the boundary conditions from the flow, such as
        an inlet profile that follows the one at the exit. It is called with the grid
        every 10 steps, on coarser grids as well, and first when the flow of a coarser
        one has just been put onto a finer. It is to return whether it has nothing
        left to alter, without which the flow is not settled.
        """
        del workdir
        _validate(grid)
        names = ()
        if self.transport is not None:
            _validate_transport(grid, self.transport)
            names = self.transport.names
        chain = [grid]
        for _ in range(self.n_levels):
            chain.append(chain[-1].resample(0.5, mult=_MULT_COARSE))

        n_coarse = _N_COARSE if self.tol_settle else _N_COARSE_UNTESTED
        start = replace(self, n_step=n_coarse, n_step_both=n_coarse)
        mixing_length = self._has_mixing_length_start(grid)
        if mixing_length:
            start, names = replace(start, transport=None), ()
        coarser = None
        while chain:
            level = chain.pop()
            if mixing_length and chain:
                _limit_wdist(level, _LIMIT_PITCH)
            if coarser is not None:
                if mixing_length and not chain:
                    names = _guess_fields(coarser, self.transport)
                level.interp_from_grid(coarser, fields=names)
                _carry_throttle(coarser, level)
            if self.n_levels:
                logger.info("Marching shape(s) %s", [block.shape for block in level])
            conf = start if chain else self
            if coarser is not None:
                conf = replace(conf, n_step_ramp=0)
                if not chain:
                    conf = replace(conf, n_step_both=0)
            history = conf._run_level(level, adjust, coarse=bool(chain))
            if history.diverged:
                break
            coarser = level
        return history

    def soft(self, n_step=None):
        """Return a copy detuned for a robust start; see :meth:`ember.solver.BaseSolver.soft`.

        Its CFL number rises to 50 only, over twice as many steps. It marches every step
        asked for, on the grid given only. The default march has a gentle start of its
        own, so few cases should need this.

        Parameters
        ----------
        n_step : int, optional
            Length of the soft march. Defaults to this solver's own.

        Returns
        -------
        ImplicitSolver
            A new robust configuration.
        """
        n_step = self.n_step if n_step is None else n_step
        return replace(
            self,
            n_step=n_step,
            n_step_both=n_step,
            cfl=50.0,
            cfl_start=2.0,
            n_step_ramp=80,
            sf4=0.01,
            dampin=10.0,
            tol_settle=0.0,
            n_levels=0,
            n_step_visc=1,
            n_step_matrix=10,
        )


class _March:
    """What one march of a grid holds from step to step."""

    def __init__(self, grid, conf):
        self.grid, self.conf = grid, conf
        self.equations = _implicit.Equations(
            grid,
            inviscid=conf.inviscid,
            sf4=conf.sf4,
            sf2=conf.sf2,
            dampin=conf.dampin,
        )
        self.transport = None
        if conf.transport is not None and conf.transport.names:
            self.transport = _implicit.TransportEquations(
                grid, self.equations, conf.transport
            )
        # The viscous force that the polar source is added to, for steps that hold it
        self.force = [np.empty(b.vol_nd.shape, "f4", order="F") for b in grid]
        # Running mean of the flow, and size of the change, smoothed and at first
        self.start_filt = max(conf.n_step_ramp, 40)
        self.mean = [np.empty_like(b.conserved_nd) for b in grid if conf.gain_filt]
        self.change = self.change_start = None

    def _damp(self, i_step, size):
        """Selective frequency damping by step, not by time as the swing is by step.

        `size` is the norm of the change of the flow in the step.
        """
        conf = self.conf
        if self.change is None:
            self.change = size
        self.change += 0.1 * (size - self.change)
        if i_step + 1 == self.start_filt:
            self.change_start = self.change
            for block, mean in zip(self.grid, self.mean):
                mean[...] = block.conserved_nd
        elif i_step + 1 > self.start_filt and self.change > 0:
            fall = np.log10(self.change_start / self.change)
            gain = float(np.clip(conf.gain_filt * fall, 0.0, conf.gain_filt_max))
            self.equations.damp(gain, 1 / conf.n_step_filt, self.mean)

    def _is_visc_step(self, i_step):
        return i_step < _N_START or i_step % self.conf.n_step_visc == 0

    def step(self, i_step, cfl, new_matrix):
        """Solve for the change of the flow, and make it."""
        if new_matrix:
            self.equations.update_matrix(cfl)
        one_way = ("forward", "backward")[i_step % 2]
        both = i_step < self.conf.n_step_both
        size = self.equations.solve("both" if both else one_way)
        self.equations.add()
        if self.conf.gain_filt:
            self._damp(i_step, size)
        # The turbulent viscosity only changes with the viscous terms
        if self.transport and (new_matrix or self._is_visc_step(i_step)):
            self.transport.step(cfl, new_matrix)

    def update_bconds(self, i_step):
        """As :meth:`ember.grid.Grid.update_bconds`, but for the mean flow held."""
        self.grid.update_cached_conserved()
        fresh = i_step < _N_START or i_step % self.conf.n_step_ref == 0
        self.grid.connectivity.mixing.exchange_step(fresh)
        for block in self.grid:
            patches, outlets = block.patches, block.patches.outlet
            for patch in (*patches.inlet, *patches.mixing, *outlets):
                if fresh:
                    patch.update_soln()
                if patch in outlets:
                    patch.update_target(0.0)  # Its integral is _Throttle's to replace
                patch.advance()
        self.grid.apply_bconds(advanced=True)

    def update_residual(self, i_step, new_matrix):
        """The residual, with the viscous terms of up to a few steps ago.

        Raises :class:`~ember.grid.DivergenceError` if the flow is not valid.
        """
        grid, conf = self.grid, self.conf
        if new_matrix:
            grid.check_nan()  # Before the time step, which needs a speed of sound
        if self._is_visc_step(i_step):
            grid.update_sources(conf.inviscid, conf.wall_law, conf.transport)
            for block, force in zip(grid, self.force):
                force[:] = block.F_body_nd[..., 2]
        else:
            for block, force in zip(grid, self.force):
                source = block.F_body_nd
                source.flags.writeable = True
                source[..., 2] = force
                source.flags.writeable = False
        if new_matrix:
            grid.update_timestep(rf=1.0, add_sources=True)
            self.equations.update_timestep()
        else:
            grid.add_polar_source()
        grid.update_residual(sf=0.0)
        if not self.equations.update_rhs():
            grid.check_nan()  # To say where


class _Throttle:
    """The exit pressure that gives a target mass flow.

    The patch itself answers an error in proportion, at every step. That leaves a
    pressure to hold, which is moved every few steps to where the mass flow should be
    on target, from the slope that the last such move showed. The slope is not taken
    over longer, or from a small move, as the flow drifts too.
    """

    def __init__(self, grid, tol):
        self.tol = tol
        patches = [p for p in grid.patches.outlet if p.mdot_target is not None]
        self.patch = patches[0] if patches else None
        self.errors = []
        self.samples = []
        self.last = None
        self.fac_slope = 1.0

    def _estimate_slope(self):
        """Change in pressure with relative mass flow, at a fixed area downstream."""
        exit_ = self.patch.block_view
        return -float(np.mean(exit_.rho * exit_.V**2))

    def _correct(self):
        """Measure the slope, and move the pressure to hold."""
        error, dP = np.mean(self.samples, axis=0, dtype="f8")
        guess = self._estimate_slope()
        if self.last is not None:
            d_error, d_dP = error - self.last[0], dP - self.last[1]
            if abs(d_dP) > 2 * self.tol * abs(self.fac_slope * guess):
                fac = d_dP / d_error / guess if d_error else np.inf
                # The wrong way round is a flow that hardly answers, or drifts
                fac = np.clip(fac if fac > 0 else np.inf, *_FAC_SLOPE)
                self.fac_slope = float(np.sqrt(self.fac_slope * fac))
        self.last = error, dP
        held = dP - self.fac_slope * guess * error
        self.patch.hold_throttle(held)
        logger.debug(
            "Throttle: error %+.2f%%, slope %.2f of estimate, now holds %+.0f Pa",
            100 * error,
            self.fac_slope,
            held,
        )

    def on_target(self):
        """Close a chunk; true if its mean mass flow is the target."""
        errors, self.errors = self.errors, []
        return self.patch is None or bool(abs(np.mean(errors)) < self.tol)

    def step(self, i_step):
        """Take in the mass flow of a step."""
        if self.patch is None:
            return
        stats = self.patch.get_throttle_stats()
        error = stats["mdot_throttle"] / stats["mdot_target"] - 1.0
        self.errors.append(error)
        if i_step % _N_THROTTLE >= _N_THROTTLE - _N_THROTTLE_MEAN:
            self.samples.append((error, stats["dP_throttle"]))
        if (i_step + 1) % _N_THROTTLE == 0:
            if i_step + 1 >= _N_THROTTLE_WAIT:
                self._correct()
            self.samples.clear()


class _Settling:
    """Whether the means of the monitors have stopped changing."""

    def __init__(self, grid, tol, coarse=False):
        self.tol = tol
        self.n_mean, self.n_apart, self.n_times = _SETTLE_COARSE if coarse else _SETTLE
        # With nothing turning the work is nought, and has no relative change
        self.turns = any(np.any(block.Omega) for block in grid)
        self.samples = []
        self.chunks = []  # The mean of each
        self.scale = ()
        self.n_quiet = 0

    def add(self, conv, fields=(), scale=()):
        """Take in the monitors of one step, and the mean of any fields with their scales."""
        rise = conv.s[1::2] - conv.s[::2]
        work = [conv.ho[-1] - conv.ho[0]] if self.turns else []
        self.scale = scale
        self.samples.append(np.concatenate(([np.mean(conv.mdot)], work, rise, fields)))

    def end_chunk(self):
        """Close a chunk; true if the flow has settled."""
        self.chunks.append(np.mean(self.samples, axis=0, dtype="f8"))
        self.samples.clear()
        used = self.chunks[-(self.n_apart + self.n_mean) :]
        if len(used) < self.n_apart + self.n_mean:
            return False
        was = np.mean(used[: self.n_mean], axis=0)
        now = np.mean(used[-self.n_mean :], axis=0)
        tol = np.full(now.size, self.tol, dtype=float)
        tol[: 1 + self.turns] *= _FAC_TOL_FLOW
        size = np.abs(was)
        if len(self.scale):
            # A field may have a mean of zero, or be zero throughout
            size[-len(self.scale) :] = np.add(self.scale, 1e-30)
        quiet = (np.abs(now - was) < tol * size).all()
        self.n_quiet = self.n_quiet + 1 if quiet else 0
        return self.n_quiet >= self.n_times


def _at_exit(grid, names):
    """Mass averages of fields over all the outlets, and their root mean squares."""
    if not names:
        return (), ()
    flow, total, square = 0.0, 0.0, 0.0
    for patch in grid.patches.outlet:
        cut = patch.block_view.squeeze()
        dm = ember.average._face_mass_flow(cut).ravel() * patch.block.Nb
        fields = np.stack([cut.fields[name] for name in names], axis=-1)
        fields = ember.average._node_to_face(fields, cut).reshape(-1, len(names))
        flow += np.sum(dm)
        total += dm @ fields
        square += np.abs(dm) @ fields**2
    return total / flow, np.sqrt(square / np.abs(flow))


def _guess_fields(grid, transport):
    """Set the fields of a model from the viscosity of the mixing length; return their names."""
    inlet = {
        name: float(np.mean([p.fields[name].mean() for p in grid.patches.inlet]))
        for name in transport.names
    }
    for block in grid:
        guess = transport.from_mu_turb(block, inlet) or {}
        _implicit._by_name(guess, transport.names, "from_mu_turb")
        for name, value in guess.items():
            block.set_field(name, value)
    return tuple(guess)


def _carry_throttle(coarse, fine):
    """Begin a grid from the exit pressure that was found on a coarser one."""
    for from_, to in zip(coarse.patches.outlet, fine.patches.outlet):
        if from_.mdot_target is not None:
            to.hold_throttle(from_.get_throttle_stats()["dP_I"])


def _validate(grid):
    """Refuse what the implicit equations do not cover."""
    if not _implicit.available():
        raise NotImplementedError(
            "ImplicitSolver needs compiled code that is not built for this machine. "
            "Use ember.solver.Solver."
        )
    _validate_throttle(grid)
    for i, block in enumerate(grid):
        for patch in block.patches:
            if isinstance(patch, (CoolingPatch, NonMatchPatch)):
                raise NotImplementedError(
                    f"ImplicitSolver does not take a {type(patch).__name__}, which "
                    f"block {i} has. Use ember.solver.Solver."
                )
    for i, block in enumerate(grid):
        if min(block.shape) < _MIN_NODES:
            raise ValueError(
                f"Block {i} has {block.shape} nodes, and ImplicitSolver needs at least "
                f"{_MIN_NODES} each way."
            )


def _validate_transport(grid, transport):
    """Check that the fields are there, with values for what comes in."""
    if isinstance(transport.names, str):
        raise TypeError(
            f"Transport.names should be a tuple, as in ({transport.names!r},), not a string."
        )
    for i, block in enumerate(grid):
        for name in transport.names:
            if name not in block.fields:
                raise ValueError(
                    f"Block {i} has no field {name!r} to solve for: give a first guess with "
                    f"block.set_field({name!r}, value)."
                )
            for patch in block.patches.inlet:
                if name not in patch.fields:
                    raise ValueError(
                        f"{patch} of block {i} has no value for the field {name!r}: give one "
                        f"with patch.set_field({name!r}, value)."
                    )
