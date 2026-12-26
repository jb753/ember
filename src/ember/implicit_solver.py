r"""Implicit solver for a structured multi-block grid.

:class:`ImplicitSolver` marches a :class:`~ember.grid.Grid` in place to a steady
solution, as :class:`~ember.solver.Solver` does, and to the same equations: the
fluxes, viscous terms, smoothing and boundary conditions are those of that solver.
What differs is the step. The change of the flow at every node is found together,
from linear equations that hold how the residual at each node depends on the flow
round it, so the CFL number can be of order 1000 and a solution takes some 100 to 200
steps and not thousands::

    hist = ImplicitSolver(n_step=200).run(grid)

Each step solves

.. math::
    \left(\frac{1}{\mathit{CFL} \, \Delta t} - \frac{\partial R}{\partial U}\right)
    \Delta U = R(U)

by one multigrid cycle of Gauss-Seidel sweeps. The matrix on the left is upwind to
first order, with the flux of each wave at its own speed, and only an approximation to
the derivative of :math:`R`. The converged flow has :math:`R = 0` and does not depend
on it.

Three costs are spread over steps. The matrix is built every :attr:`n_step_matrix
<ImplicitSolver.n_step_matrix>` steps, viscous terms are updated every
:attr:`n_step_visc <ImplicitSolver.n_step_visc>`, and the mean flow that the inlet,
outlet and mixing conditions are linear about every
:attr:`n_step_ref <ImplicitSolver.n_step_ref>`.

At a large CFL number a slow swing in the flow can be left, which each step barely
damps. Selective frequency damping takes it out: once the start is over, the flow is
drawn to its running mean, by more as the changes get smaller. A settled flow is its own
mean and is not altered. See :attr:`gain_filt <ImplicitSolver.gain_filt>`.

Limits
------

* A perfect gas. Real gases are refused.
* Blocks of at least 5 nodes each way, and joins that match node for node.
  Non-matching and cooling patches are refused.
* Compiled code for x86-64 processors with AVX2, on Linux. Elsewhere
  :meth:`~ImplicitSolver.run` raises an error.

Threads are set by ``OMP_NUM_THREADS``, and memory is about 2.4 GB per million nodes.

.. autosummary::

   ImplicitSolver
"""

import logging
from dataclasses import dataclass, replace

import numpy as np

import ember.block_util
from ember import _implicit
from ember.convergence_history import ConvergenceHistory
from ember.fluid import PerfectFluid
from ember.grid import DivergenceError
from ember.patch import CoolingPatch, NonMatchPatch
from ember.solver import BaseSolver, _apply_bcond_relaxation, _validate_throttle

__all__ = ["ImplicitSolver"]

logger = logging.getLogger(__name__)

_N_START = 5  # Steps at the start with nothing held from the step before
_N_RAMP_MATRIX = 4  # Steps between matrices while the CFL number rises
_FIRST_MATRICES = (0, 5, 20)  # And without a rise, before the regular ones
_MIN_NODES = 5  # Fewest across a block that the smoothing can take


@dataclass(frozen=True)
class ImplicitSolver(BaseSolver):
    """Configuration and driver of the implicit march.

    The defaults have been tried on turbine and compressor stages and passages of up
    to a million nodes. The CFL number, not the number of steps, is what to lower for
    a case that diverges, or see :meth:`soft`.
    """

    n_step: int
    """Number of steps to march."""

    n_step_log: int = 10
    """Steps between records in the convergence history."""

    n_step_avg: int = 1
    """Average the flow over this many steps at the end; 1 for none."""

    cfl: float = 1000.0
    """CFL number, once risen."""

    cfl_start: float = 10.0
    """CFL number of the first step, which rises to :attr:`cfl` in equal ratios."""

    n_step_ramp: int = 40
    """Steps over which the CFL number rises, for a poor first guess; 0 for none."""

    sf4: float = 0.005
    """Fourth-order smoothing factor. As :attr:`ember.solver.Solver.sf4`."""

    sf2: float = 1.0
    """Second-order smoothing factor, where the shock sensor asks for it. As
    :attr:`ember.solver.Solver.sf2` with adaptive smoothing."""

    inviscid: bool = False
    """Skip viscous terms."""

    wall_law: str = "fit"
    """Wall function. As :attr:`ember.solver.Solver.wall_law`."""

    dampin: float = 25.0
    """Limit on changes far above the mean; 0 for none. As
    :attr:`ember.solver.Solver.dampin`."""

    gain_filt: float = 0.0125
    """Damping of slow swings; 0 for none.

    The part of the way to its running mean that the flow is moved each step, for each
    tenfold fall in the change per step since the damping began, up to
    :attr:`gain_filt_max`."""

    gain_filt_max: float = 0.05
    """Most that the damping rises to."""

    n_step_filt: int = 30
    """Steps over which the running mean follows the flow."""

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

    rf_mix: float | None = 0.3
    """As :attr:`ember.solver.Solver.rf_mix`."""

    rf_exchange: float | None = 0.6
    """As :attr:`ember.solver.Solver.rf_exchange`."""

    def __post_init__(self):
        """Reject settings that the march cannot honour."""
        ember.block_util._wall_law_code(self.wall_law)
        for name in ("n_step_log", "n_step_filt", "n_step_matrix"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}.")
        for name in ("n_step_visc", "n_step_ref"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}.")
        for name in ("n_step_avg", "n_step_ramp", "gain_filt"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}.")
        for name in ("cfl", "cfl_start"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        if self.n_step_avg > self.n_step:
            raise ValueError(
                f"n_step_avg={self.n_step_avg} exceeds n_step={self.n_step}."
            )

    def _get_cfl(self, i_step):
        """The CFL number of a step, and whether it is to have a new matrix."""
        n = self.n_step_ramp
        if n and i_step <= n:
            cfl = self.cfl_start * (self.cfl / self.cfl_start) ** (i_step / n)
            return cfl, i_step % _N_RAMP_MATRIX == 0 or i_step == n
        new = i_step in _FIRST_MATRICES or i_step % self.n_step_matrix == 0
        return self.cfl, new

    def restart(self):
        """Return a copy without the rise in CFL number, to go on from a solution."""
        return replace(self, n_step_ramp=0)

    def run(self, grid, workdir=None):
        """March `grid` by :attr:`n_step` steps in place; return the history.

        The history is as :meth:`ember.solver.Solver.run` returns it: of the steps
        logged, and marked as diverged if the march stopped on a flow that is not
        valid, which is left in the grid. `workdir` is ignored.
        """
        del workdir
        _validate(grid)
        _apply_bcond_relaxation(grid, self)
        history = ConvergenceHistory.from_grid(-(-self.n_step // self.n_step_log), grid)
        march = _March(grid, self)

        for i_step in range(self.n_step):
            march.update_bconds(i_step)
            try:
                grid.check_nan()
            except DivergenceError as err:
                logger.error("Solver diverged at step %d: %s", i_step, err)
                history.diverged = True
                break

            cfl, new_matrix = self._get_cfl(i_step)
            march.update_residual(i_step, new_matrix)
            if i_step % self.n_step_log == 0:
                history.record_convergence(i_step, grid.get_convergence())
                logger.info("%s", history.format_message(n_step=self.n_step))
            march.step(i_step, cfl, new_matrix)

            if self.n_step_avg > 1 and i_step >= self.n_step - self.n_step_avg:
                grid.accumulate_avg(self.n_step_avg)

        if not history.diverged:
            if self.n_step_avg > 1:
                grid.finalise_average()
            else:
                grid.update_cached_conserved()
        return history.trim()

    def soft(self, n_step=None):
        """Return a copy detuned for a robust start; see :meth:`ember.solver.BaseSolver.soft`.

        Its CFL number rises to 50 only, over twice as many steps. The default march has
        a rise of its own, so few cases should need this.

        Parameters
        ----------
        n_step : int, optional
            Length of the soft march. Defaults to this solver's own.

        Returns
        -------
        ImplicitSolver
            A new robust configuration.
        """
        return replace(
            self,
            n_step=self.n_step if n_step is None else n_step,
            cfl=50.0,
            cfl_start=2.0,
            n_step_ramp=80,
            sf4=0.01,
            dampin=10.0,
            n_step_avg=1,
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
        # The viscous force that the polar source is added to, for steps that hold it
        self.force = [np.empty(b.vol_nd.shape, "f4", order="F") for b in grid]
        # Running mean of the flow, and size of the change, smoothed and at first
        self.start_filt = max(conf.n_step_ramp, 40)
        self.mean = [np.empty_like(b.conserved_nd) for b in grid if conf.gain_filt]
        self.change = self.change_start = None

    def _damp(self, i_step):
        """Selective frequency damping by step, not by time as the swing is by step."""
        conf, change = self.conf, self.equations.b
        size = float(np.dot(change, change)) ** 0.5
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

    def step(self, i_step, cfl, new_matrix):
        """Solve for the change of the flow, and make it."""
        if new_matrix:
            self.equations.update_matrix(cfl)
        self.equations.solve()
        self.equations.add()
        if self.conf.gain_filt:
            self._damp(i_step)

    def update_bconds(self, i_step):
        """As :meth:`ember.grid.Grid.update_bconds`, but for the mean flow held."""
        self.grid.update_cached_conserved()
        fresh = i_step < _N_START or i_step % self.conf.n_step_ref == 0
        self.grid.connectivity.mixing.exchange()
        for block in self.grid:
            patches = block.patches
            for patch in (*patches.inlet, *patches.mixing, *patches.outlet):
                if fresh:
                    patch.update_soln()
                if patch in patches.outlet:
                    patch.update_target(1.0)
                patch.advance()
        self.grid.apply_bconds()

    def update_residual(self, i_step, new_matrix):
        """The residual, with the viscous terms of up to a few steps ago."""
        grid, conf = self.grid, self.conf
        if i_step < _N_START or i_step % conf.n_step_visc == 0:
            grid.update_sources(conf.inviscid, conf.wall_law)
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
        self.equations.update_rhs()


def _validate(grid):
    """Refuse what the implicit equations do not cover."""
    if not _implicit.available():
        raise NotImplementedError(
            "ImplicitSolver needs compiled code that is built for x86-64 Linux only. "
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
        if not isinstance(block.fluid, PerfectFluid):
            raise NotImplementedError(
                f"ImplicitSolver takes a perfect gas only, and block {i} has a "
                f"{type(block.fluid).__name__}. Use ember.solver.Solver."
            )
        if min(block.shape) < _MIN_NODES:
            raise ValueError(
                f"Block {i} has {block.shape} nodes, and ImplicitSolver needs at least "
                f"{_MIN_NODES} each way."
            )
