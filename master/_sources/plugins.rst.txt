Solver plugins
==============

A plugin runs another flow solver on an ember :class:`~ember.grid.Grid`, through
the same interface as ember's own :class:`~ember.solver.Solver`. Use one to check
ember against a second code on the same mesh, or to keep using a code you already
trust with ember's meshing and post-processing.

Each plugin is a separate package that installs under ``ember.plugins``. ember
itself knows nothing about them.

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - Solver
     - Package
     - You also need
   * - `SU2 <https://su2code.github.io>`_
     - `ember-cfd-su2 <https://github.com/jb753/ember-cfd-su2>`_
     - SU2 v8.5.0, which is free, with a patch from the package for cases with
       wall functions
   * - Turbostream 3 and 4
     - `ember-cfd-ts <https://github.com/jb753/ember-cfd-ts>`_
     - A licensed installation of Turbostream
   * - TBLOCK
     - `ember-cfd-tblock <https://github.com/jb753/ember-cfd-tblock>`_
     - Your own copy of TBLOCK, which is not publicly available

The plugins are not on PyPI, so install them from GitHub, for example:

.. code-block:: bash

   pip install git+https://github.com/jb753/ember-cfd-su2

See the README of each for how to set up its solver, and for its settings.

Using a plugin
--------------

Make the plugin's solver in place of ember's, and give ``run`` a directory to keep
its files in:

.. code-block:: python

   import ember.cases
   from ember.plugins.su2 import SU2Solver

   grid = ember.cases.build_duct_grid(
       ncell=12000, nj=17, nk=17, side=0.01, periodic_k="full"
   )
   solver = SU2Solver(executable="/path/to/SU2_CFD", n_step=300)
   history = solver.run(grid, "rundir")

As with ember's own solver, the run starts from the flow on the grid and replaces it
with the solution. It returns a
:class:`~ember.convergence_history.ConvergenceHistory`. For a poor initial guess, run
``solver.soft()`` first; to continue a solution, use ``solver.restart()``.

If ``history.diverged`` is set, ``grid`` does not hold a solution. ember's own solver
leaves the invalid field in it, to be inspected. The plugins leave the flow the run
started from, which can look healthy: look in the run directory for the log, and for
any solution the solver wrote before it stopped.

Differences between solvers
---------------------------

Boundary conditions
^^^^^^^^^^^^^^^^^^^

The solvers do not hold the outlet pressure at the same place. With swirl at the
outlet, the same number given to :meth:`~ember.patch.OutletPatch.set_P` is then a
different operating point.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Solver
     - Where the outlet pressure is held
   * - ember
     - Uniform over the span, or at the hub with
       :meth:`~ember.patch.OutletPatch.set_adjustment`
   * - SU2
     - Uniform over the span, or at mid-span with
       :meth:`~ember.patch.OutletPatch.set_adjustment`
   * - Turbostream 3
     - At the hub, whether or not the adjustment is set
   * - Turbostream 4
     - As an average over the outlet, by default
   * - TBLOCK
     - Fixed over the span at what ember was imposing when the run started

To compare two solvers, match the pressure at one place, or the mass flow, and not
the number that is set.

Other features carry over as follows. "Refused" means that the plugin raises an error.

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24

   * - Feature
     - SU2
     - Turbostream
     - TBLOCK
   * - Inlet varying along the span
     - Yes, but the inlet then reflects
     - Yes
     - Yes
   * - Outlet pressure varying along the span
     - Refused
     - Refused
     - Yes
   * - Outlet throttle
     - Not run: the pressure stays where it started
     - Yes; integral control only in Turbostream 4
     - Not run: the pressure stays where it started
   * - :class:`~ember.patch.CuspPatch`
     - Refused
     - As a slip wall
     - Yes
   * - :class:`~ember.patch.RotatingPatch`
     - Walls that turn with their row or stand still
     - Whole faces of a block. A patch on part of a face is applied to all of it
     - Whole faces of a block. A patch on part of a face is refused

All of them take the fluid to be a perfect gas. Only the Turbostream plugin refuses
any other, so check this yourself for SU2 and TBLOCK.

Convergence histories
^^^^^^^^^^^^^^^^^^^^^

The mass flow, stagnation enthalpy and entropy in a history can be compared between
solvers. Other parts cannot:

* Residuals are normalised differently by each solver, so compare the shape of their
  fall and not their size. Turbostream and TBLOCK report only the one for
  :math:`\rho V_x`, and the others are NaN.
  :meth:`~ember.convergence_history.ConvergenceHistory.check_convergence` reads the
  energy residual unless told otherwise, so give it ``equation="drhoVx"`` for these.
* Times leave out what the solver does before its first step, such as reading the
  mesh. To compare whole runs, time the call to ``run``.
* Monitors that a solver does not report are NaN. The plugins fill in the inlet and
  the outlet of the machine, but not always the stations between rows.

Writing a plugin
----------------

A plugin is a subclass of :class:`ember.solver.BaseSolver`:

``run(grid, workdir=None)``
   Required. Runs the solver and returns the history.

``soft(n_step=None)``
   Required. Returns a copy set up for robustness and not speed, to be run for
   ``n_step`` steps.

``restart()``
   Optional. Returns a copy set up to continue a solution, without any ramp at the
   start. By default it returns the solver itself.

Keep to these rules in ``run``, so that code written for one solver works with all of
them:

* Start from the flow on the grid, and put the solution back in the same grid.
* Raise a :class:`ValueError` if you need ``workdir`` and it is not given. Make the
  directory if it does not exist, and do not delete anything in it that you did not
  write.
* If the solver diverges, do not raise an error. Return a history with ``diverged``
  set, holding what was logged up to then. The grid may hold the invalid field, or the
  flow the run started from, but never some blocks of each: read and check every block
  before you change any.
* Raise an error for any other failure, including a log you cannot read.
* Raise an error for anything on the grid that your solver cannot represent, or say in
  your documentation what is done instead.

This is the outline of a plugin for a solver that runs as a separate program. The
functions ``write_input``, ``read_log`` and ``read_solution`` are yours to write.

.. code-block:: python

   import subprocess
   from dataclasses import dataclass, replace
   from pathlib import Path

   import numpy as np

   from ember.convergence_history import ConvergenceHistory
   from ember.grid import ConvergenceStep
   from ember.solver import BaseSolver


   @dataclass(frozen=True)
   class MySolver(BaseSolver):
       executable: str = "mysolver"
       n_step: int = 1000
       cfl: float = 5.0

       def soft(self, n_step=None):
           n_step = self.n_step if n_step is None else n_step
           return replace(self, n_step=n_step, cfl=min(self.cfl, 1.0))

       def run(self, grid, workdir=None):
           if workdir is None:
               raise ValueError("MySolver.run() needs a workdir to run in.")
           workdir = Path(workdir)
           workdir.mkdir(parents=True, exist_ok=True)

           write_input(grid, self, workdir)
           with open(workdir / "log.txt", "w") as log:
               proc = subprocess.run([self.executable], cwd=workdir, stdout=log)

           steps, diverged = read_log(workdir / "log.txt")
           history = make_history(grid, steps)
           if diverged:
               history.diverged = True
               return history
           if proc.returncode:
               raise RuntimeError(f"The solver failed; see {workdir / 'log.txt'}")

           # Reads every block before any is changed
           flow = read_solution(grid, workdir)
           for block, (Vxrt, P, T) in zip(grid, flow, strict=True):
               block.set_Vxrt(Vxrt)
               block.set_P_T(P, T)
           return history


   def make_history(grid, steps):
       """Fill a history from the number, time and monitors of each logged step."""
       history = ConvergenceHistory.from_grid(max(len(steps), 1), grid)
       for i_step, time, residual, mdot, ho, s in steps:
           monitors = ConvergenceStep(
               residual=np.array(residual), mdot=mdot, ho=ho, s=s
           )
           history.record_convergence(i_step, monitors, time=time)
       return history

The monitors are non-dimensional. :class:`~ember.grid.ConvergenceStep` describes each of
them, and the two values that every blade row adds to ``mdot``, ``ho`` and ``s``.

To have the plugin import as ``ember.plugins.mysolver``, lay out its package like this:

.. code-block:: text

   ember-cfd-mysolver/
       pyproject.toml
       src/
           ember/
               plugins/
                   mysolver/
                       __init__.py

Do not put an ``__init__.py`` in ``ember`` or ``ember/plugins``: those folders are
shared with ember and the other plugins. With setuptools, find the package as a
namespace:

.. code-block:: toml

   [tool.setuptools.packages.find]
   where = ["src"]
   namespaces = true

Until ember reaches 1.0.0 a minor release can break its interface, so allow only patch
releases of the version you test against, for example ``ember-cfd~=0.10.1``.

The `SU2 plugin <https://github.com/jb753/ember-cfd-su2>`_ is a complete example.
