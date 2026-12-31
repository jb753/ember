Benchmarks
==========

These compare ember with two other solvers for turbomachinery, on the same mesh and the
same processor, by the wall time to reach a settled answer.

.. list-table::
   :header-rows: 1
   :widths: 30 22 30 18

   * - Case
     - Against
     - Solver in ember
     - Speedup
   * - `Duct`_
     - TBLOCK
     - :class:`~ember.solver.Solver`
     - About 5
   * - `Turbine`_
     - SU2
     - :class:`~ember.implicit.ImplicitSolver`
     - 3 to 4

Speedup depends on the case, and on what is taken as settled, so each section below
gives more than one measure of it.

Duct
----

The flow in an annular duct, on a mesh of a million nodes with a :math:`y^+` of about 30
at the walls. The Mach number is 0.3, and the Reynolds number on hydraulic diameter is
:math:`6 \times 10^5`. The march starts from a uniform flow with a ramp and noise of 1%
added to the velocity.

TBLOCK is John Denton's multi-block solver, from which the methods of ember descend. It
is run at its default settings, in single precision, and compiled with the same flags. As
in production, all eight cores of a processor are busy, each with a run of its own. The
processor is an Intel Xeon E5-2640 v3.

.. figure:: _static/benchmarks/duct.svg
   :alt: Errors in mass flow and loss against wall time in the duct. Every scheme of
         ember falls faster than TBLOCK.

   Errors in the mass flow and loss at the outlet, against wall time as a fraction of
   that which TBLOCK takes to settle to 1% of its loss. RK4 + IRS, Runge--Kutta with
   implicit residual smoothing, is the default in ember.

The speedup of the default scheme over TBLOCK, by four measures:

.. list-table::
   :header-rows: 1
   :widths: 75 25

   * - Measure
     - Speedup
   * - Time simulated for each second of wall time
     - 6.9
   * - Rate at which the error in mass flow decays
     - 5.5
   * - Wall time for loss to settle within 3%
     - 7.6
   * - Wall time for loss to settle within 1%
     - 3.6

The last two depend on the tolerance. That of 3% flatters ember, whose loss overshoots by
2.3%, and that of 1% flatters TBLOCK, whose loss overshoots by 0.8%.

These results are from a paper in preparation. TBLOCK is not publicly available, so we
do not provide a script.

Turbine
-------

The one-and-a-half stage LISA turbine, as in :doc:`this example
<auto_examples/run_stage>`: three blade rows with mixing planes between them, a tip gap
over the rotor, and about half a million nodes. Both solvers start from the same crude
guess, which goes steadily from one row to the next, and use wall functions.

SU2 is run through :doc:`its plugin <plugins>`. Each solver has eight threads, on the
eight cores of one Intel Xeon E5-2640 v3.

.. figure:: _static/benchmarks/lisa.svg
   :alt: Loss against wall time in the turbine. That of ember settles first.

   Entropy rise through the turbine, as a fraction of its converged value. The line for
   ember starts late, as it is first marched on a coarser grid.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Wall time for loss to settle
     - ember
     - SU2
     - Speedup
   * - Within 5%
     - 19 s
     - 71 s
     - 3.8
   * - Within 2%
     - 30 s
     - 99 s
     - 3.4
   * - Within 1%
     - 34 s
     - 138 s
     - 4.1

Loss has settled once it stays within the tolerance of its converged value. ember
stops by itself after 44 s. A second run of each gave the same times to within 1%.

The two solvers do not agree on every part of the answer, most of all on the loss of the
rotor:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Converged value
     - ember
     - SU2
     - Difference
   * - Mass flow [kg/s]
     - 11.81
     - 11.46
     - -3%
   * - Work [kJ/kg]
     - 24.5
     - 24.7
     - +1%
   * - Entropy rise, first stator [J/kg/K]
     - 3.25
     - 3.32
     - +2%
   * - Entropy rise, rotor [J/kg/K]
     - 6.26
     - 8.48
     - +35%
   * - Entropy rise, second stator [J/kg/K]
     - 3.29
     - 4.06
     - +23%

We do not know why. Their turbulence models differ, which may be part of it: SU2 has that
of Spalart and Allmaras, and ember a mixing length. The measured mass flow is 11.70 kg/s.

What is compared
^^^^^^^^^^^^^^^^

* **Converged values.** Each solver is held to its own, as they differ.
* **Time.** That of ember is of the whole call to ``run``, with its start on a coarser
  grid. That of SU2 is from its first step, without about 40 s to read and write files.
* **SU2 build.** Version 8.5.0 with the patch from the plugin, which it needs for this case,
  and a linear solver in single precision, which makes it about 20% faster.
* **SU2 settings.** Its CFL number is 200, the highest we tried that ran every time. At 400
  it settled within 1% in about 119 s in one run, 3.5 times what ember takes, and diverged
  in another. It diverged at 700 and 1500, and at 100 was slower. Twenty steps at a CFL
  number of 20 before the 200 brought settling within 1% to about 114 s, but slowed
  settling within 5% and 2%. ember is on its defaults.
* **Starting turbulence.** Both are given a turbulent viscosity 100 times that of the gas.
  SU2 diverges at this CFL number from 10 times. ember does not use it.
* **Outlet pressure.** SU2 holds it at mid-span and ember at the hub, so SU2 is given the
  value that ember found at mid-span.

Run it yourself
^^^^^^^^^^^^^^^

Install the plugin and build SU2 as `its README
<https://github.com/jb753/ember-cfd-su2>`_ describes, with ``-Denable-mixedprec=true``
added to the options of ``meson.py``. Then, from a copy of the ember repository:

.. code-block:: bash

   pip install matplotlib
   python benchmarks/lisa.py /path/to/SU2_CFD --threads 8

This takes about 10 minutes, prints the tables above, and plots the figure to
``lisa.pdf``. On a machine with more than one processor, keep it to the cores of one, for
example with ``numactl --physcpubind=0-7 --membind=0``.
