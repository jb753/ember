Version history
===============

ember roughly follows `semantic versioning <https://semver.org/>`_ starting at
0.1.0. However, until 1.0.0, minor releases may make breaking changes to the
public API without a deprecation period.

.. _v0.10.3:

0.10.3 (unreleased)
-------------------

* Add ``Block.cells``, a block of the values at the centres of the cells
* Add ``Block.grad``, the gradient of a nodal array in each cell, and ``Block.vorticity``,
  ``Block.vorticity_rel`` and ``Block.strain_rate``
* Add ``Block.set_field`` and ``Block.fields``, to store nodal fields under names of your
  own. They go with the block through slices, copies, files, cuts, resampling and
  ``Grid.interp_from_grid``
* Add ``ember.transport`` and ``ImplicitSolver.transport``, to solve for fields that the
  flow carries along with it, with a diffusivity and a source of your own. Mixing planes
  pass on the mean over the pitch, by mass flow
* Add :class:`ember.transport.SpalartAllmaras`, the turbulence model of that name, to use in
  ``ImplicitSolver`` in place of the mixing length. A model of your own can give the flow its
  turbulent viscosity too
* Add ``"spalart"`` to :attr:`ember.solver.Solver.wall_law`, the velocity profile that the model
  of Spalart and Allmaras has near a wall. That model needs it, and is an error without
* Add :class:`ember.transport.MenterSST`, the k-omega SST turbulence model of Menter, and the
  ``"sst"`` wall law that goes with it
* Start these models from a march of the coarser grid with the mixing length, and not from the
  first guess of their fields, which they could fail from. It is not for a restart, and
  ``ImplicitSolver.mixing_length_start`` turns it off
* Add ``InletPatch.set_field`` and ``InletPatch.fields``, the values of fields at an inlet
* Keep ``Block.cells.mu_turb`` up to date during a march
* Make ``Block.mu_turb`` a value at the nodes after a run of either solver, zero on
  viscous walls. It was the value of the cell after each node, and in a file saved by an
  earlier version still is, until the solver is run again
* Fix ``Block.mu_turb`` not being in kg/m/s after a run of either solver. A value from
  ``Block.set_mu_turb`` in a file saved by an earlier version, and not run since, now
  reads wrong and should be set again
* Fix the drag of surfaces with slip, :class:`ember.patch.InviscidPatch`, in both solvers.
  They took the shear stress and heat flux of the flow beside them, and now have neither.
  Results change where a flow with slip surfaces has shear near them
* Log a warning when flow reverses at an :class:`ember.patch.OutletPatch` that has no backflow
  stagnation state set, with the one that is assumed
* Bring backflow into the duct of ``ember.cases.build_duct_grid`` with the static pressure of
  the exit for its stagnation pressure, as from fluid at rest, and not that of the inlet
* Fix ``ImplicitSolver`` raising an error if ``tol_settle`` is 0 and not 0.0
* Fix ``ImplicitSolver`` raising an error if ``inviscid`` and started from a coarser grid, as by
  default, on a grid with no ``mu_turb`` set
* Correct the documentation of the mixing length, which uses the vorticity in the frame
  of the block and not the absolute one

.. _v0.10.2:

0.10.2 (2026-12-31)
-------------------

* Provide a wheel for `Pyodide <https://pyodide.org>`_, to run ember in a web browser
* Fix ``structured_traverse`` and ``structured_multiblock`` silently omitting
  part of a cut where it leaves the grid part-way up the span or blocks are
  split across the span
* Make the solver about a quarter faster on blocks of 300,000 cells or more, and
  about 15% faster on blocks of 100,000, by using C kernels
* Fix a march with ``Solver.n_stage = 0`` starting from what a Runge--Kutta march of
  the same grid had left in memory. Its first step is also no longer of double size
* Sense shocks for ``Solver.adaptive_smoothing`` on the pressure and temperature of
  the last Runge--Kutta stage, not evaluated again after it
* Turn off the damping of slow swings in ``ImplicitSolver`` by default.
  For a flow that swings, set ``gain_filt`` to 0.0125 as before
* Add ``equation`` to ``ConvergenceHistory.check_convergence``, to choose the residual it
  reads. It raises an error if the history does not hold that residual
* Document the plugins that run SU2, Turbostream and TBLOCK on a grid, and how to write
  a new one
* Add benchmarks against TBLOCK and SU2 to the documentation, with a script to rerun the
  one against SU2

.. _v0.10.1:

0.10.1 (2026-12-30)
-------------------

* Make ``Grid.calculate_wdist`` faster on many threads
* Reduce the memory that ``ember.implicit`` takes, by about a tenth on a large mesh
* Fix each YAML file read making the next slower to read

.. _v0.10.0:

0.10.0 (2026-12-29)
-------------------

* Add ``ember.implicit``, which reaches a steady solution in hundreds of steps,
  not thousands. Non-matching and cooling patches are not supported
* Add ``split=False`` to ``UnstructuredBlock.from_structured``, to keep quadrilaterals
* Measure theta from the centre of each face in the area vectors of an
  ``UnstructuredBlock``. Flows and averages through some cuts change
* Fix energy and angular momentum crossing a cusp with no net mass flow
* Count the sides of a cusp as walls in ``Grid.calculate_wdist``. Losses may change
* Measure ``Grid.calculate_wdist`` to wall faces, not wall nodes. Losses change on
  meshes with grid lines at a slant to the wall
* Fix deprecation warnings under numpy 2.6
* Provide wheels for ARM Linux
* Make ``Grid.snap_periodic`` faster, and the solver on many blocks or threads

.. _v0.9.1:

0.9.1 (2026-12-23)
------------------

* Change the default ``Solver.n_step_log`` from 10 to 50
* Fix cuts clear of any solid being refused as meeting one, when a node of the cut
  curve fell in line with nodes of the grid and round-off put part of the grid on
  the wrong side of the cut
* Fix matching mixing planes being refused as unmatched on fine pitchwise grids
* ``block_util.to_tm3`` raises a ``TypeError``, not a ``ValueError``, for a block
  that is not unstructured

.. _v0.9.0:

0.9.0 (2026-12-23)
------------------

* Make ``Fluid`` immutable, and compare and hash fluids by value
* Store the coefficients of a ``RealFluid`` in single precision. Properties move
  by about two single precision ulps
* Add ``u_dtm``, the internal energy at the datum state, to both fluids and to
  ``Fluid.change_datum``. The default of zero changes nothing
* Change the default ``Solver.n_levels`` from 3 to 2
* Add an optional ``n_step`` to ``Solver.soft``
* ``set_iterative.set_ho_s_rhoVm_Vt_Beta`` no longer evaluates the sonic state on
  the subsonic branch, so a ``RealFluid`` need only be fitted over the subsonic
  range. That branch is 1.4 to 1.7 times faster for a perfect gas and 4 to 7
  times for a real one
* ``set_iterative.set_ho_s_rhoVm_Vt_Beta`` solves in double precision when any
  input array is double, and raises the new ``set_iterative.ChokedError``, a
  ``RuntimeError``, when the flow chokes
* Make ``util.unwrap_meridional`` about 17 times faster
* ``block_util.concatenate`` accepts blocks whose fluids are equal but separate
  objects
* Fix ``Block.masked`` letting setters of whole-block properties change the block
  outside the mask. They now raise an ``AttributeError``
* Add an example of a compressor cascade in supercritical carbon dioxide
* Accept numpy from 2.3 up to but not including 3, and later releases of pykdtree
  and PyYAML. The ``fit`` extra requires CoolProp 8 or later

.. _v0.8.1:

0.8.1 (2026-12-21)
------------------

* Fix ``cut.structured_traverse`` and ``cut.structured_multiblock`` failing with
  "nodes of a hole lie on no triangle" where the sides of a hole between exact
  patches lean across the pitch: a triangle was tested against the hole's width
  at its own centroid only, and dropped though it reached the next row
* Fix a cut curve whose first or last point is given twice: the cut was not carried
  on past that end, and a row of a structured cut came out in the wrong place. A
  point on top of the one before it is now dropped, and a cut whose points all
  coincide is refused
* Fix a cut lying exactly on a face the grid ends at, as its inlet, outlet or an
  endwall, missing the grid when its curve ran one way round. Such a cut is now
  taken run the other way and turned back, so its rows run along the curve as given
  and its area vectors point the same way as any other cut's
* Test the cut kernels against hard cases: holes across the periodic seam and
  nearly a pitch wide, nodes on a cut to within round-off, cuts through grid
  nodes, along block interfaces and on the grid's faces

.. _v0.8.0:

0.8.0 (2026-12-20)
------------------

* Remove ``ember.elliptic``, whose ``winslow_sweeps`` and ``polish_cost`` only the
  `turbigen` passage mesher called. The kernels its new version needs are in a
  private module
* Make internals of the solver private: the integrators ``scree_step``,
  ``rk_step`` and ``advance_rk_stage_mg`` in ``ember.solver``, with
  ``mg_coarse_shapes``, ``MG_COARSE_NAMES``.
* Remove from ``ember.util`` the memory management helpers that only ember
  itself used: ``allocate_or_reuse``, ``bcast_if_needed``, ``omp_pool``,
  ``par_fill``, ``par_copy``, ``carve_view`` and ``rss_bytes``
* Remove ``nonreflecting.calc_backflow_rho`` and the limiter on single reversed
  nodes it served, which every patch type had switched off
* Remove ``Solver.mix_reflective``, which imposed a mixed-out state at mixing planes
  in place of the characteristic exchange, and ``MixingPatch.set_uniform`` with it
* Remove ``MixingCommunicator.leak``, which was always zero
* Remove ``Solver.mix_endwall_span`` and ``Solver.mix_endwall_rf``, the endwall
  bands of the mixing plane exchange, off by default, with
  ``MixingPatch.endwall_span`` and ``MixingPatch.endwall_rf``
* Change the default ``Solver.rf_mix`` from 0.01 to 0.1
* Change the defaults of ``Solver`` to a set proved on a duct, a turbine cascade and a
  turbine of three rows: four-stage Runge--Kutta (``n_stage`` 4) at ``cfl`` 4 with
  ``fac_mgrid`` 0.25; ``adaptive_smoothing`` on, with ``sf2`` 1 and ``sf4`` 0.005;
  ``dampin`` 25, no selective frequency damping.
* Change ``Solver.lag_mgrid`` from a switch to a relaxation factor, on by default at
  0.5; 0 turns it off, and 1 is the old ``True``.
* Remove ``Solver.sensor_mgrid``, the pressure sensor that cut the multigrid correction
  back where the flow is sharply curved. It slowed every march, and relaxing the
  lagged correction holds what it was added for
* Remove ``Solver.damp_shared``: the limiter ``dampin`` always clips a cell's five
  changes by one factor
* Remove ``Solver.sf2_max`` and the ``sf2_max`` of ``Grid.smooth``. The adaptive
  smoother's local factor is now always kept to 0.25, within the 0.28 past which it
  amplifies what it should damp
* Read and write Plot3D files as Fortran unformatted binary, in either precision and
  byte order: which type is deduced from the file contents, and
  ``Grid.write_plot3d(binary=True)`` writes one
* Add ``Nb`` to ``Grid.read_plot3d``, for the numbers of blades a Plot3D file does not
  hold
* Fix FVBND files naming the wrong ``k`` faces for the coordinates
  written with them, when those are flipped along ``k``, as by default. A file
  written before now reads with its ``k`` faces exchanged
* Add ``cases.fetch``, which downloads the meshes the examples use
* Add examples of a duct, a cascade and a one-and-a-half stage turbine to the
  documentation
* Make ``basepatch.ULP_TOL`` and ``block.MAX_MG_LEVELS`` private
* List every documented module in ``ember.__all__``, and no longer
  ``ember.cases``, which can still be imported by name

.. _v0.7.0:

0.7.0 (2026-12-16)
------------------

* Rewrite viscous, residual, and smoothing Fortran kernels to call out to
  hand-optimized C kernels for better cache behaviour and improved performance
* Add ``Solver.lag_mgrid``, which corrects the multigrid block sums by the
  previous step's realised change, to cancel out the effect of smoothing
  on the coarse correction at convergence, off by default
* Add ``Solver.sensor_mgrid``, a JST pressure sensor that reduces the multigrid
  correction where the flow is sharply curved, off by default. RK integrator
  only; setting it with the scree integrator raises an error
* Add ``Solver.sf2_max`` to cap the adaptive smoother's local second-order
  factor ``sf2 * cfl * sensor`` to avoid instability
* Change the default ``Solver.expon_mgrid`` from 1.414 to 2, so that each
  multigrid level adds the same gain to a smooth mode rather than the
  coarsest adding the most
* ``Solver.soft`` sets a CFL of 0.4 rather than 1.5 for the scree integrator,
  whose stability limit 1.5 exceeds; the RK integrator keeps 1.5
* Rename ``Solver.run_fmg`` to ``Solver.run_full_mgrid``, and raise for a
  grid with a block under 4 cells across at the coarsest level, which ended
  the Python process without an exception
* Raise from ``Grid.smooth``, and so ``Solver.run``, for a block under 5 nodes
  across, which ended the Python process without an exception
* Fix ``Block.empty`` sharing the original block's patches by reference
* Build the Fortran kernels with OpenMP by default, set
  ``EMBER_OPENMP=0`` for the serial code. ember still runs single-threaded
  unless ``OMP_NUM_THREADS`` is set
* Add ``kind="pchip"`` to ``util.interp1d``, a monotone piecewise cubic
  Hermite interpolant that does not overshoot the data
* Drop reading of ``.emb`` files written before 0.4.4 (no ``fac_lam``
  column) and ``.cnv`` files written before 0.3.0 (``P_throttle`` column)
* Fix some ``Block`` setters to accept scalars and lists as documented, and
  ``set_r`` to reject negative and non-finite radii as documented. ``Vt_rel``
  now raises on unset velocity like ``Vt``, and the Mach number properties
  are read-only like other derived quantities
* Speed up ``set_iterative.set_ho_s_rhoVm_Vt_Beta``, and so
  ``average.mix_out`` with ``AR != 1``, with a safeguarded Newton solve on
  density
* Fix fluid constructors to reject a non-positive ``Rgas_ref`` like
  ``rho_ref`` and ``V_ref``
* Include cusp pairs in ``grid.connectivity.pair()``, which returned every
  other kind of patch pair but not cusps
* Fix cusp patches to pair only with the opposite k face of their own
  block, and raise for a block with a cusp on one k face only
* Fix ``NonMatchPatch`` not pairing between blocks whose axes are rotated
  relative to one another
* Fix ``Grid.write_emb`` re-attaching every patch of the grid being written,
  which reset mixing planes' settled frame direction. Blocks and grids now
  pickle and deep-copy with their patches attached, and EMB files no longer
  store a copy of each patch face
* ``OutletPatch.calc_radial_equilibrium`` returns float32, the precision of
  the flow it is computed from, rather than float64
* ``InletPatch.set_ho_s`` and ``OutletPatch.set_backflow_ho_s`` now hold the
  stagnation state they imply across a change of fluid, as ``set_Po_To``
  always has, rather than the enthalpy and entropy numbers, which a change of
  datum moved to a different state
* Fix boundary-condition setters keeping a reference to the caller's array
* Fix ``InletPatch.set_Beta`` rejecting a bare one-dimensional spanwise profile,
  which the other setters accept, on a patch whose span is not its last axis
* Refuse a bool as an index into ``Grid``, ``Block.patches`` and
  ``Grid.patches``, where ``True`` silently picked item 1 and a boolean mask
  picked items 0 and 1, and accept numpy integers, which were refused
* Add the ``cusp``, ``inviscid``, ``notwall``, ``permeable`` and ``slip``
  patch lists to ``Grid.patches``, as ``Block.patches`` has them
* Fix ``Patch.copy`` dropping the settings of a ``CoolingPatch``, which
  ``block_util.resample`` and so the full-multigrid levels lost. ``Block.copy``
  now copies patches the same way rather than by deep copy, so a copy carries
  the boundary conditions but not the solver's memory of earlier steps, bar
  an outlet throttle's controller
* Fix ``block_util.concatenate`` moving the first block's patches onto the
  result rather than copying them, dropping the boundary conditions of the
  other blocks' patches, and stretching a patch whose limit along the joining
  axis was given as a negative index
* Fix assigning a patch into ``Block.patches`` by index or existing label,
  which neither attached it to the block nor checked it for overlaps like
  ``append`` does
* ``cut.structured_traverse`` returns the one sheet either side of a blade or
  other solid, ending on its faces short of a pitch, rather than raising; it
  raises where the cut is several structured pieces, and for ``untwist`` on a
  sheet short of a pitch
* Fix ``cut.structured_multiblock`` taking the gap left by unsnapped periodic
  faces for a solid and dropping it, rather than raising

.. _v0.6.0:

0.6.0 (2026-12-01)
------------------

* Remove ``elliptic.ttm_stencil`` no longer used by the `turbigen` mesher
* Add block methods for isentropic relative velocity and Mach number:
  ``Block.get_Vs_rel(I_ref, s_ref)`` and ``Block.get_Mas_rel(I_ref, s_ref)``
* Replace ``util.resample`` with ``util.resample_factor(vector, factor,
  mult)``, which resamples to a multiple of the number of cells, and
  ``util.resample_count(vector, npts)``, which resamples to a given number of
  points
* Add ``util.cumsum0``, ``util.cumtrapz0``, ``util.arc_length`` and
  ``util.cum_arc_length``, cumulative quantities that start from zero
* Add ``util.interp1d``, a natural cubic spline in numpy with linear,
  constant or cubic extrapolation
* Add ``block_util.critical_indices``, the ends and patch boundaries of a
  block that resampling holds fixed
* Add ``dtype`` argument to ``util.cosine_cluster``, single precision by
  default
* Remove unused methods: ``RevolutionPatch.smooth_pitch_121``,
  ``ConvergenceHistory.err_mdot_row``, ``Grid.get_r_ref``,
  ``MixingPatch.get_uniform`` and ``MixingCommunicator.get_stats``
* Add ``cut.structured_traverse``, a traverse plane cut through open
  annulus that returns a single structured 2D block. Where possible it cuts
  the original hexahedra directly, and the remaining unstructured regions
  are filled in by interpolation onto a structured grid of the same density as
  the original.
* Add ``cut.structured_multiblock``, which returns a list of structured 2D
  blocks following the same algorithm as ``cut.structured_traverse``, but for
  irregular topology such as through blades

* Remove ``cut.structured_meridional``, ``cut.interpolate_to_structured``,
  ``cut.signed_distance``
* ``UnstructuredBlock`` now wraps a 1D ``Block`` rather than subclassing one
* ``cut.unstructured`` returns a list, one ``UnstructuredBlock`` per blade
  row it crosses, each with its own row's metadata, rather than one block
  joining every row with the metadata of the last block it crossed
* Speedups to the cut routines with compiled kernels
* Fix ``Grid.rows`` splitting a grid into one row per block wherever its
  periodic patches failed to pair, or its blocks had none: rows are now
  separated by mixing planes only, so a grid with none is one row
* Add ``Grid.snap_periodic`` to move every periodically paired node onto the
  mean of its copies, so nodes a mesher meant to coincide do so exactly
* Rename ``average.mass_band`` to ``average.streamtube``, and its ``axis``
  argument to ``along``
* Support trailing axes in ``average.mass_average`` and
  ``average.area_average``
* Remove ``average.flow_conserved_nd`` and ``average.total_area_nd``
* Fix ``average.mix_out`` returning a NaN state as converged
* Mixing out now selects between sub and supersonic branches with the
  mass-averaged Mach number, with a second-law check to reject a supersonic
  branch that would lower the entropy
* Add ``supersonic`` to ``set_iterative.set_ho_s_rhoVm_Vt_Beta``, to solve
  for the supersonic meridional branch, everywhere or element by element,
  and with it support ``AR != 1`` in ``average.mix_out`` for a supersonic
  mixed-out state, which previously raised ``NotImplementedError``
* Add ``axes`` argument to ``average.mix_out``, as in the averaging functions,
  for example to mix out pitchwise at every spanwise face
* Remove ``ember.fluxes``: its flux tensors serve only ``ember.average``,
  where they are now private
* Fix ``average.mix_out`` accepting a cut that is not a surface of
  revolution
* Fix the zero-net-flux checks in ``average.mass_average`` and
  ``average.streamtube`` depending on the scale of the case

.. _v0.5.0:

0.5.0 (2026-11-25)
------------------

* Make ``ember.outlet.calc_radial_equilibrium(patch)`` a method
  ``OutletPatch.calc_radial_equilibrium()``
* Fix ``Grid.resample`` leaving nodes unmatched across periodic and cusp
  interfaces between blocks, at any factor but a whole number: critical
  indices are now carried across every patch including mixing planes
* ``Grid.resample`` places new coordinates on monotone cubics through the old
  grid lines, not straight lines, so a   stretched grid stays smoothly
  stretched and a curved wall is not faceted
* Add ``mult`` to ``Grid.resample``, ``block_util.resample`` and
  ``util.resample``: each segment between critical indices gets a multiple of
  that many cells, for rounding to a multigrid depth
* Add ``ceilings`` to ``elliptic.winslow_sweeps``: the most length of each
  cell of the lines out from a wall, as ``floors`` is the least, each sweep
  pulling in a node further than that from the one inside it
* Add ``ember.unstructured.UnstructuredBlock`` storing flow data at the
  vertices of a triangulated surface, replacing the old ``Block.triangulated``
  flag which duplicated data at shared vertices
* Fix ``average.mass_average`` raising on an unstructured cut
* ``cut.interpolate_to_structured`` carries the coordinates, conserved
  variables and metadata of the cut, but not solver fields such as the wall
  distance; ``average.mix_out`` no longer shares the cut's patches
* A cut along a single straight segment, in ``cut.unstructured`` and
  ``cut.structured_meridional``, now runs along the whole of its line across
  every block it reaches, rather than stopping near the segment's ends
* Speedup ``cut.unstructured`` and ``cut.structured_meridional``:
  calculating distances only near the cut line in single precision;
  fused kernels for both cut types in single precision;
  a straight cut does no search over segments

.. _v0.4.10:

0.4.10 (2026-11-19)
-------------------

* Add optional spacing floor to elliptic Winslow sweeps that enforces
  a minimum spacing on wall-normal grid lines
* Raise an error during Winslow sweeps if a coordinate becomes NaN or
  infinite, instead of hanging forever

.. _v0.4.9:

0.4.9 (2026-11-17)
------------------

* Add a relaxation factor to elliptic Winslow sweeps to suppress instability
* Instead of erroring when a block does not divide evenly into the specified
  multigrid levels, warn and allow blocks to run with fewer levels than requested
* Fix mixing out stalling on constant-radius cuts with swirl

.. _v0.4.8:

0.4.8 (2026-11-09)
------------------

* Add ``merged`` to ``Grid.align_cart_unstr``, ``set_primitive_cart_unstr``
  and ``set_conserved_cart_unstr``, to accept a point cloud holding the
  coincident nodes where blocks meet only once
* Add ``Block.Omega_wall``, the per-face wall angular velocity in rad/s

.. _v0.4.7:

0.4.7 (2026-11-07)
------------------

* Add an orthogonality option to the compiled elliptic smoothing kernel

.. _v0.4.6:

0.4.6 (2026-10-31)
------------------

* Add ``Solver.n_step_dt``, the number of steps between time step updates,
  defaulting to 5
* Add ``Grid.add_polar_source``, the polar source without the time step pass
* Add ``orth`` and ``slide_wall`` to ``elliptic.winslow_sweeps``, to square the
  grid at a wall and to slide wall nodes only part of the way
* Add ``BaseSolver.restart``, a copy of a solver without its start-up ramp to
  continue a solution; the built-in solver has none and returns itself
* Fix ``block_util.concatenate`` refusing three or more blocks that have no
  ``Omega``, by no longer setting one on the result when neither input has it
* Add a ``workdir`` argument to ``BaseSolver.run``, where that run keeps its
  files, for a solver that runs outside the process; the built-in one ignores it
* Add ``ignore_inviscid`` to ``Grid.calculate_wdist``, to leave slip walls out
  of the walls distance is measured to
* Add ``ConvergenceHistory.check_steady`` and ``fluc_mdot``, the relative rms
  of mass flow over the end of the march
* Never match patch coordinates tighter than sixteen steps of their storage
  precision, so a face small against its radius pairs in float32
* Fix cuts ending on a sloped endwall, arc length along a cut through
  scattered vertices, and gaps in a cut skewed by more than a pitch


.. _v0.4.5:

0.4.5 (2026-10-13)
------------------

* Allow the pitchwise node distribution of a surface-of-revolution patch to
  change along the span; a fast path remains for same distribution up span
* Add some kernels for 2D mesh generation in ``ember.elliptic``
* Exchange flow field across non-matching patches during a solve
* Fix a bug where patches attached twice when extending the collection
* Make grid line snapping of meridional guesses optional via a flag


.. _v0.4.4:

0.4.4 (2026-09-30)
------------------

* Add ``ember.average.mass_band``, the part of a structured 2D cut carrying a
  given band of mass fraction, such as a midspan streamsurface
* Fix ``ember.cut.interpolate_to_structured`` putting nodes in empty space
  when cutting through a solid
* Add Reichardt wall function
* Fix bug with halved interior viscous stresses and heat fluxes
* Apply the wall-law stress on the wall face itself, not on the face above the
  wall cell, and stop masking the wall cell's viscous force
* Add a prescribed transition property ``Block.fac_lam``, to scale interior
  turbulent viscosity down and wall function toward laminar
* Add ``Solver.sf2_T``, a separate weight on the temperature limb of the
  adaptive smoothing sensor, defaulting to ``sf2``


.. _v0.4.3:

0.4.3 (2026-09-16)
------------------

* Match periodic patches on a difference in theta, instead of wrapping each
  face separately, relax tolerance slightly
* Divergence check now raises on negative pressure
* Add endwall bands to mixing plane exchange, reducing the mean relaxation
  approaching the hub and casing by a specified factor, and turning off the
  harmonic relaxation entirely


.. _v0.4.2:

0.4.2 (2026-09-12)
------------------

* Add Jameson-style adaptive smoothing
* Allow cusp patches over partial j ranges
* Add affordances for faces collapsing to zero area: wall function clipping and ``NotWallPatch`` to exempt collapsed nodes from the wall distance calculation
* Add a soft-start reconfiguration method ``BaseSolver.soft()``

.. _v0.4.1:

0.4.1 (2026-09-10)
------------------

* Promote `cut.signed_distance` to public API
* Made performance improvements to cutting functions

0.4.0 (2026-09-01)
------------------

* Multigrid now applies a uniform coarse correction to the fine nodes, instead
  of linearly interpolating through the coarse cell centers. This is more
  stable on clustered grids.
* The equation-of-state-agnostic fluid base class is now public as ``Fluid``,
  renamed from ``_Fluid``, and carries the shared ``from_dict``/``to_dict`` and
  ``change_*`` contract.
* Trimmed the ``realgas_fit`` public surface to ``fit``, ``sample_coolprop``,
  ``FitResult`` and ``FitInfo``; ``legfit2d`` is now private, and the pure
  Legendre/coordinate helpers move to the ``ember._realgas_poly`` leaf module.

.. _v0.3.0:

0.3.0 (2026-08-31)
------------------

* Selective frequency damping is available again.
* Add ``OutletPatch.P_throttle``, the static pressure level a throttled outlet
  has been adjusted to. It is equal to the initially prescribed pressure plus the
  mass flow PID correction. Also for consistency renamed the throttle pressure
  correction from   ``P_throttle`` to  ``dP_throttle`` in ``ConvergenceHistory``.
* Delete ``Block.xlen_sq_nd`` and ``Block.conserved_cell_nd``, calculate them
  inline in the Fortran kernels instead.
* Add ``RealFluid`` real-gas equation of state and fitting module, following
  Wheeler (2024) polynomial entropy fit.
* Make ``Block.cp_nd`` a nodal array rather than a scalar, pass fields
  of viscous and thermal transport properties to the source term kernels.
* Add ``to_dict`` and ``from_dict`` to fluid classes.
* Add ``Fluid.get_kappa`` thermal conductivity to the fluid API.
* Add ``change_visc()`` to fluid clasess, returning a new instance with
  viscosity scaled up or down. Perfect gases simply alter their scalar viscosity;
  real gases carry a ``scale_visc`` factor that multiplies the true fitted viscosity.
* Exchange viscous/thermal halos via six face arrays instead of a full volume
  array.
* Run the change limiter (``Solver.dampin``) before implicit residual
  smoothing (``Solver.sf_resid``) rather than after, fused into the kernel
  already traversing the volume. IRS is linear and the limiter is nonlinear in
  a global block mean, so the two orderings do not commute: at the default
  ``sf_resid=1.0, dampin=25`` the residual differs by ~19% of the field scale,
  growing with ``sf_resid``. The converged answer is unchanged, only the path
  to it, and the fusion is worth -6% serial and -11% at 100-rank saturation.
* ``Block.scratch`` is now the sole scratch array, and all transient
  workspace for the Fortan kernels is carved out of it.
* Various performance improvements to reduce memory footprint.

.. _v0.2.0:

0.2.0 (2026-08-18)
------------------

* Renamed ``ember.set_iter`` to ``ember.set_iterative``.
* Removed ``BlockRestart`` and its helpers.
* Removed ``ember.geometry``; its functions are now private helpers of their
  callers.
* Made ``ember.struct`` and the Plot3D I/O module private.
* Removed ``Grid.apply_rotation``. It assumed a mesh topology --- that ``j=-1``
  is the casing --- of any grid handed to it, which is not ember's to assume,
  and its ``tip_gap`` and ``shroud`` row types were in any case
  indistinguishable: every wall already takes its block's ``Omega``, so
  ``tip_gap`` overrode five faces with the value they already had and left the
  casing turning with the blade. Set ``Block.Omega`` for the frame, and add a
  ``RotatingPatch`` only for a wall that is *not* at that speed.
* Pruned dead code from ``ember.util`` and made its single-caller helpers
  private.
* Replaced the reflecting mixing plane with the non-reflecting one.
* ``Solver`` is now a frozen immutable class, derive a variant with
  ``dataclasses.replace`` instead of assigning.
* Changed ``Solver`` defaults: ``cfl`` 0.4 to 5.0, ``dampin`` ``None`` to 25,
  ``sf_resid`` 0.0 to 1.0, and ``n_levels`` 0 to 3.
* ``Block.flat`` is now a property, and flattens in Fortran order.
* Split ``interp_from`` into ``Grid.interp_from_arrays`` and
  ``Grid.interp_from_grid``, and transfer primitives rather than conserved
  variables to prevent datum offset errors.
* Generalised non-reflecting patches to any surface of revolution.
* Added ``OutletPatch.Kp`` and ``OutletPatch.Ki``, exposing the throttle gains
  set by ``set_throttle``.
* Added ``InletPatch.Po``, ``InletPatch.To``, ``InletPatch.Alpha``,
  ``InletPatch.Beta`` and ``OutletPatch.P``, reading back the currently
  prescribed boundary state in physical units.
* Added ``wall_yplus`` for y+ post-processing.
* Added ``Block.memory_usage``.
* Added ``Block.freeze()``, returning an immutable copy.
* Added ``block_util.repeat_pitchwise``, viewing a periodic passage as a
  cascade. A periodic solver computes one passage, which is rarely all anyone
  wants to look at: the passage-to-passage picture is what shows a wake meeting
  the next leading edge, or a shock crossing a pitch. Returns one copy per
  passage rather than a concatenated block, and drops patches, a rotated copy
  being a view of the flow rather than a member of a connected grid.
* Added ``util.unwrap_meridional``, giving the conformal coordinate
  ``m' = int dm/r`` that a blade-to-blade view is drawn on.
* Fixed ``mix_out`` returning slightly different states for a cut and its
  k-reversed twin. The Newton loop now iterates to its fixed point instead of
  stopping at the first iterate inside ``atol``, cutting that difference from
  ~3e-4 to ~2e-6.
* Added precompiled wheels for macOS (arm64) and Windows (AMD64), alongside
  the existing Linux (x86_64) wheels.
* Fixed ``mass_average`` raising on a partial reduction. The averaging already
  honoured the ``axes`` argument, but the zero-flux guard beneath it assumed a
  scalar, so averaging over the pitch alone and keeping the span raised about
  an ambiguous truth value instead of returning a profile.
* Fixed ``matvec`` broadcast dispatch order for ``(ni,1,1)`` matrices.
* ``yaml_util`` now uses libyaml's ``CSafeLoader``/``CSafeDumper`` where
  available for speed.
* Fixed YAML being read and written in the locale's encoding rather than
  UTF-8, so a file carrying a degree sign or a non-ASCII name round-tripped
  losslessly only by coincidence of environment.
* Fixed YAML writing a ``Path`` raising ``RepresenterError`` on Windows.
* Fixed the sign of the cusp seam correction.
* Restored the smooth-then-damp order in ``update_residual``.
* Fixed the mixing-length viscosity returning ``-inf`` on flows with no
  resolved shear when built with gfortran 13.

.. _v0.1.0:

0.1.0 (2026-08-06)
------------------

* First public release on the Python Package Index.
