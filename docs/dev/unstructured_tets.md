# Plan: a minimal tetrahedral solver in the spirit of ember

The solver and the volume meshes it ran on were removed before release, in favour of
`ember.implicit_solver`. The code is last in commit 3612ada, and this is kept as a record
of what was tried.

2026-12-24. Written against commit 8a755b9. Status: phases 0 to 4 are built and
their gates pass; phase 5 has not been started. Revised the same day after a
review that ran the scheme in a throwaway numpy prototype; see "Prototype results".

The code is `ember/unstructured.py`, `ember/unstructured_solver.py` and
`_fortran/unstructured.f90`, the gates are in `tests/test_unstructured_volume.py`
and `tests/test_unstructured_solver.py`, and `tools/run_unstructured_duct.py` runs
the duct on tets, on hexes, or with the structured solver.

What was built has since moved on from the plan. The next section says how, and
wins where the rest of this document differs.

## What was built instead

### Tets: fluxes along edges, with no faces or cells

The plan forms a flow through each face, a residual in each cell and a mean at each
node: 12 faces, 6 cells and 23 cell-to-node links for every node. But a node only
needs the *sum* of the residuals round it, because it has one time step. That is
the second change above, and a hex scheme that weights each cell by its own time
step cannot do this.

In that sum the flow through every face inside the mesh that touches the node
cancels. If the flux `F` is taken as linear over each cell, what is left is

    sum_c R_c = sum over edges nm of  (F_n + F_m) . S_nm

    S_nm = sum over cells on the edge of  (A_m - A_n) / 6

with `A_n` the area, pointing out of the cell, of the face opposite node `n`. `S_nm` is
antisymmetric, so the scheme conserves. A face of area `A` on the boundary takes
`A . (F_n + (F_m + F_l)/6)` from each of its nodes `n`. There are 6 edges to a node,
so this is one two-point flux in place of two three-point ones and their sums.

`F` is ember's product of averages, now over the two ends of an edge. The mass and
pressure terms are linear and so identical to those of the cells. The rest differ at
second order inside and first at boundaries (`test_edges_match_cells`). Linearised about
uniform flow the two schemes are the same.

On hexes the sum does not reduce to edges, because the average over a quadrilateral is
not that of a linear function. They keep the faces and cells.

### Other changes

- **Hexes** are supported, `UnstructuredBlock.from_cells` taking either kind of cell.
  A mesh is all of one kind. Mixing them needs pyramids, and prisms for the walls.
- **Polar source** at the nodes, `K_n * (P - P_offset + rho*Vt**2)`, worked out every
  stage. `K_n` is what the discrete pressure terms leave of a uniform pressure, so
  that uniform pressure is in balance to round-off.
- **Rotating walls.** The projection removes the normal part of the velocity *relative*
  to the wall. The plan has the absolute one, which is wrong on a wall that faces
  theta and turns.
- **The projection may not be needed with edges.** Without it, noise on the
  9x5x5 duct at a CFL of 1 grows by over 0.5 per cent a step with the cells, and dies away
  by 0.7 per cent a step with the edges. It is kept, as only that one mesh was tried.
- **Time step** updated every 5 steps, as in the structured solver.
- **Threads.** The edge loop adds to both ends, so the nodes are cut into one part per
  thread and the edges between parts are worked out once for each side.

### Residual smoothing and multigrid

Both follow the structured solver, with its names for the settings.

- **Time step of tets** from the edges round each node and not from cells. It is the
  reciprocal of a bound on the sum over edges of `|V.S| + a|S|`, worked out from six
  numbers stored for each node (`us_timestep_tet`). Six tets to a hex leave the nodes
  where they were but shrink the cells, so the old time step was 3.7 times smaller than
  that of hexes at the same CFL. Now a CFL means about the same on both.
- **Residual smoothing** (`sf_resid`): two Jacobi sweeps over the neighbours of each
  node. Every other stage does as well as all of them.
- **Multigrid** (`n_levels`, `fac_mgrid`, `lag_mgrid`): each node takes up to seven
  neighbours that are not yet in a group, and so on with the groups. Residuals are summed over
  groups, times the reciprocal of the sum of `1/dt`, and injected. It runs at
  every stage: a numpy trial with it at the last stage only, or every other one,
  diverged. Hexes at the default CFL also diverge with it but no residual smoothing. The lagged term is that of `mg_lag.f90`.
- **Boundary nodes** must not show their residuals to their neighbours. It does not
  vanish where a boundary condition undoes what it does, and smoothing would carry it
  inside. The part normal to a wall is taken out, and inlet and outlet nodes
  keep theirs to themselves. Setting it to zero there is wrong, as they need it to
  follow the flow: that moved the pressure by up to 27 per cent of `po - p_out`.

Multigrid leaves the converged flow alone. Residual smoothing moves it, because the
filter it balances is not smoothed with it, by about as much as doubling `sf2` and
`sf4`: on tets 1.6, 0.4 and 0.09 per cent of `po - p_out` on 13x5x5, 25x9x9 and 49x17x17
nodes.

Limits on the 100k duct with `n_levels=4`: hexes run at a CFL of 2.5 with `fac_mgrid`
up to 0.3, and diverge at 0.35 or at a CFL of 2.75. Tets run at 3.5 with up to 0.35
and do not settle at 4.

### Speed

Serial, on the 1M cell duct (1 011 465 nodes), Xeon E5-2640 v3, 2026-12-24. Settled is
when the mass flow error stays within 0.05 per cent and the entropy rise within 1e-5 of
its last value.

All with RK, residual smoothing, multigrid and the same constant smoothing of the
flow, inviscid, at the best settings of a sweep on the 100k duct that also hold on this one:

| Solver | `cfl` | `sf_resid` | `n_levels` | `fac_mgrid` | us/node/step | Steps to settle | Time |
|---|---|---|---|---|---|---|---|
| Structured | 6 | 2 | 2 | 0.25 | 0.293 | 200 | 59 s |
| Tets | 3.5 | 4 | 4 | 0.35 | 0.477 | 360 | 174 s |
| Hexes | 2.5 | 4 | 4 | 0.3 | 0.499 | 380 | 192 s |

The structured solver at its own defaults takes 320 steps of 0.322, or 104 s. These
settings are near the limit: tets diverge here with `fac_mgrid=0.4`, which held
on the 100k duct.

Before residual smoothing and multigrid (commit 579ef3d) tets took 1670 steps of 0.418
at their best CFL, or 706 s, and hexes 1470 of 0.421, or 626 s. With both turned off a
step now takes 0.345 on tets and 0.384 on hexes.

The loops over neighbours are in `unstructured.c`. Edge fluxes are taken two at a time
in AVX2, and sums over neighbours in two chains. Of the 0.47 for tets the residual
is 0.18, residual smoothing 0.07 and multigrid 0.05. Serially the edge loop is limited by
arithmetic and not memory, so working through the mesh in blocks that fit in cache would
save little.

Nodes in random order made an earlier version of the edge loop 4.5 times slower, so
renumber any mesh that does not come from a structured one.

## Goal

March an inviscid flow on a tetrahedral mesh held in an `UnstructuredBlock`,
changing ember's algorithm only where tets force it. The order of one step, the
flux formula, the integrators and the separate smoothing filter all stay. Tets force
two changes: one time step factor per node, and no flow through a wall at its nodes.

The prototype is phases 0 to 5 below. It ends in a decision: go on to viscous
flow and acceleration, or stop.

### Not in the prototype

- Viscous terms, wall functions, wall distance
- Implicit residual smoothing (IRS), multigrid, full multigrid startup
- Mixing planes, non-reflecting boundaries, the throttle, periodicity
- More than one block, and joins to structured blocks
- Prisms, pyramids and hexes
- Shock-sensing (adaptive) smoothing, unless phase 5 shows a need for it (since added)

The existing solver, `Grid` and structured kernels are not edited.

## The scheme

The flow is stored at nodes and the residual at cells, as now. Subscript `c` is
a cell, `n` a node, and `N_n` the number of cells round node `n`.

### Residual

Loop over faces. The flux through a face uses the averages `residual.f90` forms,
over three nodes instead of four:

    pm = mean(Vx, Vr, r*Vt, ho, P - P_offset, r*(P - P_offset))
    mf = mean(rho*Vx, rho*Vr, rho*Vt_rel)
    mdot = mf . dA

    F = ( mdot,
          pm1*mdot + pm5*dA_x,
          pm2*mdot + pm5*dA_r,
          pm3*mdot + pm6*dA_t,
          pm4*mdot + Omega*pm6*dA_t )

The face's flux leaves one of its cells and enters the other. `R_c` is the net
inflow plus the body force, which here is only the polar source on radial
momentum:

    vol * ((P_c - P_offset) + rho_c * Vt_c**2) / r_c

### Walls: the first change

A wall face has `mf = 0` and keeps its pressure terms, as in ember today. On hexes
that is enough. On tets it is not: the velocity normal to the wall grows without
limit at the nodes where two walls meet. So also remove it at every wall node,
whenever boundary conditions are applied:

    rho*V <- rho*V - (rho*V . n) n

- `n` is the unit sum of the wall `dA` round the node, one for each wall patch.
- Where two walls meet, make the second normal orthogonal to the first, then
  remove both components.
- `rho` and `rho*e` are left alone.
- Set inlet and outlet nodes afterwards, so that they win where they meet a wall.

Hexes escape this because the normal velocity at a wall node carries almost no mass.
Every face touching the node is either the wall face, which is masked, or a face
roughly square to the wall, whose area has almost no component along the normal. The
velocity is carried along by the flow and damped by the smoothing, and nothing feeds
back on it. Splitting into tets adds diagonal faces that touch wall nodes and tilt to
the wall. The normal velocity then pushes mass through them, which changes the
pressure, which drives the velocity. The coupling is measured below; that it drives
the growth is inferred from the shape of the unstable modes and from the cure.

### March: the second change

    ember now:  dU_n = cfl * mean_c( dt_vol_c * R_c )
    tets:       dU_n = cfl * dt_vol_n * mean_c( R_c )

Why it is needed. A hex mesh has about one cell per node, so every `R_c` can go
to zero and the weights on them do not matter. A tet mesh has 5 to 6 cells per
node. The `R_c` cannot all be zero; they can only cancel round each node. With a
different `dt_vol_c` on each, the fluxes through faces shared by those cells do
not cancel, so even without smoothing the converged flow would depend on the time
step formula and would not be conservative. With one factor per node and no
smoothing, `sum_c R_c = 0` whatever its value.

Smoothing brings back a weak dependence, as it does on the structured mesh. The
march settles where the two balance:

    dt_vol_n * Rbar_n = -(sf2 and sf4 terms of the filter, without cfl)

So the converged flow does not depend on `cfl` at fixed `sf2` and `sf4`, apart from
a small splitting error. It does depend on `sf*cfl` at fixed `cfl`, and slightly on
the formula for `dt_vol_n`.

This is the cell-vertex scheme of Jameson, Baker and Weatherill (1986) reached by
way of cells. `sum_c R_c` is the net flux into the patch of cells round the node.
Keeping `R_c` costs an extra pass over going straight from faces to nodes, but
gives the body force, and later the viscous stresses, a home.

Take `dt_vol_n` as the minimum of `dt_vol_c` over the node's cells, the cautious
choice. The harmonic mean is the alternative if convergence is slow. Swapping them
moved the prototype's pressure by 0.03 per cent of `po - p_out`.

With `Rbar_n = mean_c( R_c )`, both integrators are pointwise at nodes:

    RK stage:  U = U_0 + alpha * cfl * dt_vol_n * Rbar_n
    scree:     U = U + cfl * dt_vol_n * (2*Rbar_n - Rbar_n_prev)

The increment limiter (`dampin`) acts on the nodal increment instead of the cell
increment, with the same formula.

### Cell time step

`set_timestep_sources` takes the largest spectral radius over the i, j and k
directions. The equivalent is the largest over a cell's four faces:

    dt_vol_c = 1 / max_f( |V_rel . dA_f| + a * |dA_f| )

The safe CFL number will not be the structured one and has to be measured.

### Smoothing

This is the filter as built. The first version was too strong on tets and wrong along
walls: see the end of the section.

Still a filter on the conserved variables after each step, with factors `sf2*cfl` and
`sf4*cfl`, and made to be the structured one for a wave along any mesh direction. An
edge neighbour of `n` counts only if it lies on every boundary patch that `n` lies on.
Define

    (L x)_n = mean( x at the neighbours of n that count ) - x_n
    D = d * L x                                      half a second difference

and zero at corners. Then, with sf already times cfl,

    x <- x + rate * ( sf2 * D - (2/3) * sf4 * d * L D - (sf2 + sf4/6) * off )

- **`d`, the gain.** For hexes it is the number of directions a node is free to move in: 3
  inside, 2 on one patch, 1 where two meet, 0 at a corner. For six tets cut from a hex it
  is 1.75, 1.5, 1 and 0, as 8 of the 14 neighbours inside and 4 of the 6 on a patch are off
  the row, where a hex has 2 of 6 and 2 of 4.
- **`off`, across a boundary.** The sum over the patches `n` is on of
  `x_n - 2 x_j + x_k`, with `j` the neighbour most nearly straight off the patch and `k` the one
  straight on from it. This is what the structured smoother does at its ends.
- **`rate`, the time step** over that of the structured solver at the same CFL, from the areas
  alone. The filter acts once a step, and steps on tets are 0.55 to 0.65 as long, so without it they
  would be smoothed about 1.6 times as much. It is 1 on hexes.
- **The sensor** is that of the structured solver, `sf2 = min(max(sf2 * nu(P), sf2_T * nu(T)), 0.25)`
  with `nu(Q) = |D(Q)| / (2 Q + D(Q))`, and `sf4` falls to `max(sf4 - sf2, 0)`. There is one to a
  node, not one to each direction. A node on a boundary takes that of `j` if larger.
- Defaults are those of `Solver`: `sf4 = 0.005`, `sf2 = 1`, sensor on. For constant smoothing
  set `adaptive_smoothing=False` and `sf2` to about 0.002.
- `test_smoother_matches_structured` holds both kinds of mesh to `Grid.smooth` at every node of a
  block, corners included, and `test_smoothing_rate_is_that_of_structured` holds `rate`.
- Each term alone is stable up to `sf*cfl <= 2 / lambda_max` of its own operator, which comes from
  power iteration when a march is made. Factors beyond it are refused. On small ducts:

| `lambda_max` | Tets | Hexes | Structured |
|---|---|---|---|
| Second order | 1.6 | 6.9 | 6.9 |
| Fourth order | 2.1 | 21 | 7 |

The fourth-order term on hexes is as strong as the structured one for a wave along one
direction, but not for one along three at once.

A normal shock at Mach 1.35 in a choked duct, 97 x 9 x 9, inviscid, explicit, all at defaults:

| | Structured | Hexes | Tets |
|---|---|---|---|
| Width, cells | 2.6 | 2.3 | 2.2 |
| Place against theory, cells | -1.9 | -1.9 | -1.8 |
| Loss of stagnation pressure against theory | -28% | -27% | -26% |
| Flow out over in | +0.66% | +0.65% | +0.64% |

What was wrong with the first version, `x + sf2 * d * L x - (2/3) * sf4 * L^T d^2 L x` with the `d`
of hexes:

- On tets the second-order term was 1.71 times too strong and the fourth 2.94 times.
- `L^T` gives a node on a wall the differences along the wall of the nodes above it. That is a
  second-order term of about `sf4 / 3` along every wall, which the structured filter does not have.
- Nothing smoothed a node on a wall across it in the second-order term.

Two known weaknesses. The filter is not conservative, which is also true of the
structured one. And `L` is not zero for a linear field on an irregular mesh.
Relative to cell size, that error does not shrink as the mesh is refined. The gain for tets is
that of hexes cut in six, and has not been checked on any other mesh.

## Measurements behind this plan

From a throwaway script that split `build_duct_grid` (25 x 9 x 9 nodes, uniform)
into six tets per hex:

| Quantity | Value |
|---|---|
| Tets per node | 4.6 here; tends to 6 on a large mesh |
| Faces per node | 9.5 here; tends to 12 |
| Edges per node | 6.0 here; tends to 7 |
| Cells round one node | 2 to 24 |
| Tet volume sum / hex volume sum, face-centred areas | 1 to within 1e-7 |
| Same, with today's `_get_da_tri` areas | 0.83 |
| Largest eigenvalue of `(2/3) L^T d^2 L` | 11.6 here; 12.1 on 41 x 21 x 21 nodes |
| Largest eigenvalue of `d L`, in size | 4.2 here; 4.3 on 41 x 21 x 21 nodes |

### Triangle areas must be measured from the face centre

`_get_da_tri` measures `r*theta` from the global theta origin. `dA_cross`, for
structured quads, measures it from the mean theta of the face. The two disagree in
the radial component: turning a triangle by 1 radian changes its `dA_r`, while
`dA_x` and `dA_t` stay put. The fluxes assume the face-centred form, and the volume
check above fails without it.

The volume mesh must use face-centred areas. **Change `dA_nd` for existing surface
cuts too, before phase 1.** Otherwise `boundary(label)` and the solver disagree on
the radial area of the same face. It changes public results on any triangle with
area in the theta direction, so it is its own change with its own changelog entry.
A cut with none is not affected.

### Closure

With face-centred areas, `sum_f dA` over a cell is zero to round-off in x and
theta. In r it is `vol/r` to within about 1 per cent on this mesh, and that is the
term the polar source balances. So a uniform axial flow at uniform pressure is
held exactly, but swirling flow in radial equilibrium only to truncation error, as
on the structured mesh.

### What already works on a 1D `Block`

`P_nd`, `T_nd`, `a_nd`, `conserved_nd`, `store`, `P_offset_nd` and
`update_cached_conserved` all work with shape `(n_node,)`. `update_primitive`,
`scratch`, `vol_nd` and `residual_nd` do not. The prototype can use the lazy
properties and own its scratch, so `Block` need not change.

### Prototype results

A double-precision numpy march with RK4, on ducts split into six tets per hex, with
`sf4 = 0.008` and `sf2 = 0.002`. It is not in the repository. Scree was not tried.

**Walls.** Growth per step of the least stable mode about uniform flow, at a CFL of
1 on 9 x 7 x 7 nodes:

| Mesh | Wall | Largest eigenvalue, less 1 |
|---|---|---|
| Hexes | `mf = 0` only | -0.005, stable |
| Tets | `mf = 0` only | +0.018, two unstable modes |
| Tets | `mf = 0`, and normal velocity removed at nodes | -0.004, stable |

About 80 per cent of the unstable mode lies on the ridges between walls, most of it
in the momentum normal to one of them. The growth does not go away at a lower CFL.
More smoothing can hide it: at `sf4 = 0.03` the tets are stable without the fix.

Mass residual at wall nodes per unit of wall-normal `rho*V` there, over the mean face
area, on 9 x 7 x 7 nodes:

| Mesh | Wall nodes | Ridge nodes |
|---|---|---|
| Hexes, orthogonal | 0.000 | 0.000 |
| Hexes, nodes moved up to 0.15 of a spacing | 0.013 | 0.012 |
| Tets | 0.076 | 0.052 |
| Tets, nodes moved up to 0.15 of a spacing | 0.077 | 0.058 |

With the fix, a duct with a smooth 15 per cent contraction converged at every CFL
tried, from 1 to 3, and with `sf2 = 0`.

**Time step.** Change in converged pressure, rms as a fraction of `po - p_out`, on
17 x 7 x 7 nodes:

| Change | March with `dt_vol_n` | Old cell-weighted march |
|---|---|---|
| Halve `cfl`, `sf2` and `sf4` fixed | 0.02% | |
| Halve `cfl`, `sf*cfl` fixed | 0.44% | |
| Harmonic mean for minimum | 0.03% | |
| Random factor of 0.4 to 1 on `dt_vol_c` | 0.55% | 0.44% |
| Same, filter scaled to match | 0.02% | 0.44% |

Only the last row tells the two marches apart.

**Precision.** With the state and stored arrays in single precision, the same case
stays stable and its pressure matches double precision to 2e-6 of `po - p_out`. The
change per step levels off near 2e-7, so do not ask for less.

**Refinement.** Entropy rise at the outlet, `ln(p / rho^gamma)`, which should be
zero. The finer runs were stopped before they had fully converged, so take the trend
and not the order:

| Mesh | `sf2` | 13 x 5 x 5 | 25 x 9 x 9 |
|---|---|---|---|
| Split hexes | 0.002 | 5.6e-5 | 2.6e-5 |
| Split hexes | 0 | 1.8e-5 | 1.7e-6 |
| Nodes moved at random, up to 0.15 of a spacing | 0.002 | 8.6e-5 | 3.6e-5 |
| Nodes moved at random, up to 0.15 of a spacing | 0 | 4.6e-5 | 7.1e-6 |

## Design

### Connectivity on `UnstructuredBlock`

Extend the class, as its docstring already anticipates. A surface stays valid with
no cells.

    UnstructuredBlock(nodes, i_face, i_face_cell=None, patch=None)
    UnstructuredBlock.from_tets(nodes, i_tet, patches)

| Data | Shape | Notes |
|---|---|---|
| `i_face` | (n_face, 3) | As now. Interior faces first, then boundary |
| `i_face_cell` | (n_face, 2) | Cells either side; second is -1 on a boundary |
| boundary patches | label to face indices | Every boundary face in exactly one |

Derived once, then cached read-only:

| Data | Shape | Used by |
|---|---|---|
| `i_cell_node` | (n_cell, 4) | Cell averages |
| cell to face, with sign | (n_cell, 4) | Residual gather |
| node to cell, compressed rows | 4*n_cell | Nodal sum, minimum time step |
| node to node, compressed rows | 2*n_edge | Smoother |
| `vol_nd` | (n_cell,) | Polar source |

- `dA` points out of the first cell and into the second. Set that at construction
  by testing against the opposite node; do not trust the order of the input.
- Compute geometry in double precision and store it in single, as `block.py` does.
- Node coordinates can change through `nodes`, so key cached geometry to the
  version of `x`, `r` and `t`.
- Use `int32` indices throughout. The periodic code's `int16` is too small.
- Reject: a face shared by more than two cells, a non-positive volume, an unused
  node, a boundary face with no patch or with two.
- `boundary(label)` returns one patch as a surface `UnstructuredBlock`, so
  `ember.average` gives mass flow and mixed-out averages with no new code. Those
  functions must refuse a block that has cells.

### Kernels

New file `src/ember/_fortran/unstructured.f90`. The build picks it up by itself.

| Kernel | Does |
|---|---|
| `tet_residual` | Face fluxes, then gather to cells and add the source it is given |
| `tet_timestep` | `dt_vol_c`, then the minimum to nodes, and the polar source |
| `tet_node_mean` | Mean of `R_c` round each node |
| `tet_march` | Limiter and nodal update, RK or scree |
| `tet_wall` | Remove the normal momentum at wall nodes |
| `tet_smooth` | The filter above |

Rules, from ember's existing kernels:

- `float32` throughout, with scratch passed in by the caller.
- No `block ... end block`, which makes f2py silently drop subroutines.
- Gather, do not scatter. Write all face fluxes, then let each cell sum its own
  four. No two threads write the same place, so OpenMP needs no colouring and the
  result does not depend on the thread count. It costs one `(n_face, 5)` array.
- The polar source is an array passed to `tet_residual`, not formed inside it, so that
  RK can hold it fixed between stages.
- `L^T` is not `L`: each neighbour's value is divided by the neighbour's own
  count. Test it as an adjoint.

Write each kernel in numpy first, in the test file, and keep that as the reference.

### Boundary conditions

Three simple conditions on node lists, new and separate from `ember.patch`, whose
inlet and outlet need a structured span by pitch face.

- **Inlet:** holds stagnation enthalpy, entropy and flow angles. Pressure comes
  from the interior. Then `h = h(P, s)` and `V = sqrt(2*(ho - h))`.
- **Outlet:** holds static pressure. Entropy and velocity come from the interior.
- **Slip wall:** the face mask, and no normal velocity at nodes, as described above.

Relax the inlet and outlet as the structured patches are relaxed. Both reflect
waves, so convergence will be slower and the ends should sit well away from
anything of interest. Where an inlet or outlet meets a wall, the inlet or outlet
sets the node.

### Solver

A new `TetSolver(BaseSolver)` with only the settings it honours: `n_step`,
`n_stage`, `cfl`, `sf2`, `sf4`, `dampin`, `n_step_log`, `n_step_avg`. Reusing
`Solver` would mean accepting and ignoring multigrid, IRS and the rest. Leave
`_run` alone, since it relies on `Grid` for rows, patches and history.

- `BaseSolver` also requires `soft()`: return a copy with a lower CFL and more
  smoothing.
- `ConvergenceHistory.from_grid` needs a `Grid` with rows and an outlet patch. Build
  the history directly instead, with one row, the node count and the fluid.
- `check_nan` belongs to `Grid`, so the solver needs its own.

One step, in ember's order:

1. Flush the pressure and temperature caches
2. Apply boundary conditions: walls, then inlet and outlet
3. Check for NaN and non-positive pressure
4. Update the time step and polar source
5. Form the residual and its nodal mean
6. March; RK repeats 1, 2 and 5 between stages, holding the source fixed
7. Smooth

Convergence is judged on the change in the conserved variables over a whole step,
smoothing included, and on inlet and outlet mass flow. That change is the only one of
these that goes to zero. Log `Rbar_n` away from inlet and outlet nodes too, but expect
it to level off where it balances the filter, at about 4 per cent of the mean of
`|R_c|` in the prototype. **The mean of `|R_c|` is the wrong monitor**: it does not go
to zero on tets even when the flow has converged.

## Phases

Each ends with a gate. Do not start the next until it passes.

### 0. Face-centred areas on surface cuts

Change `_get_da_tri` to measure theta from the face centre, with a changelog entry.

Gate:
- Turning a cut in theta leaves `dA` unchanged
- Any existing test whose expected value changes is explained by `dA_r` alone

### 1. Connectivity and geometry

Build the class changes and a helper that splits a structured 3D block into tets,
six per hex along a common diagonal so neighbouring hexes match.

Gate:
- Volumes sum to the structured volume to within 1e-6
- Closure is round-off in x and theta, and converges to `vol/r` in r
- Every bad mesh in the reject list raises a clear error
- Existing `tests/test_unstructured.py`, `test_cut.py` and `test_geometry.py` pass

### 2. Residual

Gate:
- Matches the numpy reference to round-off
- `sum_c R_c` equals the boundary flux plus sources, to round-off
- Uniform axial flow at uniform pressure gives zero, interior and boundary
- For a smooth non-uniform flow, `Rbar_n` per unit volume converges with refinement
- Turning the whole mesh in theta changes nothing beyond round-off

### 3. March, time step and boundary conditions

Phase 3 needs smoothing to run, so write the numpy version of phase 4 first.

Gate:
- Uniform flow stays uniform for 1000 steps, with smoothing off and on
- A small pressure pulse in a duct decays
- A CFL sweep finds the limit for RK and for scree, with smoothing on
- **No growing modes.** About uniform flow in a small duct, the largest eigenvalue of
  one whole step is no more than 1, at the default smoothing. Without the wall
  projection it is more than 1, so the test can see the fault it is there for. Run it
  on the numpy reference in double precision: differencing a step in single is too
  noisy. It is the only gate that needs double
- **Changing `cfl` with `sf2` and `sf4` held fixed** moves the converged pressure by
  less than 0.1 per cent of `po - p_out`. Do not hold `sf*cfl` fixed: that changes the
  balance with the filter and moves the answer in a correct solver
- **Perturbing `dt_vol_c` at random, with the filter at each node scaled by the change
  in its `dt_vol_n`,** moves it by less than 0.1 per cent, and by several times more
  with the old cell-weighted update. This tests the change to the march directly

### 4. Smoother

Gate:
- Matches the structured filter for a wave along any mesh direction
- Neither term is symmetric at boundaries, so allow slight growth in one step and
  require only that no eigenvalue exceeds 1
- Every node except corners is damped by the fourth-order term
- A constant field is untouched
- Error for a linear field is measured on regular and irregular meshes at three sizes.
  Loss in a smooth duct falls with refinement on both

### 5. Validation

| Case | Compare with | Accept |
|---|---|---|
| Inviscid duct | Structured solver, `inviscid=True` | Loss and mass error fall with refinement |
| Smooth converging duct | Isentropic area relation | Error falls at close to second order |
| Converging-diverging duct with shock | Quasi-1D theory and structured solver | Shock within a few cells; mass flow equal either side |
| Gmsh mesh of the duct | Split-hex result | Same trend on irregular tets |

- Run the structured cases with multigrid, IRS and adaptive smoothing off first, at
  `sf4 = 0.008` and `sf2 = 0.002`, to compare like with like, then with defaults.
- Judge second order in the smooth duct with `sf2 = 0`, then report the default too.
- The nozzle meshes do not exist yet. `plot_shocked_nozzle.py` designs an area
  distribution but never runs the solver; its areas can shape a duct mesh.
- Compare at equal node count and report cost per node per step.
- Report the mass error as measured. The fluxes conserve exactly but the filter
  and the boundary conditions do not, so it will not be round-off.

### Decision

Go on if the smooth case is close to second order, the shock is in the right place,
and the irregular mesh does not break either.

If the filter limits accuracy, move dissipation into the residual before anything
else: an edge flux scaled by the local wave speed, as Jameson does. It is
conservative, and the nodal residual then truly reaches zero.

## After the prototype

In order:

1. **Periodic boundaries.** Averaging paired nodes, as `PeriodicCommunicator` does,
   is not enough: each side has its own cell count and time step. Sum `R_c` and
   `N_n` across the pair and take the smaller `dt_vol_n`, before the update. Joins
   between blocks work the same way.
2. **IRS.** Two or three Jacobi sweeps on `Rbar_n` over edges.
3. **Viscous terms.** The velocity gradient is naturally constant in a tet. The
   wall function uses `vol/|dA|` as the cell height, but in a tet that is a third
   of it, and the velocity should come from the one node off the wall. The filter
   needs direction-dependent scaling first, or it will swamp the shear in stretched
   layers. Prism layers may be the better answer.
4. **Multigrid.** Group nodes, not cells, and sum the nodal residual. Block sums
   and injection carry over; the lagged correction must be rederived.
5. **Non-reflecting inlets and outlets,** by keeping those faces structured in span
   and pitch and mapping their nodes on to a `RevolutionPatch`.
6. **Speed.** Renumber nodes, cells and faces for locality, and support 1D blocks
   in `update_primitive`.

## Risks

| Risk | Sign | Response |
|---|---|---|
| Filter error on irregular tets | Loss does not fall with refinement | Linear-preserving weights, or dissipation in the residual |
| A wall mode the projection does not catch | Slow growth on ridges, whatever the CFL | Find the mode from the eigenvalues of one step; do not hide it with smoothing |
| Corners have no smoothing | Wiggles at corners | Average from ridge neighbours |
| Reflecting ends stop convergence | Mass flow oscillates | Longer duct, more relaxation |
| Low CFL without IRS | Thousands of steps | Accept for the prototype |
| Indirect addressing is slow | Cost per node well above structured | Renumber; judge only after phase 5 |

## Decisions

1. Change `dA_nd` to face-centred areas for existing surface cuts too: yes, first, as
   its own change with its own changelog entry.
2. Extend `UnstructuredBlock` rather than make a separate volume class, as its
   docstring says.
3. No mesh input beyond `from_tets(nodes, i_tet, patches)` in the package yet; read
   Gmsh files in the test or example.
