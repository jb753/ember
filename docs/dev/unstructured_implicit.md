# Trial: an implicit time step for the unstructured solver

2026-12-24. Status: began as a throwaway trial on tetrahedra. The step in place on a `Grid` is now `ember.implicit`: see "In the package".
It was run on top of the uncommitted unstructured solver with residual smoothing and
multigrid, described in `unstructured_tets.md`.

## Summary

- **With multigrid on the linear equations of each step, it pays.** Tuned, the 1M duct settles in
  9 steps, against 310 for explicit tets and 200 for the tuned structured solver.
- **Work to settle, us per node:** 6.2, against 148 and 59. So 24 times less than explicit
  tets and 9.5 times less than the structured solver, serial. Setting up the groups is not counted.
- On ducts that contract and swirl it takes about 20 steps to bring the pressure within 1 per cent of its
  final value and 70 to 100 for 0.1 per cent, so the gain there is smaller.
- With a single Gauss-Seidel pass in each step, the textbook LU-SGS, it did not pay: 160 steps and 314 us
  per node. The equations were solved too loosely.
- Grouping nodes along their strongest links was no better than the groups the
  solver already has, even with wall cells 156 times thinner than the core ones.
- **Still open:** it has no threads, and stores about 1.1 GB per million nodes.
- **On a compressor passage** it runs from a crude guess, but takes hundreds of steps to settle, because
  nothing in inviscid flow fixes where it leaves the round trailing edge.
- **Everything up to there is inviscid,** on both sides of each comparison.
- **Viscous terms now work in the scripts.** On a duct, loss agrees with the structured solver to between 0.1 and 1.3 per
  cent. On the compressor the implicit step runs at a CFL of 1000, but the exit angle is 0.6 degrees from the structured one at
  low smoothing. See "Viscous terms: results".
- **Tuned, the 1M viscous duct brings loss within 1 per cent in 48 steps and 30 us per node,** against 1150 and 430 for the
  structured solver, serial: 14 times less. On the compressor it is about 10 times less, to looser
  tolerances. See "Viscous terms: speed".
- **On the compressor the two solvers now agree** to 1 per cent in loss and 0.1 degrees, with no constant second-order smoothing and
  the trailing edge circle left out of the wall distance. The second changes the answer in both. Loss is within 1 per cent in 30 steps
  and 19 us per node, against 760 and 400. See "The loss and the trailing edge on the compressor".
- **The filter on tets is now the structured one,** sensor included, at the same settings. Smoothing given in
  this note before "Smoothing as the structured solver has it" is for the old filter.
- **It works on hexes too,** in as many steps as on tets, if the matrix has the links across the cells and not only
  those along the edges. See "Hexes".
- **On a turbine of one and a half stages** it takes 9 to 10 times less time than the structured solver, setting up included. A slow swing in the rotor is most of what is left,
  and damping it makes that 10 to 16 times. On 8 threads each it is 18 to 28 times: see "Threads".
  See "A turbine of one and a half stages".
- **On the viscous compressor hexes take 15 to 28 times less work than the structured solver,** with the trailing edge circle left out of the
  wall distance, and 11 to 25 times less with it in, serial, setting up not counted. See "Hexes on the compressor".
- **It works in place on a multi-block `Grid`,** with the package's own kernels for everything but the linear equations, and almost no lists of
  indices. On the compressor that is 0.63 us per node per step against 0.84, and 17 to 22 times less time than the structured solver, setting up included. See "In place on a Grid".

The sections on a single pass are kept, as they show why the solve matters. See
"Multigrid on the linear equations" for what works.

## Why try it

Tuned, and with multigrid and residual smoothing on both sides, tets take about 3 times
as long as the structured solver on the 1M duct: 1.6 times the cost per step and 1.8
times the steps. The extra steps largely go away on a uniform 100k mesh (320 to 340 for
all three solvers), which points to the thin cells at walls. An explicit step is limited
there by sound crossing the cell, whatever the flow is doing.

## The scheme

### Equation

For node `i` with neighbours `j`, solve for the change `dU`:

    (1/(cfl*dt_i) + |A|_i) dU_i  =  R_i + sum_j ( A_j.S_ij + |A|_ij ) dU_j

- `R_i` is the nodal residual the explicit solver already forms, plus dissipation.
- `dt_i` is the present nodal time step, over volume.
- `S_ij` is the edge area, pointing into `i`, as `us_residual_tet` has it (half the
  usual area, since the flux there is a sum over the two ends and not a mean).
- `A_j.S_ij dU_j` is the linearised flux. It is worked out directly from `dU_j` and
  no matrix is stored.
- `|A|_ij` is first-order upwind dissipation, in the implicit side only. `|A|_i` is its
  sum over the edges at `i`.

At convergence `dU = 0`, so the answer depends on `R` alone and not on anything in the
implicit side. The approximations there change the speed and stability only.

### Solution

One symmetric Gauss-Seidel pass: forwards through the nodes using neighbours already
updated, then backwards. The forward pass keeps its sum over lower neighbours for the
backward pass, which then only visits the upper ones. For a single pass that is exact,
and halved the cost.

The pass replaces residual smoothing. It runs once for each Runge-Kutta stage:

    U_k = U_0 + alpha_k * dU(R(U_{k-1}))

with 1 stage, 2 (`alpha` 0.5, 1) or 3 (0.15, 0.4, 1). The increment limiter `dampin` is
kept.

### Dissipation in the residual

The filter that runs after each explicit step has strength `sf*cfl`, and would amplify
at a high CFL. Instead, the change `delta` that the filter would make is worked out at the
start of the step, and `delta/(cfl*dt_i)` is added to the residual of every stage.

This was tested first by itself, with the explicit solver. Shift in converged pressure
when residual smoothing and multigrid are turned on, rms over `po - p_out`, on 25x9x9
nodes:

| | Tets | Hexes |
|---|---|---|
| Filter after the step, as now | 0.42% | 0.048% |
| In the residual, before smoothing and multigrid | 0.005% | 0.004% |
| In the residual, after them | 0.50% | 0.039% |

So it is worth having even without the implicit step: the converged flow stops depending
on residual smoothing. With both turned off, the answer moves by 0.16 per cent on tets
and 0.023 on hexes from today's. Steps on the 100k duct went from 250 to 310 on tets, in
one run at a CFL of 3.5, and from 260 to 250 on hexes.

### A speed for each wave

The first version had the dissipation of a sound wave for everything: a single number,
`|V.S| + a|S|`, per edge. It was stable at a CFL of 1000 but nothing settled in 200 to 300
steps. Solving harder did not help: 20 passes a step had not settled in 90
steps, so the approximation was at fault and not the solution of it.

Entropy and shear errors only drift with the flow, at `V.S`. In a thin wall cell
`a|S|` is far larger, and damping them at that rate stops them moving. So `|A|` is now the
full matrix `|A| = R |lambda| R^-1`, with entropy and shear at `|V.S|` and sound at
`|V.S| +- a|S|`:

- Off the diagonal it is applied directly to `dU_j`, storing nothing.
- On the diagonal it is a 5x5 block per node, inverted when the time step is updated,
  every 5 steps.
- The entropy and shear speeds are kept above a floor, `ef` times the fastest speed.
  Without one, nothing on the implicit side covers the explicit dissipation in the
  residual.

Lowering the floor from 1 to 0.05 is what made it fast. At 0.02 it settled too, but with a
residual change of 2e-3 at the end rather than 2e-6, so it is close to unstable.

### Boundaries

- **Walls:** the wall-normal part of `dU` is projected out inside the pass.
- **Inlets and outlets:** their nodes solve for their own `dU`, but neighbours see
  zero, as the boundary condition overwrites part of it.
- **No dissipation for boundary faces.** The first version added `a|S|` of the
  boundary faces to the diagonal of their nodes. That repeated the mistake above, in
  the thinnest cells: the entropy rise crept towards its final value over hundreds of
  steps. Removing the term cured it.

### Multigrid

The present groups and coarse correction are used unchanged, added to the residual
before the pass. The lagged correction is off, as it exists to cancel what the filter
leaves in the residual, and there is no longer any.

Taking one stage with multigrid was poor: it diverged with the scalar dissipation at
`fac_mgrid=0.35`, and with the matrix one at 0.1 the change per step stalled at 6e-4. Two or
three stages were well behaved at 0.25 to 0.35.

## Results

### 100k duct

92 625 nodes, tets, inviscid, `sf4=0.008`, `sf2=0.002`. Settled is when the mass
flow error stays within 0.05 per cent and the entropy rise within 1.2e-5 of 3e-6, the value the
explicit solver converges to on a 20k duct. Records are every 10 steps.

| Solver | CFL | Stages | Multigrid | Steps | us/node/step | us/node in total |
|---|---|---|---|---|---|---|
| Structured, tuned | 6 | 4 | yes | 180 | 0.293 | 53 |
| Tets today, tuned | 3.5 | 4 | yes | 260 | 0.477 | 124 |
| Implicit tets | 30 | 1 | no | 140 | 1.18 | 165 |
| Implicit tets | 100 | 1 | no | 90 | 1.2 | 108 |
| Implicit tets | 1000 | 1 | no | 80 | 1.19 | 95 |
| Implicit tets | 100 | 2 | yes, 0.25 | 40 | 2.05 | 82 |
| Implicit tets | 100 | 3 | yes, 0.35 | 30 | 2.85 | 86 |

All implicit rows have `ef=0.05`. At a CFL of 10 it had not settled in 200 steps. With
`ef=0.1` the CFL 100 single stage took 110.

The costs are not like for like. The first two were timed on the 1M duct on a quiet
machine. The implicit ones were timed at 100k on a machine running other jobs, and include
numpy work in every step that kernels would remove. The cost of the 90-step run was not
timed itself; it does the same work as the two either side of it.

### The converged flow is the same

On a 20k duct, marching on from the converged explicit flow with the implicit solver
moved the pressure by 3e-5 of `po - p_out`, rms. That was with the old boundary term, which
cannot change the converged answer. In both cases the dissipation was in the residual.

### Checks on the linearisation

Against finite differences of the real residual, about a uniform swirling flow in a rotating
frame, at nodes off the boundary: 1 to 3 per cent on mass and momentum, 10 per cent on
energy. The energy figure has not been explained. It cannot change the converged flow, but may
cost some speed.

### 1M duct

991 k nodes, 273x65x57. None settled:

| CFL | `ef` | Stages | Multigrid | Steps run | Mass error at the end | us/node in total |
|---|---|---|---|---|---|---|
| 100 | 0.1 | 1 | no | 300 | 5e-4 | 343 |
| 100 | 0.05 | 1 | no | 300 | 4e-4 | 347 |
| 1000 | 0.05 | 1 | no | 300 | -6e-4 | 350 |
| 100 | 0.05 | 2 | yes, 0.25 | 200 | -6e-4 | 398 |
| 100 | 0.1 | 3 | yes, 0.35 | 140 | 1e-3 | 391 |

To beat: 360 steps and 172 us per node for tets today, 200 steps and 59 for the tuned
structured solver. The entropy rise was inside its tolerance at the end of all five, so it is the mass flow that
had not settled. An error under 5e-4 at one moment does not count, as it was still swinging.

At the costs per step hoped for below (0.66, 1.32 and 1.77), the steps already run come to
198, 264 and 248 us per node. That is still more than today's tets.

### The swing in mass flow

Looked at on a 151k duct with 241 nodes along the flow and 25x25 across, which shows the same
thing. Mass flow error, in units of 1e-3, one stage unless stated:

| Case | First trough | Next peak | Steps between zero crossings |
|---|---|---|---|
| 1 pass, CFL 100 | -6.2 | not reached in 170 | about 95 |
| 1 pass, CFL 1000 | -6.3 | not reached in 170 | about 90 |
| 2 passes, CFL 100 | -6.4 | 4.5 | about 50 |
| 4 passes, CFL 1000 | -5.5 | 4.2 | about 25 |
| 2 stages and multigrid, CFL 100 | -5.6 | 3.6 | about 33 |

- Ten times the CFL changes little; each doubling of the passes about halves the period. So
  the pressure change travels a set distance per pass.
- A likely reason is the wall clustering again. The diagonal of a node adds up all its
  edges, and in a thin cell those off the wall swamp those along the flow, so the streamwise
  neighbours count for little in any one pass. This has not been tested.
- A few more passes cost about as much as they save.

### Solving each step almost fully

A 70k duct with 241 nodes along the flow and 17x17 across, one stage, no multigrid, non-reflecting
ends:

| Passes | CFL | `sig` | Steps run | Result |
|---|---|---|---|---|
| 1 | 1000 | 0.03 | 400 | Mass flow error still swinging by 1e-3 |
| 40 | 1000 | 0.3 | 21 | Mass flow error below 5e-4 from step 14, entropy rise 4e-5 at step 18 |
| 40 | 1e5 | 1 | 21 | Mass flow error below 5e-4 from step 16, entropy rise 4e-5 at step 18 |

- So with one pass the CFL of 1000 is mostly in name only.
- The entropy was not yet in tolerance (1.5e-5) when the 40-pass runs ended, so the steps to settle are
  over 20, not 14. About 25 is a guess.
- The pull `sig` differs between the rows, as a sensible value per step depends on how many
  steps there are. At one pass on the 151k duct it did not account for anything like this difference.
- 40 passes cost 58 us per node per step, so this shows what is possible and is not a method.

### Boundaries that do not reflect

`Inlet` takes its pressure from the flow and `Outlet` holds its pressure fixed, so both
reflect. The structured solver's are non-reflecting, so the comparisons between
the two have not been like for like in this. The inlet's own relaxation factor, from 0.1 to 1, made little difference.

The trial version is one-dimensional at each node. The outgoing wave comes from the flow, and the
incoming one is zero but for a pull towards the target, a fraction `sig` of the error per step.
Same 151k duct:

| Case | `sig` | First trough | Next peak | Next trough |
|---|---|---|---|---|
| 2 stages and multigrid | reflecting | -5.6 | 3.6 | -2.4 |
| | 0.3 | -5.3 | 3.9 | -2.3 |
| | 0.1 | -5.1 | 2.9 | -1.4 |
| | 0.03 | -3.3 | 0.7 | |
| Explicit, CFL 2.5 | reflecting | -4.6 | 4.3 | -2.6 |
| | 0.1 | -5.0 | 4.4 | -2.7 |
| | 0.03 | -4.9 | 2.4 | -1.4 |

- A weak pull is needed; at 0.3 it is no better than reflecting.
- It does not stop the swing. The first trough is there in every case, and the
  weak pull itself takes time to bring the mean to its target.
- It helps the explicit solver too, so it is worth having on its own account.

On the 1M duct, with `sig=0.03` and dissipation in the residual for both:

| Solver | Steps to settle | us/node/step | us/node in total |
|---|---|---|---|
| Explicit tets, CFL 3.5, multigrid 0.35 | 310 | 0.477 | 148 |
| Implicit tets, CFL 100, 2 stages, multigrid 0.25 | 160 | 1.96 | 314 |

- Reflecting, today's tets took 360, and the implicit case had not settled in 200. The 360 had
  the filter after the step, so not all of the change to 310 need be the boundaries.
- The explicit cost is that of the package; in the trial script it was 0.573. At the 1.32 hoped
  for below, the implicit total would be 211, still more than explicit.

## Multigrid on the linear equations

### Method

One stage a step, and the existing multigrid off. The equations `A dU = R` of the step are
solved by V-cycles:

1. One forward Gauss-Seidel sweep from zero
2. What is left of the equations is summed over groups of nodes
3. The same on the groups, and groups of those, down to under 60 or until grouping stalls
4. The coarse change is added to every node of its group, unscaled
5. One backward sweep

The 5x5 blocks are stored, on every edge as well as every node, and worked out
every 5 steps. A coarse block is the sum of the fine ones between two groups, so nothing is
modelled again on the coarse levels. Slip walls are projected out of the blocks. Inlet
and outlet nodes are left out of the groups, and other nodes see no change there.

Storing the blocks also made the sweeps cheaper. A whole cycle costs 0.65 us per node, less
than one pass of the version that worked them out as it went.

### How many cycles

Duct of 70k nodes, 241 along the flow, CFL 1000, `sig=0.1`. Steps are recorded every 2:

| Solve in each step | Steps to settle | Left of the equations after it |
|---|---|---|
| 1 pass | not in 60 | |
| 40 passes | 14 | |
| 1 cycle | 12 | 0.08 to 0.1 |
| 2 cycles | 10 | 0.02 |
| 8 cycles | 10 | 0.0002 |

- One cycle is enough. After two, the solve is no longer what limits it.
- It is not sensitive: CFL 1e4, `ef` from 0.02 to 0.1, `sig` from 0.03 to 0.3 and blocks renewed every 1 to
  20 steps all took 8 to 10 steps with 2 cycles. CFL 100 took 30.
- Scaling the coarse change up by 1.5 diverged on the first step. Visiting the coarse levels twice
  took 10 steps for 12.

### 1M duct

| Solver | Steps | us/node in total |
|---|---|---|
| Implicit, 1 cycle, groups as now | **14** | **27** |
| Implicit, 1 cycle, strongest links | 16 | 35 |
| Structured, tuned | 200 | 59 |
| Explicit tets, non-reflecting ends | 310 | 148 |

The 27 is 0.89 a step and 4.9 for each of 3 builds of the blocks. The builds are over half of it, and are
plain scalar code. With 2 runs on the machine at once.

### Grouping for stretched meshes

"Strongest links" pairs each node with the free neighbour it shares most area with (times wave
speed), three times over, so that groups form across thin cells by themselves. "As now" is the
greedy grouping in the package, which does not look at cell shape. 105k nodes, 97x33x33,
one cycle:

| Thickest cell over thinnest | Explicit | As now | Strongest links | As now, shuffled | Strongest links, shuffled |
|---|---|---|---|---|---|
| 2 | 170 | | | 16 | 16 |
| 15 | 330 | 12 | 14 | 16 | 16 |
| 156 | 480 | 14 | 16 | 18 | 18 |

- Stretching slows the explicit solver nearly three times and hardly touches the implicit one.
- The new grouping gives no gain, and its coarse levels stop shrinking at 3000 to 5000 groups.
  So there is no reason to change the groups.
- Shuffled is with the nodes in random order. That costs a few steps, so the result does not
  rest on the structured numbering. Each step was about 1.5 times dearer.
- The thinnest cells here are 34 times longer than thick. At y+ of 1 it would be far more, and
  viscous terms add links across the cells, so grouping may matter there.

### Ducts with something in them

Those of the tests, with the outer wall drawn in, 49x17x17. Steps until the pressure stays within 1 and 0.1 per cent of
`po - p_out`, rms, of its final value:

| Duct | Explicit, 1% | Explicit, 0.1% | Implicit, 1% | Implicit, 0.1% |
|---|---|---|---|---|
| Drawn in 10% | 250 | 620 | 7 | 66 |
| Drawn in 15%, swirl, rotating | 360 | 750 | 24 | 97 |
| The same, `sig=0.3` | 360 | 750 | 21 | 54 |

- The explicit solver was at a CFL of 2.5, which is not its best.
- The last tenth of a per cent is slow. Neither more cycles nor renewing the blocks every step
  helps, but `sig` does, so some of it is the inlet and outlet. The rest may be that the
  implicit side is first order and the residual second.
- **The converged flows differ slightly**, by 0.06 to 0.15 per cent rms, whatever the
  number of cycles. On the 10 per cent duct twice the nodes along the flow took it from 0.07 to
  0.02. It is a wave along the duct with no mean. The likely cause is at the inlet and outlet: what
  the characteristic condition takes from the flow is part of `dU` there, and that is
  mixed by the 5x5 block. This has not been proved.

## Tuning, serial

1M duct, us per node:

| | Before | Tuned |
|---|---|---|
| Building the blocks, each time | 4.9 | 1.7 |
| One cycle | 0.65 | 0.31 |
| Rest of the step | 0.24 | 0.13 |
| Builds needed | 3 | 1 |
| Steps | 14 | 9 |
| **To settle** | **27** | **6.2** |

- **Fine blocks are not stored.** Each is a multiple of the identity plus two outer products,
  so 8 numbers an edge do in place of 25, for the same result to round-off. The coarse ones are still stored.
- **Diagonal blocks and coarse sums** come from 11 sums over the edges of a node, expanded to 5x5 once
  for each block they go to.
- **Edges below and above each node are stored apart**, as the first sweep needs only the
  lower ones and the residual after it only the upper. Backward sweeps go backwards
  through the edges too, for the prefetcher.
- **One build is enough** on the straight duct and on the contracting one, where renewing the blocks every
  5 steps gained nothing. A flow that starts further from its answer may need more.
- **`sig=0.3`** in place of 0.1. The inlet and outlet had been what limited the steps. A `sig` of 1 is no better.
- The damping of the change now uses the mean change of the same step and not the last.

Tried and dropped: taking the neighbour just updated first, and shuffles in registers in place of
a store. Both were slower. What is left is spread evenly, about 0.31 for the cycle, 0.075 for the filter and
0.045 for the residual, so there is little more to gain in the kernels.

Contracting duct with swirl, rotation and an uneven mesh, 49x17x17, steps until the pressure stays within 1 and 0.1 per cent:

| `sig` | Builds | CFL | 1% | 0.1% |
|---|---|---|---|---|
| 0.1 | every 5 | 1000 | 23 | 98 |
| 0.1 | once | 1000 | 24 | 93 |
| 0.3 | every 5 | 1000 | 20 | 78 |
| 0.3 | every 20 | 1000 | 21 | 68 |
| 1 | every 5 | 1000 | 19 | 77 |
| 0.3 | every 5 | 1e4 | 19 | 81 |
| 0.3 | every 5 | 100 | 35 | 72 |

The slow last part is not from the solve, the CFL or the age of the blocks. Less damping on the implicit side
helps some: see the next section.

## A compressor passage

The mesh here is from the first design iteration of a trial run of turbigen's example, one that diverged with a stronger
multigrid. Only its mesh and outlet pressure were used. The viscous runs below are on the settled design.

turbigen's `compressor_cascade` example: an O block round the blade and H blocks, 230 724 nodes, inlet Mach number
0.5 at 51.6 degrees, slip hub and casing, y+ mesh with a round trailing edge. Run inviscid from a guess linear in
x. As tets it has 220 099 nodes and 1.22M cells, periodic and block joins merged.

- **Implicit runs from the crude guess at a CFL of 1000.** Explicit tets diverged at step 189
  at the trailing edge with a CFL of 2.5 and `fac_mgrid` 0.25. At 2 and 0.15 they ran, but the
  mass flows in and out still differed by up to 1 per cent after 600 steps.
- **The settling test used on the ducts misleads here.** Mass in and out agree to 0.1 per cent by about 60
  steps, but the level creeps from 190 to 207 kg/s over the next 900 and the exit angle from 34.9 to 30.9 degrees.

### What the slow error is

Not short waves everywhere, as had been guessed. It is a smooth change of blade loading, two thirds of it in
the pressure upstream, with its largest values at the trailing edge. Nothing in
inviscid flow says where it should leave a round edge, and what does so here, numerical dissipation, acts slowly.

Tested by holding the flow within 1.5 mm of one edge of the blade at its final values, 0.05 per cent of the volume, and
starting the rest from the guess:

| Held | Pressure error after 40 | 60 | 100 | 150 steps |
|---|---|---|---|---|
| Nothing | 15.6% | 12.6% | 8.8% | 6.2% |
| Leading edge | 14.9% | 12.3% | 6.0% | 1.7% |
| Trailing edge | 5.1% | 2.7% | 0.7% | 0.3% |

rms over inlet dynamic head. So the solver is fast for all but the trailing edge. A viscous flow separates there at a
place that is set, and a sharp edge has no such freedom, so neither should have this
tail. An inviscid run on a round trailing edge is not a fair test of a solver, and this one is kept only for
what it showed about the cause. With viscous terms most of the tail goes: see below.

### Less damping on the implicit side, and Anderson acceleration

Steps until the mass flow stays within a fraction of its estimated end, 207.0:

| | 5% | 2% | 1% | 0.5% |
|---|---|---|---|---|
| `w` 1 | 100 | 330 | 610 | not in 890 |
| `w` 0.7 | 70 | 200 | 320 | 460 |
| `w` 0.7, Anderson over 5 steps from 25 | 70 | 120 | 170 | 210 |

- `w` of 0.5 and below diverges on the first step here. On the contracting duct 0.8 takes 68 steps to 0.1 per
  cent and 0.7 takes 58, against 78 at 1, but 0.6 diverges. So 0.8 is about as low as is safe.
- Anderson costs 2.3 times as much a step in numpy, with inner products and history that kernels would do for far less.

## Plan for the viscous terms

Steps 1 to 5 have been done: see the results after this. The aim is the model the structured solver has, on tets, in the trial scripts, so that the two can be
compared on a viscous duct and on the compressor passage. It also settles whether the slow
tail there goes once the flow separates from the trailing edge.

### The model, as in the structured solver

- Mixing length, `mu_t = rho (0.41 d)^2 |vorticity|`, with `d` the wall distance and no damping near the wall,
  capped at 3000 times the laminar viscosity. Turbulent Prandtl number 1.
- Wall function at no-slip walls, from the Reynolds number on the height of the wall cell. Velocity at the wall
  nodes is left free to slip. Walls are adiabatic.
- Valid for y+ of about 30 to 100. The compressor mesh is at roughly 40 to 60, taking 200 m/s and a
  friction coefficient of 0.004.

Copy it as it is, quirks included, or the comparison means nothing. One to know of: its normal stresses are
`mu dVx/dx` and so on, without the factor of 2 or the divergence term. That is harmless in thin
layers. Whether to correct it is a question for both solvers, later.

### On tets

**Gradient.** Constant in a cell. With `S_a` the outward area of the face opposite node `a`, less the mean of the
four, and `V` the volume,

    grad(f) = -sum_a S_a f_a / (3 V)

The mean is taken off because radial areas do not sum to zero in polar coordinates. Without it a uniform
field would have a gradient, and the forces below would not cancel.
Then strain, vorticity, `mu_t`, stress `tau` and heat flux `q`, all once per cell.

**Force on the nodes.** Each cell gives node `a` of its four

    R_a += 4 (tau . S_a) / 3          energy: 4 ((V . tau - q) . S_a) / 3

- This is the standard linear finite element form. The 4 matches the inviscid residual, which is a sum over
  whole cells and so 4 times the usual one. The four parts cancel, so it conserves. The
  radial equation also has a hoop stress, which the structured solver leaves out
- Copying the structured solver instead, with stresses averaged on faces and each cell's residual shared equally,
  would reach neighbours of neighbours and could miss node-to-node ripples
- `V` here is the absolute velocity, for the work, and angular momentum takes the mean radius of the cell

**Walls.** Every wall face has one cell, with one node off the wall.

- Height `3 V / |S|`, which is the true distance to that node and the same length as `vol/|dA|` in a hex.
  Velocity from that node. Then the same friction law
- Each of the three wall nodes takes `4/3` of the face's drag, as for pressure
- No heat flux, and no work unless the wall turns. Slip walls need no code at all

**Wall distance.** Take the one the structured grid already has, and carry it through the
converter, so that both solvers use the same. Periodic neighbours are then already dealt with.

### On the implicit side

- **Is it needed?** On the compressor's wall cells `mu_t / rho` over the cell height is about 0.011 of the
  speed of sound (same estimate). So explicit steps are not limited by it there, but at a CFL of 1000 the viscous change in a step
  would be about 10 times too large if nothing held it back. The floor on the shear speed, 0.05, is about 5
  times larger than that and may do so at the wall. Further out and in the wake `mu_t` is larger and it may not.
- **First try without,** as it costs nothing.
- **Then a number per edge,** `k_ab = -4 (mu + mu_t) S_a . S_b / (9 V rho)` summed over the cells at the edge, added to `al` in the
  tuned kernel and to the diagonal. No more storage per edge and hardly any time. It wrongly
  spreads density too, but only on the implicit side, so the converged answer is unchanged.
- Clip `k_ab` at zero there. On the compressor 30 per cent of edges have it negative, though they add up to only
  3 per cent of the positive ones.
- Put the wall drag, `rho V cf / 2` times area, on the diagonal of wall nodes.
- `mu_t` is frozen in the blocks. They are now kept 20 steps or more, which may be too long.

### Steps

Each has a test, and is a point at which to stop.

| | Do | Passes if |
|---|---|---|
| 1 | Viscous residual in C, `visc.c`, beside a plain numpy version | Linear fields give exact gradients. Uniform flow gives zero. Parts cancel. The shear and conduction cases of `tests/test_viscous_stress_scale.py` come within 1% |
| 2 | Wall function and wall distance | Same drag as the structured solver on one frozen flow, to a few per cent |
| 3 | Viscous duct, explicit tets against structured at the same nodes, `inviscid=False` | Loss and velocity profile approach each other on refinement |
| 4 | Implicit on that duct, without viscous blocks, then with | Same answer as explicit. Steps to 1% and 0.1% no more than twice the inviscid ones |
| 5 | Compressor passage, implicit against structured, both viscous | Loss and exit angle agree within a set margin, and the slow tail has gone |
| 6 | Tune, then the 1M viscous duct, serial, each solver at its best | A figure for work to settle that can be quoted |

For step 5 set the margin first, from how much the structured result itself changes with the mesh. The case is
designed around a loss coefficient of 0.0030. The structured solver has to be run again, as the settled run keeps no
mesh. Hub and casing stay slip walls, as in the example.

Judge settling by mass flow level, loss and exit angle, not by mass in against mass out, which misled on the
inviscid passage.

### What could go wrong

- **Dissipation swamps the shear.** The likeliest, and it would show as too much loss. The filter smooths
  as hard across a thin layer as along it. Halve `sf4` in step 3 and see if loss moves. If it does,
  scale it by direction, or put it in the residual as an edge flux with a speed per wave.
- **Ripples in the wall layer.** The cells of one split hex have mean wall distances of a quarter,
  a half and three quarters of the layer, so `mu_t` there differs by 9 times from one to the next. If it shows, average
  `d` or `mu_t` over the nodes first.
- **The linear solve slows down.** Wall cells on the blade are about 40 times longer than high. Grouping by strongest
  links did not help the inviscid flow, but viscous links across the layer are stronger. Try it again.
- **Cost.** There are 5.6 cells per node, and this brings back a loop over cells, which the inviscid scheme
  avoids. The implicit march does it once a step, RK4 with the stresses held for the step also once. If it costs
  too much, hold `mu_t` a few steps, or keep only the edge part, `k_ab (V_b - V_a)`, in the edge loop.
- **It separates and never settles.** Then compare averages, and run the structured solver the same way.

If the tail is still there after step 5, the choices are the same blade with a sharp trailing edge, to tell the
solver from the flow, and Anderson acceleration.

## Viscous terms: results

`visc.c` and `visc.py`, held for the step, on both marches. All steps below are at a CFL of 1000 unless said.

### Checks

- **Residual.** Gradients of linear fields are exact to round-off, uniform flow gives nothing, forces cancel, and C agrees with
  numpy to 4e-6. The shear and conduction cases match on a regular mesh. On a jittered one they do not match node by node, as
  finite elements need not, but weighted by a smooth function the error is 5, 0.8 and 0.08 per cent on refinement.
- **Wall function.** On one frozen boundary layer, drag within 0.1 per cent of the structured solver. Forces further than three
  nodes off the wall are the same to the digits printed.

### Smoothing has to be scaled for tets

At equal `sf2` and `sf4` tets lost up to 36 per cent more. Nearly all of it was `sf2`.

- Of the 14 neighbours of a node in split hexes 8 are off the wall-parallel plane, against 2 of 6 in hexes. So
  the second difference across a layer is 12/7 times as strong, and the fourth is the square of that
- `sf4 = 0.0027` on tets is then like 0.008 on hexes. Keep `sf2` at 20 per cent of `sf4` on both

| Cells across the duct | Loss, tets, 0.0027 and 0.00054 | Loss, structured, 0.008 and 0.0016 |
|---|---|---|
| 16 | 0.0548 | 0.0541 |
| 32 | 0.0554 | 0.0549 |
| 64 | 0.0548 | 0.0547 |

y+ of 40 throughout, all four walls with no slip. Explicit tets give 0.0549 on the first mesh.

### The implicit side

- **`w` has to be 1.** At 0.8, which was safe for inviscid flow, a mode grew slowly and spoilt the loss after 60 to 100 steps.
- **Viscous links in the matrix are not needed** with `w` at 1. Leaving them out gave the same answers, in
  no more steps. The floor on the shear speed seems to be enough. But they are needed if the viscous force is held for
  more than a step: see the next section.
- If they are put in, use twice `mu_t`. The stress goes as the square of the shear, so that is its slope, and long steps
  with `mu_t` itself overshoot.
- Steps to bring duct loss within 1 and 0.1 per cent, 64 cells: 23 and 83, against 1400 and 2100 for the structured solver.

### Compressor passage

The settled design, rebuilt from turbigen's configuration: 235 280 nodes, 1.25M tets, both solvers from
turbigen's own first guess.

| | Flow, kg/s | Exit angle | Loss, `T ds/U^2` |
|---|---|---|---|
| Structured, its defaults | 169.70 | 37.57 | 0.00426 |
| Structured, constant 0.008 and 0.0016 | 169.09 | 37.77 | 0.00452 |
| Structured, constant 0.0027 and 0.00054 | 169.37 | 37.71 | 0.00427 |
| Tets, 0.0027 and 0.00054 | 170.70 | 37.13 | 0.00465 |
| The same, explicit, 2500 steps | 170.98 | 37.02 | 0.00463 |
| Tets, 0.008 and 0.0016 | 169.46 | 37.57 | 0.00499 |

- **The test for step 5 is only partly passed.** The structured solver itself moves by 0.4 per cent in flow, 0.2 degrees and 6 per
  cent in loss with its smoothing. At the smoothing that matched on the duct, tets are outside that: 0.6 per cent
  more flow, 0.4 degrees less exit angle and 3 per cent more loss than the nearest of the structured runs.
- **It is not the implicit step.** Explicit tets go to nearly the same answer, and implicit was still creeping towards it. So it
  comes from the scheme on tets, or its viscous terms.
- **Later work found that most of the loss difference is smoothing, not the trailing edge.** See "The loss and the trailing edge on the
  compressor".
- **The difference is at the trailing edge.** After 100 steps blade pressure agreed to 0.23 per cent of inlet
  head over the middle, but was 2 per cent out at the nose and 5 at the tail. The exit angle follows where the flow leaves the round edge.
- **Most of the slow tail is gone, not all.** From step 40 the exit angle moves 0.7 degrees and the flow 0.8 per cent, and by step 500 it has nearly
  stopped. Inviscid on the same mesh the flow was still climbing at step 400, 7 per cent up on step 34. At the higher smoothing it settles by step 135.

Serial work until flow stays within 0.1 per cent, angle within 0.1 degrees and loss within 1 per cent of their ends:

| | Steps | us per node per step | us per node |
|---|---|---|---|
| Structured, defaults | 1200 | 0.57 | 690 |
| Structured, constant 0.008 and 0.0016 | 1000 | 0.57 | 570 |
| Tets, 0.0027 and 0.00054 | 310 | 1.6 | 490 |
| The same, explicit | 1670 | 1.5 | 2500 |
| Tets, 0.008 and 0.0016 | 135 | 1.6 | 210 |

- So 1.4 to 2.7 times less work, not the 9.5 of the inviscid duct. Structured steps were read every 50.
- In the structured solver it is loss that is slow. By flow and angle alone it settles in 350 steps, 200 us per node, and the implicit
  step gains little or nothing.
- Half of the implicit step, 0.75 us per node, is the viscous pass, which has not been tuned at all. Blocks were rebuilt every 5 steps; every 20 saves another 0.3.

## Viscous terms: speed

The differences in results are accepted for now, and will be looked into later. This is about time only.

### A step

| us per node per step, serial, compressor | Before | After |
|---|---|---|
| Viscous pass | 0.75 | 0.14, or about 0.05 held for 3 steps |
| Linear solve | 0.30 | 0.30 to 0.33 |
| Filter, residual, the rest | 0.14 | 0.14 |
| Rebuilding blocks | 0.3 every 5 steps | 0.07 every 20 |
| Whole step | 1.3 to 1.6 | 0.63 |

- The viscous kernel now takes eight cells at a time in vector code, with cells sorted by node. It was 5 times slower as the compiler
  left it. Same answers.
- **Holding the viscous force** for 2, 3 or 5 steps is stable at a CFL of 1000, but only with the viscous links in the matrix. Without
  them it diverged by step 30. It is refreshed every step for the first 5. The structured scree march does the same every 5 steps.

### Multigrid

What one cycle leaves of the linear residual on the compressor, once settled into a rate:

| | Rate per cycle | Work | Rate per unit of work |
|---|---|---|---|
| V-cycle | 0.75 | 1.15 | 0.78 |
| W-cycle | 0.6 | 1.34 | 0.68 |
| Two sweeps each way | 0.58 | 1.91 | 0.75 |
| Groups by strongest links, of 8 | 0.79 | 1.14 | 0.80 |
| The same, of 4, W-cycle | 0.55 | 2.05 | 0.75 |

- **A W-cycle is best,** and visiting the first coarse level only once (`gam=2, gam1=1`) does as well in the march for no more time than a V-cycle.
- It gets flow and loss close in 10 to 15 steps, where a V-cycle takes 20 to 50.
- Solving the equations better still, with 2 cycles, did not help. Nor did Anderson acceleration, unlike in inviscid flow.

### The slow remainder

After about 100 steps two thirds or more of the change left is in 1 per cent of the nodes: on the blade wall near the trailing
edge, creeping upstream by about a cell in 100 steps. It is worth 0.1 to 0.3 per cent in flow and 0.1 to 0.3 degrees
at `sf4 = 0.008`, but 0.8 per cent and 0.65 degrees at 0.0027. No setting of the solver removed it: CFL, `ef`,
cycles, inlet and outlet pull. It is the flow round the trailing edge: see "The loss and the trailing edge on the compressor".

### Result

`gam=2, gam1=1, vevery=3, vstart=5, builds=(0, 5, 20, 40, ...)`, `w=1`, `ef=0.05`, CFL 1000. Serial, setting up not counted.

| 1M viscous duct | us per node per step | Steps, loss to 1% | us per node | Steps, loss to 0.1% | us per node |
|---|---|---|---|---|---|
| Structured, 0.008 and 0.0016 | 0.37 | 1150 | 430 | 2050 | 760 |
| Implicit tets, 0.0027 and 0.00054 | 0.63 | 48 | 30 | 103 | 65 |

| Compressor, 0.008 and 0.0016 on both | us per node per step | Steps to flow 0.3%, angle 0.3 degrees, loss 3% | us per node |
|---|---|---|---|
| Structured | 0.57 | 330 | 190 |
| Implicit tets | 0.63 | 31 | 20 |

- **On the compressor this holds for those tolerances only.** By step 60 flow and angle are just inside them, because of the slow
  remainder. To 0.1 per cent, 0.1 degrees and 1 per cent it had not settled in 60 steps.
- At 0.0027, the smoothing that matches on the duct, it is within 1 per cent in flow in 3 steps and 5 per cent in loss in 11, but
  not to the tolerances in the table within 60.
- One build of the blocks for the whole run worked at 0.008, but with the viscous force held as well it diverged at 0.0027.

### Setting up

At 1M nodes, serial, from the structured grid to the first step: 69 s before and 13 s after, with every list the same.

| Seconds | Before | After |
|---|---|---|
| Faces, areas and volumes from the cells | 24 | 4 |
| The march and its multigrid levels | 24 | 8 |
| Viscous terms | 21 | 1 |

What belongs to any unstructured mesh was in `src/ember/_mesh/unstructured_setup.f90`, since removed, and built apart from the solver so as not to change
how that compiles. What is only for the trial was in `bench/implicit_trial/setup.c`. Of the 8 s left in the march, 2 are the check
that the smoothing is stable, which runs the filter 30 times.

## The loss and the trailing edge on the compressor

Two separate faults, neither of them in the viscous terms on tets.

### Loss: second-order smoothing

The entropy flux along the passage showed tets making about 10 per cent more loss all along the blade, from the nose, and no more than the
structured solver at the trailing edge or in the wake. This corrects what was said above. Up to x = 48 mm, as loss times 1000, at 0.0027:

| | Total | Viscous | False |
|---|---|---|---|
| Structured | 3.48 | 3.27 | 0.21 |
| Tets | 3.85 | 3.33 | 0.52 |

- On one flow the two viscous operators agree to 2 per cent, 3.20 on tets and 3.27.
- The filter on tets makes 0.46 of false loss by itself, and 0.34 of it is the constant second-order part, though `sf2` is only a
  fifth of `sf4`. The boundary layer is a few cells thick here.
- With `sf2 = 0` loss is 0.00419 on tets at `sf4 = 0.0027` and 0.00417 in the structured solver at 0.008.
- **A shock needs `sf2`,** so it should come back with a pressure sensor, as the structured solver has by default. Since done, below.
- On the duct at y+ 40 and 33 nodes `sf2 = 0` is no better: loss 0.0488 on tets and 0.0504 structured, 3 per cent apart against 1 before.

### Exit angle and slow last part: the mixing length round the trailing edge

Flow from the pressure side stayed attached nearly all the way round the trailing edge circle, through a suction peak of 77 kPa and
back up to 91, in both solvers. Where it leaves sets the circulation and so the exit angle, and small differences move
it. The mixing length is 0.41 of the distance to the wall, so it goes to nothing round the circle.

Leaving the circle out of the walls that distance is measured to (`passage.tail_wdist`, x beyond 49.95 mm) gives it up to
0.17 mm there. Nothing else changes: the wall function has its own distance. All with `sf2 = 0`:

| | Flow | Exit angle | Loss |
|---|---|---|---|
| As it was: structured, 0.008 | 169.46 | 37.71 | 0.00417 |
| As it was: tets, 0.0027, still moving at 330 steps | 171.06 | 37.11 | 0.00419 |
| Circle left out: structured, 0.008 | 172.09 | 36.42 | 0.00454 |
| Circle left out: tets, 0.0027 | 172.29 | 36.50 | 0.00450 |
| Circle left out: tets, 0.008 | 172.42 | 36.47 | 0.00437 |
| Blade past 49 mm left out: structured, 0.008 | 172.57 | 35.88 | 0.00553 |
| Blade past 49 mm left out: tets, 0.0027 | 172.72 | 35.97 | 0.00555 |

- **The solvers now agree** to 0.1 per cent in flow, 0.1 degrees and 1 per cent in loss at the matching smoothing.
- **It changes the answer,** by 1.3 degrees and 9 per cent in loss in the structured solver, and more if more of the blade is left out.
  Agreement does not say which is right. That needs a finer mesh or a measurement.
- The suction peak falls to 83 to 86 kPa and the speed next to the wall by about a half, but the flow still leaves the
  wall at much the same place. Pressure on the circle is ragged on tets.
- turbigen counts the slip hub and casing as walls for the distance. Leaving them out changes loss by under 2 per cent.

### Steps to a loss within 1 per cent of its end

| Serial | Steps | us per node |
|---|---|---|
| Structured, as it was | 690 | 370 |
| Structured, circle left out | 760 | 400 |
| Tets 0.0027, as it was | 136 | 87 |
| Tets 0.0027, circle left out | 30 | 19 |

Structured counts are from single runs of 1400 steps at 0.53 us per node per step. Flow and angle on tets are slower than loss: 58 and 76 steps
to 0.1 per cent and 0.1 degrees.

## Smoothing as the structured solver has it

The old filter was too strong on tets and wrong along walls, which is why `sf4` had to be cut by 3 and `sf2` to nothing.
`unstructured_tets.md` has the new one. It takes the settings of the structured solver, so `sf4 = 0.005`, `sf2 = 1` and the sensor on
pressure and temperature are now the defaults of the trial too.

Loss on the compressor, trailing edge circle left out of the wall distance, `sf4 = 0.005`:

| | Structured | Tets |
|---|---|---|
| No second order | 0.00455 | 0.00465 |
| Default sensor | 0.00460 | 0.00475 |
| Sensor weight 4 | 0.00478 | 0.00501 |
| Constant `sf2 = 0.0027` | 0.00499 | 0.00513 |

- **Smoothing now does much the same to both.** Tets stay 2 to 5 per cent higher in loss. At the defaults flow is 171.96 against
  172.08 and exit angle 36.55 against 36.43.
- This is further apart than the 1 per cent got with the old filter by tuning `sf4` for tets.
- On the viscous duct at y+ 40 tets lose 0.0519 against 0.0505 on 33 nodes, and 0.0509 against 0.0493 on 17.
- **The shock** of `shock.py` holds at a CFL of 100: 1.7 cells wide, 0.9 cells upstream of theory. Explicit tets give 2.2 and 1.8,
  so the two ways to apply the filter do not agree there.
- A step costs the same, 0.62 us per node.

## Hexes

2026-12-26, `bench/implicit_trial/hexes.py`, inviscid. The residual is that of the package. The matrix is by links between pairs of
nodes, with an area for each, so that the kernels for tets do as they are. In each cell a pair gets

    S_ij = w * sum over the directions they differ in of (A of the face with i - A of the face with j)

| Links | Pairs of a cell | Per node | `w` |
|---|---|---|---|
| `cell` | all 28 | 13 | 1/8 |
| `face` | edges and diagonals of faces | 9 | 1/4 and 1/8 |
| `edge` | the 12 edges | 3 | 1/2 |

`cell` is the residual linearised: away from walls it agrees to 0.1 per cent on a regular mesh, but for 0.8 on radial momentum,
and to 3 per cent on a distorted one. `edge` is within 1 to 7 per cent for a smooth change but over twice out for noise.

Straight duct, CFL 1000, `sig=0.3`, one build, default smoothing, serial, setting up not counted:

| 1M | Steps to settle | us per node per step, over 40 | us per node |
|---|---|---|---|
| Tets | 14 | 0.49 | 8.6 |
| Hexes, `face` | 12 | 0.58 | 9.3 |
| Hexes, `cell` | 11 | 0.69 | 10.7 |

Contracting duct with swirl and rotation, 49x17x17, blocks every 5 steps, steps to come within 1 and 0.1 per cent of its own end:

| | 1% | 0.1% | Change per step at 400, or 300 for `face` |
|---|---|---|---|
| Explicit hexes, CFL 2.5 | 150 | 410 | |
| Tets | 44 | 215 | 2e-7 |
| Hexes, `cell` | 46 | 234 | 2e-7 |
| Hexes, `face` | 68 | 218 | 6e-7 |
| Hexes, `edge` | 157 | 396 | 2e-5 |

- **`edge` is not safe.** On the 250k duct it looks settled at step 13, but the error then grows, to 0.2 per cent in mass flow by step
  200. Less smoothing makes it worse, so the matrix is at fault and not the filter. More damping (`ef=0.5` or `w=1.5`)
  holds it on the straight duct, but it is still slow on the other.
- **The converged flow** with `cell` is within 0.09 per cent of `po - p_out`, rms, of the explicit one, as on tets.
- Not tried: shocks, threads. The links are set up in numpy, about 70 to 90 s at 1M.

## Hexes on the compressor

2026-12-26. Viscous terms on hexes, `hvisc.c`, copy the structured solver: stress once a cell, the mean of two cells on each face, the same mixing length and
wall function. The settled design, not split: 224 519 nodes, 207 872 hexes.

- **The viscous force is that of the structured solver to round-off.** On one flow, node by node, the rms difference is 1e-5 to 1e-4 of the force,
  on the compressor and on a distorted duct that swirls and turns (`check_hvisc.py`). Tets could only be held to 2 per cent.
- **In the matrix** the viscous links are along the edges only, with twice `mu_t`, and the drag of a wall cell is on the diagonal of its eight nodes.
- A step costs 0.84 us per node with `cell` links and 0.73 with `face`, against 0.61 for tets and 0.53 for the structured solver. The viscous
  terms are 0.06 of it, held for 3 steps.

All from turbigen's first guess, default smoothing, serial, one run on each socket for the timings, setting up not counted. Each is against its own end, after 1000 steps
(800 in the second table), or 4000 for the structured solver. `gam=2, gam1=1, vevery=3, vstart=5, builds=(0, 5, 20, 40, ...)`.

| Circle left out of the wall distance | Steps, loss to 1% | us per node | Steps, and flow to 0.3% | us per node | Flow | Exit angle | Loss |
|---|---|---|---|---|---|---|---|
| Structured | 900 | 477 | 900 | 477 | 172.04 | 36.44 | 0.00462 |
| Hexes, `cell` | 17 | 17 | 34 | 31 | 172.03 | 36.54 | 0.00465 |
| Hexes, `face` | 31 | 25 | 32 | 26 | 172.01 | 36.55 | 0.00465 |
| Tets | 449 | 257 | 449 | 257 | 171.87 | 36.56 | 0.00484 |

| Wall distance as turbigen has it | Steps, loss to 1% | us per node | Steps, and flow to 0.3% | us per node | Flow | Exit angle | Loss |
|---|---|---|---|---|---|---|---|
| Structured | 1010 | 536 | 1010 | 536 | 169.69 | 37.57 | 0.00427 |
| Hexes, `cell` | 54 | 48 | 54 | 48 | 168.31 | 38.30 | 0.00424 |
| Hexes, `face` | 25 | 22 | 52 | 40 | 168.39 | 38.26 | 0.00426 |
| Tets | 318 | 184 | 318 | 184 | 171.06 | 37.01 | 0.00452 |

- **With the circle left out hexes and the structured solver agree** to 0.01 per cent in flow, 0.1 degrees and 0.7 per cent in loss.
- **With it in they do not,** by 0.8 per cent in flow and 0.7 degrees. Tets differ by as much the other way. Where the flow leaves the round trailing edge is
  sensitive to anything, as before. As the viscous force is the same, what is left is the filter, the inlet and outlet, and the time step it is scaled by.
- **The last part is slow.** Loss to 0.3 per cent takes about 500 steps and 330 to 410 us per node, against 1470 to 1700 steps and 780 to 900. So 2 times less, not 20.
- **Tets drift in loss for hundreds of steps** at the default smoothing. The 19 us per node given above was at the old filter with `sf2 = 0`, and against the end of a
  shorter run.

## In place on a Grid

2026-12-26. `gridin.py` and `gridin.c`: a `Grid` of hexes in, the same `Grid` out. Serial, and not split by block.

**The flow is never copied.** It stays in the blocks, and the package's kernels work on it there: residual, viscous terms, polar source, time step, filter,
inlets, outlets and periodic averages. Only the linear equations of a step are on nodes merged at joins. The change goes back to every copy of a node.

**Few indices.** What the matrix takes from the flow, and the unknown, are kept by *place*, a node of a block, and are the same in every copy. So any node off a join
has its neighbours at fixed offsets.

- Nodes go in chunks of eight in a row along i, with one index a column of links for all eight. 95 per cent of nodes are in such chunks, 97 on a finer mesh
- Nodes on joins go in chunks of eight of which no two are neighbours, with an index a link
- In a row, nodes 0 2 4 6 are solved and then 1 3 5 7. That is still Gauss-Seidel, and has no chain of eight solves that wait on each other
- A link holds only its unit normal and area. The rest of its block is worked out from the flow as it is used, so there is no list of links the other way

**What made it fast,** in us per node for a cycle. The tuned kernels with full lists take 0.46.

| Change | Cycle |
|---|---|
| Eight at a time, areas alone stored, in the order nodes are met | 0.91 |
| By place, joins apart, alternate nodes, unit normals (no square root) | 0.57 |
| Links of the next chunk fetched ahead | 0.49 |
| Links to lower and to upper nodes stored apart, coarse blocks in half precision | 0.39 |
| Areas in half precision | 0.36 |

One core reads 9.3 GB/s here, so what is read counts for as much as what is worked out. Half precision changes neither the steps nor the answer: a run follows full
precision to the last digit printed. A build of the matrix takes 1.07, from 2.5.

**Checks** (`check_gridin.py`). In full precision areas, wall normals, groups, the inverse of the diagonal and the coarse blocks match `fast.c` to round-off, and with
the coarse levels in full precision too, so does a whole cycle against plain Gauss-Seidel in the same order. In half precision a cycle is within 4e-4.

A step takes 0.63 us per node: solve 0.36, build 0.08, viscous 0.05, filter 0.04, boundary conditions 0.03, residual 0.03, the rest 0.04. On the same mesh made 1.6
times finer, 909 090 nodes, 0.68, with a peak of 2.8 GB. Its entropy rise is within 1 per cent of that at step 80 from step 20.

Seconds from a grid just read, alone on one core, setting up and the package's own geometry and joins included. Each is against its own end, after 600 steps in place
and 4000 structured. The structured times are from its cost a step and the steps it took before.

| | Steps, loss to 1% | Seconds | Steps, and flow to 0.3% | Seconds | Flow | Exit angle | Loss |
|---|---|---|---|---|---|---|---|
| Circle left out: structured | 900 | 109 | 900 | 109 | 172.04 | 36.44 | 0.00462 |
| In place on the Grid | 31 | 5.1 | 31 | 5.1 | 171.78 | 36.54 | 0.00465 |
| Circle in: structured | 1010 | 122 | 1010 | 122 | 169.69 | 37.57 | 0.00427 |
| In place on the Grid | 34 | 5.5 | 47 | 7.3 | 168.06 | 38.28 | 0.00424 |

So 21 times less time with the circle out, and 22 or 17 with it in.

**Setting up is compiled,** and takes 0.54 s or 2.4 us per node, from 2.0 s and 9. On the finer mesh it is 2.5 s and 2.8, from 8.6 s and 9.4. That is 4 steps, or a tenth of the
time to settle. The structured solver takes 0.14 s.

- The links are found in one pass and not two, and a node off the joins looks up its 26 neighbours by place and does not search for them
- Only links along the mesh carry a list of the cells round them. Before, clearing new memory was a fifth of the time
- Normals are taken off at wall nodes alone, and areas are packed in half precision at once
- Every array is the same as from the version in Python, whole numbers exactly and the rest to round-off: both wall distances, inviscid, groups by boxes, no condition at
  walls, full precision, a coarser and a finer mesh, and ducts with and without joins. The march repeats to the last digit printed
- What is left is mostly finding the links, 0.13 s, and packing them, 0.10 s

A periodic passage two cells wide is refused, as before: a link across it has eight cells round it, and there is room for six.

**Why the converged flow differs.** The kernels are now shared, so it is not the residual, viscous terms, filter or boundary conditions. The structured solver
moves away from this solution, back to its own.

- **More than half is the wall.** This march takes the velocity through a wall out at its nodes, and the structured solver only lets no mass through its faces. With
  the first in the structured solver too, that settles at 171.89 and 36.50 with the circle out, and 168.79 and 37.97 with it in
- Not how cells are weighted: with each cell's residual times its own time step, as the structured solver has it, 168.04 and 38.29
- Not the limit on the shock sensor: at a quarter of it, 168.09 and 38.27
- The rest is not explained. Without the condition at the walls this march diverges by step 50, as its matrix does not have the pressure on them

Threads and cusps are done: see "Threads" and "Cusps". Cooling and non-matching joins go through the package's `apply_bconds`, but have not been run. Mixing planes and rows that turn have: see
the next section.

## A turbine of one and a half stages

2026-12-26. The LISA turbine of `examples/run_stage.py`, by `lisa.py`: 26 blocks, 455 730 merged nodes, 4 mixing plane faces, a tip gap. Each node and wall face now has the speed
of its own frame. The mixing planes relax by 0.6 a step in place of 0.01, and all the boundaries by `sig = 0.3`.

It runs from the example's first guess at a CFL of 1000 with no soft start. The structured solver needs one, and with its default CFL of 4 it then went unstable in the rotor
about 1260 steps later, twice, with no averaging. At 2.5 it settled. The example itself averages and stops sooner, and has not been shown to fail.

Seconds on one core, setting up included, each against its own end. The structured times are its cost a step alone times the steps:

| | Structured, CFL 2.5 | In place on the Grid | |
|---|---|---|---|
| Flow to 1%, efficiency to 0.5 points | 1200 steps, 454 s | 110 steps, 44 s | 10 times |
| Flow to 0.3%, efficiency to 0.3 points | 1700 steps, 652 s | 180 steps, 71 s | 9 times |
| Losses to 2% | 2200 steps, 849 s | 220 steps, 86 s | 10 times |
| End: flow, stage loading, pressure ratio, efficiency | 11.84, 2.290, 1.355, 0.890 | 11.81, 2.286, 1.353, 0.893 | |

Between steps 80 and 200 efficiency swings by 1.1 points about its end, with a period of 100 to 120 steps, and that is most of the time to settle.

- **The same number of steps at a CFL of 300, 1000 and 10 000,** and with better coarse solves, viscous terms every step and faster relaxation of the exit or the mixing planes
- **Not the trailing edge.** Flattening the round part toward a straight base, with corners of 35 to 60 degrees (`kinked=`), left it as it was. That moves flow by 0.1 to 0.5 per
  cent and efficiency by 0.1 to 0.2 points
- **Not one row acting on another.** With the mixing planes fixed at their end the rotor still swings by 1.2 points. The second stator then settles in 80 steps
- **Not the tip gap.** Holding the flow there, or having no gap (`gap=False`), leaves it as it was. Without a gap it needs 20 steps at a CFL of 20 to start
- **It is the rotor at mid-span.** Holding a third of the span there leaves 0.2 points. The rear half of the blade, its O-mesh, the wake or the rest of the passage alone each
  leave 0.3 to 0.5, so it is of all of them together

A rate that does not depend on the CFL points to the matrix, which is upwind to first order where the residual is not. So the swing is one of steps and not of time.

### A better matrix

- **The matrix is at fault and not the solution of it.** Solving it to 3 per cent by GMRES round the cycle gives the same swing
- **It is far from the derivative of the residual.** Times a change in the flow, it is off by 2 to 3 times what the derivative gives, for two changes at step 40
- **With that derivative in its place** 14 steps from step 40 at a CFL of 1000 came to 0.4 per cent of the end in flow and 0.1 points in efficiency. It was not run until it settled.
  Each step took 30 products and 21 s, as much as 55 of the usual ones, and left a third of the linear residual: the cycle is a poor preconditioner for it
- **Less upwinding in the matrix is not safe.** `wc` is that of what drifts and `ws` that of sound. Both at 0.8 from step 40 shorten the swing to about 80 steps, but the compressor
  diverges. With `ws` at 0.7 the turbine does too, and `wc` alone at 0.7 is no help. From the first step 0.7 of either diverges

### Selective frequency damping

After each step the flow is drawn to its running mean, by a gain that is the same everywhere, and the mean follows the flow over 30 steps. It is by step and not by time, as the swing
is, so unlike that of the structured solver it does not depend on the local time step. A settled flow is its own mean, and feels nothing.

Fitted to the swing, a model of one mode gave a gain of 0.02 and 30 steps as best, and tenfold decay in 70 steps in place of 195. But an error that only drifts is slowed, by about
1 + gain x steps. So the gain now starts from nothing at step 40 and rises by 0.0125 for each tenfold fall in the change per step (`sfd=.0125`), to 0.028 at step 400.

Steps, against each run's own end, looked at every 10:

| Gain | Flow 1%, efficiency 0.5 | Flow 0.3%, efficiency 0.3 | Losses 2% |
|---|---|---|---|
| None | 110 | 180 | 220 |
| 0.02 | 100 | 130 | 140 |
| 0.05 | 140 | 210 | 190 |
| Rising to 0.05 over 1 decade | 130 | 200 | 190 |
| Over 2 | 100 | 160 | 150 |
| Over 3 | 100 | 130 | 130 |
| Over 4, `sfd=.0125` | 110 | 120 | 130 |
| Falling from 0.05 to nothing over 80 steps | 110 | 210 | 140 |

- **45, 49 and 53 s with setting up,** so 10, 13 and 16 times less than the structured solver, from 10, 9 and 10 without
- **A slow rise is less touchy than a constant gain.** Against the end without damping, some constant gains took 210 to 240 steps to the middle target for a small change in gain or
  start. Slow rises all took 120 to 130
- **It costs under 1 per cent a step,** and one more flow in store
- **The compressor, which has no swing, is stable but no faster.** Loss was within 1 per cent of its end from step 62, to 39 without. It is on by default all the same, as both
  turbines need it; `sfd=0.` turns it off
- **Not shown:** that the end is the same. At step 400 flow was 0.08 per cent below that without, and efficiency 0.04 points

Limiting large changes harder instead, by `dampin` of 5 from step 40, took 120, 140 and 150 steps. It has nothing to do with the swing as such, and from the first step it was worse.

It is near the edge of what is stable: it diverged with a CFL of 3000 or `gam1 = 2` from the first step, a build every 10 steps, `sig` and `rf` of 1, and groups by boxes.

## Cusps

2026-12-26. The two sides of a cusp become one node, as at a periodic join: x, r and the flow are the same on both, and the kernels already take the mean of the two sides' flux.
But the first station stays as two nodes. The trailing edge is still thick there, and each side is on a wall of its own, so one node would have to stop.

Tried on two examples of turbigen, on H meshes, from its first guess: the axial turbine stage and the radial compressor, whose exit is throttled to a mass flow. At half the nodes each way:

| | Structured: flow, pressure ratio, efficiency | Implicit |
|---|---|---|
| Axial turbine | 49 968, 0.6087, 0.908 | 49 565, 0.6080, 0.903 |
| Radial compressor | 144.15, 2.0445, 0.904 | 142.8, 2.0497, 0.910 |

- **One node for both sides mixes out the jump in speed across the cusp,** which the structured solver keeps: 422 and 290 m/s at the first station of the stator at mid-span, to 349 here.
  On the turbine that adds loss along the cusp. At full size, efficiency was 0.892 after 260 steps, and the structured solver went back to 0.908 from there. On the radial
  compressor, with little of a jump, making the two sides equal in the structured solver moved flow by 0.01 per cent, so its gap is from something else. Accepted for now, as a cusp is
  an approximation anyway. To keep the jump, leave the sides as two nodes, with a link between them in the matrix
- **They swing as the turbine did, and damping helps here too.** At half size with `sfd=.0125`, efficiency settled to about 0.2 points of its end by step 200 on both, against about 280 on the
  turbine and 360 on the compressor without. The runs at full size above had none
- **The first guess needs a CFL that rises.** `ramp=(10.,40)` takes it from 10 to 1000 in 40 steps and builds the matrix every 4. Without it both diverge at 1000 on the coarse
  meshes, and at a constant 100 on the full ones, at the leading edge of the impeller and near the tip of the rotor and not at the cusps

## Threads

The implicit step on threads (`OMP_NUM_THREADS`), with results that do not depend on how many:

- **Regular chunks** go plane by plane, each thread the next plane of constant k that is not taken yet. A line waits until the plane before has done the line after it. The order is
that of one thread
- **Chunks on joins** are by colour, eight nodes of one colour to a chunk, all chunks of a colour at once. The change and the state of every node they read are packed, eight numbers a node
- **The filter, the residual at the nodes, and the change added to the flow** go by planes of all blocks at once, the largest first
- **Coarse levels** of over 500 rows (4,000 at first) are numbered by colour; the rest are done by one thread. Steps did not grow
- **Restriction and the matrix build** go by 256 runs of chunks, in turns within which no two runs share a group

Seconds to the three ends on the turbine of 456k nodes with damping, set-up included:

| | Flow 1%, efficiency 0.5 | Flow 0.3%, efficiency 0.3 | Losses 2% |
|---|---|---|---|
| Before threads, one core | 45 | 49 | 53 |
| 1 thread | 40.7 | 43.9 | 47.8 |
| 8 threads | 10.4 | 11.1 | 12.0 |
| 16, both sockets, `numactl --interleave=all` | 9.1 | 9.8 | 10.5 |
| Structured, 8 threads: 1200, 1700 and 2200 steps | 184 | 260 | 337 |

So 18, 23 and 28 times on 8 threads. The structured times are those steps at its time of one, 0.153 s on 8 threads, from the flow at step 1000 and the default settings. It takes 0.36 s
on one, 0.19 on 4 and 0.16 on 16.

A step on 8 threads is 84 ms over 130 steps, from 132: the solve 40, the boundary conditions 13, the viscous terms 9, the matrix 5, the filter and residual at the nodes 5, the residual 5,
the time step and polar source 4, the rest 2.

What a profile showed, and what came of it, in ms a step:

| | From | To |
|---|---|---|
| Sweeps over joins. Each link gathered 15 numbers a node from as many arrays, so 9 per cent of the chunks took as long as the rest | 11.2 | 4.3 |
| Corrections from the coarse levels. All chunks on joins fell to the last thread | 5.8 | 1.2 |
| Filter, residual at the nodes and adding the change. Threads were started for each block, three times, and the filter was kept for a whole block | 11 | 6.4 |
| Mean flow that the boundary conditions are linear about: every 8 steps and not every step. The conditions still take a step every time | 18 | 13 |
| In the package: views, versions and types looked up thousands of times a step, and buffers carved again for every pair of patches. The whole step | 134 | 109 |
| In the package: averages across periodic faces had no threads | 3.1 | 0.8 |
| In the package: blocks thin in k got two tiles in `set_residual` and `set_visc_force`, whatever the threads. They are now cut in j. Residual | 5.7 | 3.9 |
| Viscous force, on the steps that have it | 11.8 | 7.2 |

`smooth3d_adaptive` of the package also has threads now, 3.4 ms from 20.4 on 8 and 16.7 on one. The trial keeps its own, as it needs the change alone (`check_smooth.py`). The structured solver
gains from all of those in the package.

- **The matrix is built every 40 steps** after step 40. Steps are the same as with every 20 on both turbines and both compressors
- **The mean flow at the boundaries every 8 steps** gives the same flow and efficiency at the same step as every step, on those four cases

Tried and dropped:

- Viscous terms every 6 steps diverge (4 is safe on the turbine, but near the edge), and boundary conditions updated every 2 settle worse
- Telling other threads of lines less often in the sweeps is slower
- **A strip of lines for each thread through all the planes of a block,** so that it reads mostly what it wrote: 9.4 ms forwards from 7.7. Little of the wait is for the caches of other
cores
- **The inverse of the diagonal in half precision:** 0.4 ms of 43, for another format to look after
- **Fetching rows of nodes ahead** by 1 to 4 chunks: no faster

The sweeps over regular chunks are 21 ms of the solve. They run at 0.8 instructions a cycle, with 66 lines of cache a chunk from beyond the second level, so what is left there is a matter of how
much is read. Not tried: placing memory by the thread that uses it.

### Many runs at once

The turbine stage of 456k nodes on all 16 cores (two sockets), copies all running together, each held to its own cores with memory on its own socket. A run is 130 steps and set-up for the
implicit step, 2200 steps for the structured solver (losses to 2%). Reading the grid and starting Python are left out.

| Runs x threads | Implicit, s a run | Runs an hour | Structured, s a run | Runs an hour |
|---|---|---|---|---|
| 1 x 16 | 10.1 | 355 | 353 | 10 |
| 2 x 8 | 11.5 | 624 | 334 | 22 |
| 4 x 4 | 18.0 | 798 | 410 | 35 |
| 8 x 2 | 31.2 | 924 | 561 | 51 |
| 16 x 1 | 58.5 | 985 | 831 | 69 |

So one thread each gives most, and two give 6 per cent less for half the memory. At its best throughput the implicit step does 14 times as many runs as the structured solver. Both hardware
threads of each core gain nothing: 964 an hour at 16 x 2 and 927 at 8 x 4. The implicit step peaks at 1.1 GB a run, about 2.4 GB per million nodes, so memory sets the number of large ones.

## In the package

2026-12-26. `ember.implicit.ImplicitSolver` is the step in place on a `Grid`, with its linear equations in `_implicit.py` and `_implicit_c/implicit.c`. The C is that of the trial
but for what follows, and gives the same flow to round-off after a step. It uses AVX2 directly, which `_implicit_c/avx2_on_arm.h` gives in the terms
of 64-bit ARM, and is refused where setup.py does not build it. The CFL number rises from 10
over 40 steps by default. Cooling and non-matching joins are refused.

**Other systems.** 2026-12-28. The header has only what the C uses, as pairs of registers of four. Every operation was run on x86 and on an emulated ARM processor with the same 600 sets
of numbers, infinities and ties of rounding among them, and gave the same bits. A `long` is 32 bits on Windows, so every whole number from Python is an `int64_t`. ARM Macs pack
arguments on the stack by size, so none may be declared an `int` either. `.github/workflows/ports.yml` builds and tests this part alone, on pushes to a branch called `ports`.

**Web browsers.** 2026-12-31. `_implicit_c/avx2_on_wasm.h` does the same for WebAssembly, for the Pyodide wheel. It has no fused multiply-add, so a product is rounded first, and no half
precision, which is made of whole numbers. Compared with x86 on 3000 sets of numbers, and all 65536 halves, every operation gave the same bits, the fused ones against a product and
a sum. Pointers have 32 bits there, so those that Python writes to a structure are `np.uintp`. On one thread and a grid of 97k nodes a duct takes 2.2 times as long as native, with the
same error of mass flow. Making the subnormal halves without a multiply was no faster.

**Any gas.** The matrix takes two numbers at each node from the fluid: dP/du at constant density over the density, which is gamma - 1 for a perfect gas, and dP/drho at constant
energy. The viscosity is that of each node as well. Over the range fitted for `examples/run_sco2_cascade.py`,
gamma - 1 as `get_gamma` gives it has a mean of 0.36 where the first of those is 0.31 to 0.33, and P/rho in the second would be up to 9 per cent out. From the uniform guess of that example the default start leaves the fitted range within 15 steps. With `cfl_start=1` it settles in 240 steps at 275k nodes.

**Cusps are two nodes again,** with a link between them in the matrix. Its area is a quarter of each face of the cusp round the node, as if the two were neighbours in the mesh, so what
leaves one side enters the other. The change of a node on either side is solved for among those on joins, as its twin is not next to it in memory. The residual is untouched: the flux
through a cusp's faces is the mean of the two sides' as before.

On two examples of turbigen, first the speeds either side of the stator's cusp at its second station, mid-span: 385 and 254 m/s, where one node had 320. Efficiency by `pk.py`:

| | Structured | One node | Two nodes, linked |
|---|---|---|---|
| Axial turbine, half the nodes each way | 0.908 | 0.903 | 0.905 |
| Axial turbine, 1.23M nodes, step 240 | 0.908 | 0.892 | 0.905 |
| Radial compressor, 1.26M nodes, settled | 0.898 | | 0.904 |

**A fault in the trial, mended here.** Chunks at the start of the first block read the neighbours they do not have from before the start of the arrays, at no weight. If the memory there
happened to be not a number, so was the change: 1 in 12 marches of a small duct went at the inlet. Large arrays come zeroed, so no result in this note is in doubt. There is now a guard
either side, and nothing else was found with the address sanitizer.

**A slow swing on the axial turbine.** At 1.23M nodes entropy rise dips to 0.046 near step 150, peaks at 0.052 near 335 and settles at 0.050 by about 600, a period of some 400 steps. With half the nodes
each way it is about 120. Whether the cusps have a part in it is not known, as the trial was not run as long. The structured solver ends at 0.048, and that gap is not explained.
The mean of the damping follows over 30 steps, which was fitted to a swing of 100 to 120. Over 100 steps it leaves a drift in place of the swing, and no sooner an end.

The compressor has it too: efficiency falls to 0.898 at step 280 and is back at 0.904 by 600. This table had the 0.899 of step 240 at first, which looked settled.

**A start on half the grid does cure it.** Steps on half the nodes each way, whose flow is then interpolated onto the full grid, are now how a first march begins. Efficiency within 0.1
points of its end, with 8 threads:

| | From the guess | 300 steps on half the grid first |
|---|---|---|
| Axial turbine | step 530, 82 s | step 60, 18 s |
| Radial compressor | step 520, 93 s | step 60, 20 s |

They end 0.03 and 0.1 points from those from the guess, which still drift. 150 steps on half the grid did as well on the turbine as 300, though that flow was still swinging, so it is
always 200 in the package. Restarts in `turbigen iterate` do not take this start, and do not need it: the swing of the first march was finished in the second and gone by the third.

**When to stop.** The mean flow, work and entropy rise over 50 steps, against the 50 before, twice in a row. Replayed on the histories of these runs, once was fooled where the swing turns, with loss 5 to
6 per cent off. So were chunks of 20 and 30 steps, and 80 or more only took longer.
Chunks are of 25 steps since: see "The last flow, and chunks of 25 steps".

By `turbigen run` from the guess, with 8 threads, everything included:

| | Nodes | Stops at step | Time | Loss of each row | The same at step 1000 |
|---|---|---|---|---|---|
| Axial turbine | 1.24M | 250 | 52 s | 0.0235, 0.0691 | 0.0230, 0.0684 |
| Radial compressor | 1.27M | 200 | 45 s | 0.0735 | 0.0736 |
| Fan stage, 18 blocks, throttled to a flow, before the changes below | 2.76M | 500 | 242 s | 0.0369, 0.0295 | not run |

### The throttle and the mixing planes

Mass flow of the fan stayed 0.5 to 0.8 per cent off its target until step 200. The integral of the throttle is weighted by the CFL number, which was given as 1, and it began again from
nothing on the full grid. It is gone from this solver: every 25 steps the pressure to hold is moved to where flow should be on target, by the slope that the last move showed. Tried on
the fan with half the nodes each way, from the guess:

| Throttle | `rf_mix` | `rf_exchange` | Settled at step | Error in flow there, per cent |
|---|---|---|---|---|
| Integral | 0.3 | 0.6 | 800 | -0.28 |
| By slope over 50 steps, within 3 times the estimate | 0.3 | 0.6 | 900 | -0.02 |
| By slope, every 10, 15, 25 or 50 | 0.3 | 0.6 | 800, 800, 750, 750 | up to 0.03 |
| Every 25 | 1 | 1 | 800 | 0.00 |
| | 0.3 | 0.1 | 750 | 0.01 |
| | 0.3 | 0.03 | 600 | 0.01 |
| | 0.15 | 0.15 | 450 | 0.02 |
| **Kept** | **0.1** | **0.1** | **450** | **0.00** |
| | 0.1 | 0.03 | 400 | 0.01 |
| | 0.1 | 0.6 | diverged at 72 | |
| Without the damping | 0.3 | 0.6 | 550 | -0.01 |

- **The throttle was not what took the time.** On target from step 150, the fan still swung for 700, in the pressure that its flow needs. The mixing planes were too fast: at 0.1 most of
  the swing goes. 0.1 with 0.03 is a little sooner, but flow is 2 per cent off on the way
- **The slope is 3 to 4.5 times the estimate** of -rho V^2 for this fan. Over a whole chunk its drift hides it. Mass flow answers a move in about 30 steps
- **The axial turbine does not care,** at half the nodes: 300 steps and the same losses with 0.1, 0.15 or 0.3 and 0.6
- **No rise in CFL number after the start on half the grid.** It made no difference there to the turbine, and 50 steps to the compressor

At full size, the march alone with 8 threads:

| | Steps on half the grid | Settled at step | Time | Pressure held, Pa |
|---|---|---|---|---|
| Fan stage | 200 | 300 | 123 s | -293 |
| Fan stage | 400 | 350 | 153 s | -455 |
| Axial turbine | 200 | 250 | 44 s | |
| Radial compressor | 200 | 200 | 39 s | -930 |

So 200 it stays. The two ends of the fan have the same flow, but are 1 per cent apart in entropy rise and 0.3 in work, which is what this tolerance gives.

### One sweep a step

Every step swept the finest level forwards, went to the coarse levels and swept it back. One of the two is enough if they take turns: odd steps go to the coarse levels with all of the
right-hand side and sweep back, even ones sweep forwards and end with the coarse levels. At full size with 8 threads, set-up and the start on half the grid included:

| | Both ways | In turn | Solve, ms a step |
|---|---|---|---|
| Axial turbine | 43 s, 250 steps | 36 s, 250 steps | 85 to 59 |
| Radial compressor | 37 s, 200 steps | 25 s, 150 steps | 101 to 65 |
| Fan stage | 125 s, 300 steps | 105 s, 300 steps | 209 to 141 |

Work, flow and entropy rise agree to 0.2 per cent, and entropy rise of each row to 0.6. The compressor took 200 steps and 30 s in another run, so its 150 is partly luck.

- **They have to take turns.** The same way every step diverged on the turbine and the compressor at half the nodes, for either way
- **Not from the guess.** The fan at half the nodes diverged at step 117 when they took turns from the first, at one node on the hub at a leading edge, and at 145 with 30 steps both ways
  before. After 50 or 100 it settled, at step 550, and at 450 with both ways throughout. So the first `n_step_both=50` steps go both ways, as do all 200 on half the grid, and
  a full grid that starts from half never does. 50 is not far from the edge: raise it for a case that diverges soon after
- **Restarts take turns from the first step.** `turbigen iterate` at full size, 13 restarts on changed blades, none diverged:

| | Both ways | In turn | March, ms a step |
|---|---|---|---|
| Axial turbine | 237 s, 6 iterations | 172 s, 5 iterations | 149 to 119 |
| Radial compressor, stopped at 10 iterations | 331 s | 273 s | 153 to 123 |

The compressor had the same errors in incidence at every iteration, and the same entropy rise to 0.1 per cent. An iteration fewer on the turbine is chance, from an inlet profile close to its
tolerance.

**Iterating at half the nodes first, then at full size, was not worth it.** 208 s against 237 on the turbine and 314 against 331 on the compressor, both with sweeps both ways. The blade angles
that suit the coarse mesh are 1 degree off for the fine one, which then takes 4 to 8 iterations of its own. The fan's thin blocks cannot be halved twice.

### Another round on the time of a step

Mean ms a step on 8 threads of one socket, the matrix and viscous terms included. The first two are of three pairs taken in turn, the last of one:

| | Nodes | Steps | Before | After |
|---|---|---|---|---|
| LISA turbine, 26 blocks | 508k | 60 | 75.3 | 65.3 |
| Two rows, half the nodes each way | 219k | 100 | 36.2 | 31.9 |
| Two rows | 1.56M | 120 | 171 | 145 |

Whole marches from the guess of turbigen, with set-up and the start on half the grid, one run each. All took the same number of steps, with flow, work and entropy rise the same to 0.4 per cent:

| | Nodes | Steps | Before | After |
|---|---|---|---|---|
| Axial turbine | 1.24M | 250 | 36.4 s | 32.2 s |
| Radial compressor | 1.27M | 150 | 24.8 s | 22.1 s |
| Fan stage at half the nodes, `n_levels=0` | 371k | 550 | 30.4 s | 27.9 s |

What changed:

- **The first coarse level also sweeps one way when the finest does,** and the second visit to a level starts from the residual with no sweep before it
- **The filter does all variables and directions in one pass, by eights.** With the residual put on the nodes, 35.9 to 23.3 ms on one thread for LISA. Adding the change went from 3.4 to 2.1
- **The time step of each node, on threads and by eights:** 26 to 3 ms each time the matrix is built
- **The flow is tested by the pressure in the filter's pass,** and in full only if that finds a bad node, before a new matrix and before `adjust`. The norm of the change comes from the solve
- **In the package:** the boundary conditions do not work out twice a state that `advance` has just left, products of 5x5 matrices there use the Fortran kernels, and patches are found by type with
  fewer tests

Tried and dropped:

- V-cycles: 5 to 6 ms a solve less on LISA, but the flow swings more
- One visit to the lowest levels: 1 ms less, with slightly more swing
- Fetching 1, 3 or 4 chunks ahead, and other compiler flags: within 2 per cent, or slower
- Binding threads to cores by `OMP_PROC_BIND`: about 4 times slower on the machine used

On LISA about 24 ms of a step are now the solve, 11 the boundary conditions, in many small numpy operations, and 8 the viscous terms. Not tried: a test for settling every 25 steps, not 50, which
could save steps and not only time.

### What the solve waits for, and where it is on the roofline

Mean ms a step for LISA at 508k nodes on one socket of a Xeon E5-2640 v3, the matrix and viscous terms included. One pair of 80 steps on 1 thread, two pairs of 160 taken in turn on 8:

| | 1 thread, before | After | 8 threads, before | After |
|---|---|---|---|---|
| Step | 247 | 218 | 65.8 | 56.4 |
| Of that, solve | 117 | 94 | 24.8 | 20.5 |
| Boundary conditions | 13.8 | 10.9 | 12.1 | 8.9 |

Whole marches from the guess of turbigen on 8 threads, with set-up and the start on half the grid, one run each. All took the same number of steps, to the same flow, work and entropy rise
in every digit printed (4 to 6):

| | Nodes | Steps | Before | After |
|---|---|---|---|---|
| Axial turbine | 1.24M | 250 | 31.8 s | 28.8 s |
| Radial compressor | 1.27M | 150 | 22.5 s | 19.6 s |
| Fan stage at half the nodes, `n_levels=0` | 371k | 550 | 26.3 s | 22.6 s |

The solve against the roofline. Traffic is misses of the last cache, so writes back to memory are left out. The roof is the measured read bandwidth, 10.0 GB/s on 1 thread and 36.6 on 8,
times flops a byte. Peak flops are 83 and 662 Gflop/s, so memory sets the roof and not arithmetic:

| | 1 thread, before | After | 8 threads, before | After |
|---|---|---|---|---|
| Gflop a solve | 1.35 | 1.04 | 1.35 | 1.04 |
| MB a solve | 373 | 378 | 371 | 358 |
| Flops a byte | 3.6 | 2.7 | 3.6 | 2.9 |
| Gflop/s | 11.5 | 11.0 | 54 | 51 |
| GB/s | 3.2 | 4.0 | 15 | 17 |
| Part of the roof | 0.32 | 0.40 | 0.41 | 0.48 |

Flops a second fell because there are fewer to do: time is the measure, not the rate. The solve is still not held by bandwidth. Over a third of its cycles wait on loads that miss the second
cache, before and after.

What changed:

- **What a chunk is found by is fetched ahead, in stages.** Over half of those waits were not for the flow, but for the record of each chunk, then its lists, then the places in them, where
  each has to arrive before the next can be asked for
- **The coefficients of each link are stored with the matrix,** and not worked out in every sweep from the state kept with it. They are of the same flow as before, as that state
  is only taken when the matrix is built. This is 23 per cent fewer flops, for 156 bytes a node more memory, from 269
- **A solve differs by 2e-4 rms from before,** with a matrix of the same flow. The residual is as it was, so the settled flow should not depend on it, and did not in the marches above
- **Coarse blocks in half precision have a unit for each row** and not each level, so that they are made in one pass
- **The incoming waves of the non-reflecting boundaries are one Fortran kernel,** `nonreflecting_advance`. The numpy relations it replaces are in the tests, to check it against

Tried and dropped: colouring small coarse levels, and other distances and levels of cache to fetch to. All within 1 per cent or slower.

On 8 threads the boundary conditions are the largest part that does not thread: 11 ms on 1 thread and 9 on 8, still in many small numpy operations.

### Links in eight bits, and lists of indices shared

The unit normal and coefficients of each link are now whole numbers of 8 bits, over units kept by chunk, and were in half precision. The matrix is built with the same rounded normals. A
regular chunk's list of indices counts from its own place, and each list is kept once: LISA has 314 for 61,875 chunks. The same measures as above, against the version before:

| | 1 thread, before | After | 8 threads, before | After |
|---|---|---|---|---|
| Solve, ms | 94.4 | 92.6 | 20.6 | 19.3 |
| Step, ms | 218 | 215 | 56.5 | 55.7 |
| MB a solve | 378 | 316 | 358 | 306 |
| Part of the cycles that wait on loads past the second cache | 0.37 | 0.28 | 0.38 | 0.31 |
| Instructions, over those before | | 1.14 | | 1.12 |
| Part of the roof | 0.40 | 0.34 | 0.48 | 0.43 |

- **Faster by little,** as the waits it saves are partly spent on turning whole numbers into reals and scaling them
- **Links and indices take 254 bytes a node,** from 450, and so less than before the coefficients were stored
- **Marches settle in the same steps,** with flow and work the same to 0.01 per cent and entropy rises to 0.1. On 8 threads, the mean of two runs each: axial turbine 27.7 s from 28.5, radial
  compressor 19.3 from 19.8, fan stage at half the nodes 22.2 from 22.6
- **A solve differs by 0.2 to 0.6 per cent** from that in full precision
- **The coarse blocks do not bear 8 bits.** Tried with rounding alone: with links and blocks both rounded the axial turbine diverged at step 32, and the compressor took 400 steps for 150
- Tried and dropped: fetching 3 or 4 chunks ahead, or the inverse of the diagonal 2 ahead, is no faster. Leaving the links to the processor to fetch is 2 to 13 per cent slower

**What is left is not waiting for the flow.** By samples of slow loads on one thread, 87 per cent of the latency of the state and change in the sweeps and the restriction is of loads that
find them in the first cache. So neither of these has much to gain:

- Fetching rows further ahead in blocks with short lines, where a line ahead is a chunk ahead: up to 3 per cent slower
- Fetching the state and change ahead for the corrections from the coarse levels: 0.5 per cent faster on 1 thread, nothing on 8
- Other padding between the fields, as 5 per cent of loads share the low 12 bits of an address with a store before them: within the noise
- The fields of each line of nodes kept together, in a copy for the regular chunks alone: not tried, for this reason

### What does not scale on threads (2026-12-27)

Mean ms a step, on one socket of two Xeon E5-2640 v3 (8 cores), from a solution:

| | 1 thread | 8 threads, before | After | Speedup |
|---|---|---|---|---|
| LISA, 508k nodes in 26 blocks | 225 | 56.2 | 54.1 | 4.0 to 4.2 |
| Axial turbine, 1.24M nodes in 2 blocks | 452 | 86.6 | 81.7 | 5.2 to 5.5 |

Pinning threads to cores makes no difference. The compiled loops over the volume scale by 5 to 8.
What does not is what one thread did between them, and these now have threads or do less:

- The step of the characteristics at a boundary, 1.05 to 0.41 ms on LISA. It is split by pitch. By span
  each thread had some 7 of the 57 stations, too few to fill a vector, and it took 1.6 ms
- Their recombination, the mean flow, the mean residual, and restriction from one coarse level to the next
- Averages over the pitch along k. The innermost loop was of the one node across the face, so was not
  vectorised
- The monitors: the mass flow of each face was found twice, and the order of the rows at every call
- Coarse levels from 500 rows are coloured, from 4000 before: 0.5 ms a solve on LISA

What is left on LISA is about 10 ms of Python on one thread: half of it in the boundary conditions, and
half in looking up arrays for each block and kernel. The turbine has little of the second.

### A repeating stage's inlet, within the march

`run(grid, adjust=f)` calls `f` with the grid every 10 steps, for it to alter the boundary conditions from the flow, and does not count the flow as settled until `f` returns true.
turbigen feeds the exit profile back to the inlet with it, as 12 coefficients. A call takes 18 ms, of which cutting the exit plane is 10. On the axial turbine with half the nodes each
way, from the guess with a uniform inlet, by the part of the way that each call moves the inlet:

| | Settled at step | Exit from inlet, worst in tolerances |
|---|---|---|
| Not in the march | 400 | 4.6 |
| 0.1 | 550 | 0.4 |
| 0.2 | 450 | 0.2 |
| 0.4 | 450 | 0.03 |

It is 0.3 in turbigen. `turbigen iterate` at full size took 160 s and 4 iterations, from 172 s and 5. The profile is under 0.1 of its tolerance from the first solve on, and what is left
is the shape of the blades.

**Jumping ahead from saved flows does not cure it.** Reduced rank extrapolation takes the blend of the last few flows that changes least, with weights that add to 1. Tried on flows
saved every 10 steps of 900 on the axial turbine at 1.23M nodes, 4 to 8 of them, 10 to 40 steps apart, against each run's own end. It was not tried within a march.

| With damping | Efficiency now | Jumped | Distance to the end, of that before | The same, best blend there is |
|---|---|---|---|---|
| Step 160 | 0.9114 | 0.9115 | 0.99 | 0.80 |
| Step 240 | 0.9049 | 0.9033 | 0.90 | 0.63 |
| Step 300 | 0.9018 | 0.9006 | 0.85 | 0.54 |
| Step 360 | 0.9015 | 0.9021 | 0.84 | 0.49 |
| End | 0.9054 | | | |

- **Without damping it is no nearer at all,** at 1.00 to 1.12 of the distance
- **The best blend, found knowing the end, only halves the distance at most.** So the rest of the way is not in the flows so far: it is many modes and not one swing
- **What is left is in the rotor.** At step 300 it has 94 to 98 per cent of the squared distance, most of it behind the blade and in the outer half of the span
- **Damping still pays here, by less.** Efficiency stays within 0.3 points of its end from step 420, to 520 without, and flow within 0.1 per cent from 420, to 480
- **Neither run had settled at 900.** They end 0.3 points and 0.12 per cent of flow apart, both drifting, so the distances are to a moving end

### More from the coarse grids, and testing for settling more often (2026-12-27)

None of these made the march shorter by enough to keep. The axial turbine and the compressor
have 1.2 to 1.3M nodes and start from half the grid.

**Less upwinding on the coarse levels only** (half the nodes each way): at 0.8 of it the steps
were the same, and at 0.6 both machines diverged. Anderson acceleration with the damping off
did no better than the damping does.

**Visits to the half grid by the full approximation scheme.** The smoothed residual of the fine
grid goes to the half grid by the transpose of the interpolation. A source there makes up the
difference from the half grid's own, it is marched a while, and its change is interpolated back.
What it took to make that right:

- Take the wall reaction out of the fine residual by each wall node's own projection first, or it
  leaks along curved walls.
- Pass the coarse boundary conditions about 50 times before the start of the change is taken. With
  5 a visit from no residual still changed the turbine by 1e-3 of the density; with 50, by 1e-4.
- Damp the coarse march, or its own swing grows from visit to visit, at the blade walls first.

Then it is stable, but hardly closer to the end than the usual march at the same step, and a
visit of 15 steps, with its transfers in numpy, took as long as about 8 usual steps:

| Error at step 180, per cent | Turbine: flow, work, rises | Compressor: flow, work, rise |
|---|---|---|
| No visits | -0.06, -0.03, +1.31, +0.06 | -0.00, -0.02, -0.38 |
| 15 steps every 25 | -0.04, -0.02, +1.06, +0.18 | +0.00, -0.04, -0.24 |
| 250 steps every 50, damped | -0.07, -0.05, +1.17, +0.72 | -0.04, -0.01, +0.34 |

The last solves the half grid nearly in full, and so is about the most such visits can give. The
likely reason is that the start on half the grid has already taken out what that grid can see.

**A test for settling every 10 steps**, on means over the last 50, passed for 50 steps without a
break. It can stop no sooner than the chunks do, at step 150. Steps to stop, before and after:
turbine 250 and 240, compressor 150 and 150, fan at half density 550 and 590. To ask only for
now and 50 steps ago is not safe: at a tolerance of 0.01 it would have stopped LISA in a swing.

### The last flow, and chunks of 25 steps (2026-12-27)

**The flow returned is that of the last step**, and was the mean of ten over the last 50. Where the
march stopped the two were 0.02 to 0.5 per cent apart in momentum, rms, and up to 0.16 in the loss
of a row. Against a march of 1000 to 1500 steps, 2500 for the fan, the last was the closer of the two
on all but LISA and, just, the fan, as a flow that still drifts is ahead of its mean:

| Off the long march, momentum, rms per cent | Last flow | Mean |
|---|---|---|
| Duct, cascade (examples) | 0.08, 0.70 | 0.10, 0.72 |
| LISA (stage example) | 0.46 | 0.36 |
| Axial turbine, radial compressor, fan at half density | 0.62, 0.86, 0.94 | 0.69, 1.00, 0.87 |

LISA swings with a period of 80 steps, that halves in about 200. It has no start on half the grid,
as some of its blocks would be 3 nodes across. From step 600 to 1000 the loss of its last row has a
standard deviation of 1.0 per cent by the last flow, and 0.5 by the mean. No case was found that
swings for ever. A coarse grid also hands over its last flow, which made no difference.

**The test for settling is on chunks of 25 steps**, and was on 50, with the same tolerance from one
to the next. So it lets through a drift twice as fast:

| | Stopped at, 50 | Loss off the long march, per cent | Stops at, 25 | Loss off, per cent |
|---|---|---|---|---|
| Duct | 200 | 0.05 | 100 | 0.14 |
| Cascade | 450 | 4.4 | 225 | 6.9 |
| LISA | 950 | 0.4 | 1100 | 0.4 |
| Axial turbine | 250 | 1.7 | 125 | 2.1 |
| Radial compressor | 150 | 0.4 | 100 | 0.4 |
| Fan at half density | 550 | 0.8 | 550 | 0.8 |

Loss is of the worst row. LISA takes longer because 25 steps do not cover its swing. The throttle
still makes no correction before step 50.

### A coarse grid is marched until it settles (2026-12-27)

It was marched 200 steps whatever its flow did, and handed on the swing it was in. On LISA, which had
no start on half the grid at all, range of the loss of the last row on the grid given, per cent:

| Steps on half the grid | At steps 200 to 300 | 400 to 500 |
|---|---|---|
| 200 | 5.5 | 4.3 |
| 500 | 2.5 | 1.6 |
| 1000 | 1.3 | 0.5 |
| 2000 | 1.4 | 0.5 |

So a coarse grid now stops by the same test as the grid given, or at 1000 steps. With 8 threads,
set-up included:

| | No start, or 200 steps | Time | Coarse steps, then fine | Time |
|---|---|---|---|---|
| LISA | none, 1100 | 60 s | 725, 475 | 45 s |
| Axial turbine | 200, 125 | 17 s | 300, 125 | 18.5 s |
| Radial compressor | 200, 100 | 14 s | 275, 100 | 15.5 s |
| Fan at half density | none, 550 | 22 s | 525, 475 | 28 s |

LISA then stops in a drift and not a swing, with losses 0.8 to 1.3 per cent off those at step 1000,
that were 0.1 to 0.4 off.

**Blocks 4 cells across no longer refuse a start.** The smoothing needs 5 nodes each way, so each
segment of a coarse grid keeps a multiple of 4 cells. Those of LISA are from the `ohp` mesher of
turbigen, whose counts are even at a `resolution_factor` of 0.5 but as low as 4. At least 8 there
would do as well, for 11 per cent more nodes. The cascade, 4 cells across the span, has a start too.

**The fan is slow where its rotor separates at the hub.** There is more reversed flow at the trailing
edge there at step 1000 than at 550 or 2500. The loss of the rotor goes with it, over some 1500
steps: -1.4 per cent at 350, +2.5 at 1250, -0.6 at 1850, then within 0.1 from 2300. No chunk of 25 or
50 steps sees that, nor does the damping, whose mean follows over 30. With a coarse start
the losses were 1.2 and 0.7 per cent off where it stopped, no closer. Not looked at: if the fan at full density does this, or the
structured solver.

### The eddy viscosity in the matrix (2026-12-27)

The matrix has one viscous strength a link, with twice the eddy viscosity, on all five numbers. The
turbulence model is algebraic, so its derivative needs no more neighbours than that. It is 2 along the
shear, about 1 across it, about 1.1 for heat and none for density. Error in momentum, rms per cent of
that at step 1200 to 1500, on half the grid from the guess:

| | Compressor, step 200, 400 | Axial turbine | LISA |
|---|---|---|---|
| As it is | 0.77, 0.33 | 1.00, 0.47 | 5.07, 2.38 |
| None on density, 1.1 on heat, 2 on momentum | 0.76, 0.36 | 0.92, 0.49 | 5.00, 2.33 |
| 1.5 on all | 0.63, 0.25 | 1.00, 0.42 | 4.89, 2.34 |
| Floor on the upwinding, `ef`, of 0.03 and not 0.05 | 0.68, 0.29 | 0.96, 0.40 | 5.00, 2.35 |

- **The right strength for each variable is no faster**, so was not kept. It takes the momentum of the
  change of velocity and not of the whole change, as one more term of each link along the mesh. It was
  checked against the derivative of the flux, and the sweeps against the coarse blocks. What is slow
  must be momentum across the shear, whose 2 it keeps. One strength for each direction was not tried
- **1 on all is not safe.** It is half of the true slope. Some marches diverge: the compressor, also at 80
  per cent flow and at a CFL of 3000, and the cascade. A rise in CFL over 160 steps, a matrix every 10
  steps up to 120, or 2 for the first 120 steps each save some of them and not all
- **1.5, or the floor of 0.03, did not diverge** on those or the turbine, but marches stop at the same step,
  with losses within 0.6 per cent of what they were
- **Most of the diffusion in the matrix is not viscous.** In the half of the cells with most eddy viscosity
  it is 0.2 to 0.6 of that of the upwinding across the span, and 0.05 to 0.5 across the pitch, at the
  median

### The fan at full density does not settle (2026-12-27)

2.76M nodes, 2500 steps. The separation at the hub of the rotor grows for about 1000 steps, from 0.01 to
0.07 per cent of the volume in reversed flow, and then collapses, at about steps 600 and 1600, and was
about to again at the end. Loss of the rotor goes from 3 per cent below its mean over steps 1500 to 2000 to
8 above. The march would have stopped at step 175, 2.4 per cent below the mean of a cycle.

**It is not the march that makes it, but the march makes it larger.** From the flow just after a collapse:

| | Reversed flow, per cent of volume | Loss of both rows, about its mean over a cycle |
|---|---|---|
| Implicit | 0.009 to 0.075 | -2.2 to 3.1 per cent |
| Without damping | 0.009 to 0.094 | -2.6 to 3.9 |
| Exit pressure held, no throttle | 0.010 to 0.091 | -2.1 to 2.9 |
| Viscous terms and mean flow of the boundaries every step | 0.009 to 0.069 | -2.1 to 3.2 |
| `sf4` of 0.0025, and of 0.01 | 0.009 to 0.064, 0.076 | -2.0 to 2.7, -2.5 to 3.3 |
| Structured solver | 0.014 to 0.022 | -0.3 to 0.4 |
| Cap on wall distance times 1.25 | 0.009 to 0.023 | -1.0 to 0.6, not a whole cycle |
| Times 1.5 | 0.010 to 0.020 | -0.4 to 0.2, not a whole cycle, and a mean 2 per cent higher |

- The structured solver comes to the same cycle from just before a collapse and just after one
- Growth in 400 steps is slower at a CFL of 10 or 100, and the same at 1000 and 5000
- **No gain or width of the damping settles it.** Constant gains of 0.0125 and 0.03 with means over 100 to 800 steps slow it, by about 1.8 (1 + gain x width), and it looks settled
- Not known: if it is physical. Neither solver keeps time

### Mixing planes with one relaxation (2026-12-27)

LISA from the start on half the grid swung for as long as it was marched without damping, by 0.5 per cent of loss in the rotor and 1.1 in the row after. With the incoming waves of
its mixing planes held as they end that died out. With those of the inlet and exit held it did not.

A plane had two relaxations in series: a target that added up `rf_exchange` of the mismatch each step, and patches that went `rf_mix` of the way to it. By themselves they ring, at 0.1
and 0.1 with a period of 73 steps, and 73 and 72 was seen. At 0.03 they would at 242, and about 200 was seen. `exchange_step` now gives each side the whole change that balances the fluxes,
to make `rf_mix` of from its own mean, and no target is kept. The structured solver has 0.1 and 0.01, which do not ring, and is as it was.

| | Before: steps on half the grid, and all of it | After |
|---|---|---|
| LISA | 725, 475 | 375, 225 |
| Fan, half the nodes | 525, 475 | 250, 325 |
| Axial turbine | 300, 125 | 325, 125 |

- **LISA stops sooner, but further from its end:** losses 2.0, 2.8 and -2.8 per cent off, from 0.8, 0.9 and -1.3. At the same step it was as far off before. The swing had kept it from stopping,
  and what is left is a drift that the test for settling lets by. The fan at a tolerance of 0.25 per cent takes 27 s, as before, and is within 0.2 per cent from 1.2
- **A target for both sides has the wrong signs where the flow is reversed,** as the sides are then the other way round. It drives them apart, and in the test of one such station turns the flow
  round. A step is towards the other side whichever way the flow runs, and that station settles as it is
- **The matrix from flux to step is held for 8 steps,** as the mean flow of the other boundaries. The exchange takes 1.6 ms a step on LISA from 2.8. What is left is in pieces of 5 to 150 us, too small
  for threads

### Chunks of 50 steps to tell if it has settled (2026-12-27)

`n_step_settle` sets it. Times with setting up, before the change to the mixing planes:

| | 25 steps | 50 |
|---|---|---|
| Cascade | 1.8 s, loss -7.5 per cent off | 3.3 s, -6.8 |
| Compressor | 15.5 s, -0.37 | 23.0 s, -0.37 |
| Axial turbine | 18.5 s, 1.8 and 0.0 | 29.8 s, 1.2 and 0.0 |
| Fan, half the nodes | 28 s, -1.2 and 0.7 | 30.0 s, -0.9 and 0.2 |
| LISA | 45 s, 0.8, 0.9 and -1.3 | 37.3 s, 1.4, 2.0 and -2.2 |

Damping on the full grid only slows its drift: without it the turbine is within 0.5 per cent of its end at step 355 and not 495. But marches stop at the same step, and the swing of LISA came back
with the old mixing planes.

### The damping is off by default (2026-12-31)

The damping was for a swing of LISA that the old mixing planes fed. The examples from their guesses,
with 2500 to 10,000 steps on the full grid, `tol_settle` 0 there, each against its own end. Loss of LISA is of the worst row:

| | Loss within 1 per cent at step, damping on | Off | Loss off where it stops, per cent, on | Off |
|---|---|---|---|---|
| Duct | 10 | 10 | 0.07 at 170 | 0.05 at 170 |
| Cascade | 30 | 205 | 0.52 at 170 | -0.07 at 245 |
| sCO2 cascade | 70 | 85 | -0.21 at 245 | -0.03 at 295 |
| Throttled | 150 | 160 | -0.06 at 270 | -0.01 at 270 |
| LISA | 1465 | 435 | -1.43 at 570 | 0.65 at 520 |

- **None diverged,** and ends are the same to 0.1 per cent in loss, 0.3 in the last row of LISA, which with
  damping still drifts by that much at step 4000
- **The cascade swings without it,** by 1 per cent of loss at first and 0.02 for ever
- **The duct of the tests drifts with it too:** at step 400 the flow is 2 per cent off its end at the worst node, to 0.04
  without. By step 3000 the two are the same to 3e-5
- **A matrix every 10 steps, with viscous terms and mean flow of the boundaries every step,** makes no
  difference to the steps LISA takes, with damping or without
- The sCO2 cascade needs `cfl_start=1` from its guess; without damping it left the box of its fit at 10
- **Not run:** the axial turbine, the compressor and the fan

### Momentum of wall nodes through the wall (2026-12-31)

Near a leading edge the pressure along the wall is in a zigzag from node to node, which the explicit solver
mostly does not have at its defaults. It is there at any CFL number, and comes back from the smooth flow of the explicit solver.

- **Cause.** The projection holds the flow along the wall, so the momentum equation through it is not met. The
  explicit solver with the same projection, no smoothing of the residual and no `dampin` has the same zigzag
- **Why not just leave the projection out.** The residual of a wall node does not depend on its own normal velocity, as the wall
  face is shut, so the filter alone restrains it. But the matrix passes it on to the neighbours. That diverges at a CFL number of 1000
- **`wall_momentum`.** The step is as before. Then each wall node solves its own rows for the part through the wall,
  with what its neighbours have just changed by, and they see none of it. 2 to 10 per cent on the solve

Axial turbine stages, 500 steps from a guess, held then solved for. Zigzag is the root mean square over the first tenth of each
surface at mid-span, per cent of inlet stagnation pressure:

| | Stator pressure side | Stator suction | Rotor suction | Rotor pressure | Efficiency, per cent |
|---|---|---|---|---|---|
| 0581 | 1.00, 0.77 | 0.38, 0.15 | 0.74, 0.37 | 0.12, 0.09 | 93.73, 93.74 |
| 0510 | 0.36, 0.38 | 0.17, 0.21 | 0.59, 0.20 | 0.14, 0.08 | 92.94, 92.92 |
| 0040 | 1.46, 1.03 | 1.37, 1.30 | 0.90, 0.93 | 1.73, 1.01 | 91.83, 92.00 |
| 0053 | 0.19, 0.27 | 0.65, 0.27 | 0.58, 0.13 | 0.98, 0.71 | 92.12, 92.37 |
| 0487 | 0.32, 0.15 | 0.60, 0.15 | 0.19, 0.16 | 0.44, 0.23 | 94.10, 94.04 |

- **On the coarse grid it diverged** within 40 steps from the guess: 0581 with no limit on the step through the wall, and 0510 and
  0487 with a CFL number of 1 for it. So coarser grids hold the flow along walls
- **From a flow with the zigzag** it had not lost it after 400 steps
- **Not known:** which efficiency is right where it moves, by 0.24 points and 8 per cent of rotor loss on 0053. Not checked against
  the explicit solver there, which is why it is off by default
- What is left of the zigzag comes down if the residual is smoothed as the explicit solver does, to 0.43, 0.23, 0.38 and 0.07
  on 0581. Not in the package

## What it would take to match the structured solver

**Overtaken by the multigrid above.** Kept for the costs of a single pass.


These are for the 100k duct, and so are optimistic: see "1M duct". The structured solver's total on the 100k duct is 53 us per node. The cost per step that equals it:

| Implicit case | Steps | Now | Needed |
|---|---|---|---|
| 1 stage, CFL 1000 | 80 | 1.19 | 0.66 |
| 2 stages, multigrid | 40 | 2.05 | 1.32 |
| 3 stages, multigrid | 30 | 2.85 | 1.77 |

So steps have to get 1.6 to 1.8 times cheaper. There are two obvious places to look:

- **The pass** is about 0.69 us per stage, or some 50 ns for each neighbour visited. The
  explicit edge flux, vectorised, costs about 7 ns an edge. The implicit one does
  more arithmetic, but the C is scalar and works out square roots and unit normals again on
  every visit.
- **Everything else** in the single-stage step is about 0.49 us. A good part should
  be numpy: `delta`, its division by the time step, and temporary arrays. It
  also includes building the 5x5 blocks, which was not timed separately.

A factor of 1.8 looks reachable, but that is a judgement and has not been shown. By itself it
is not enough at 1M.

## Limits of the evidence

- Straight and smoothly contracting ducts only, on hexes split into tets.
- Inviscid, subsonic, perfect gas. The pressure derivative assumes a perfect gas; a general
  fluid needs its own.
- No shocks. The dissipation is held from the start of the step, which is the part most
  likely to object.
- The dissipation still comes from the filter, which does not conserve.
- Serial. Gauss-Seidel does not thread as it stands, while both explicit solvers do.
- The structured and explicit costs per step were timed on a quiet machine, the implicit ones
  with two or more runs going.
- `ef`, the stage coefficients and `fac_mgrid` were tuned on the case they are judged on.
- The reference entropy rise comes from a smaller duct than the one it is used on. The
  tuned solvers and the implicit runs all end within 1 to 4e-6 of it, inside the
  tolerance.

## Next steps

For the slow drift that is left on the turbine: take the slowest modes out by snapshots 5 to 10 steps apart, or a better preconditioner for the derivative of the residual.

Then, in order. Each is a point at which to stop if it fails.

1. **The mixing length at a trailing edge.** Both solvers on a finer mesh, with and without the circle, to see which answer the
   coarse mesh should give. Then a rule for `calculate_wdist` that does not need the place of the edge.
2. **Settle the inlet and outlet.** Use the plain residual there for the outgoing wave and see
   if the converged flows then agree. Non-reflecting ends are worth having in the explicit
   solver too.
3. **Dissipation in the residual, for real.**
   - Replace `delta` by an edge flux, `lam*(e2*(U_j - U_i) - e4*(L_j - L_i))`, which
     conserves
   - At walls, keep `L` along the wall, as the filter does
   - Check loss against refinement, and the shift from today's answers
4. **Threads.** Each thread sweeps its own part, with neighbours in other parts held from before.
   Check that steps do not grow much with the number of threads.
5. **Put it in the solver.**
   - Reuse the groups there are; no new grouping
   - The tuned kernels, with scratch allocated once, and setup of the edge lists and coarse graphs in
     compiled code. In the scripts that takes about a minute at 1M
   - A numpy reference, and tests: blocks against differences of the residual, no growing modes, converged flow
     independent of CFL and cycles, any number of threads
   - Take the pressure derivative from the fluid, for real gases. Done: see "In the package"
6. **Set-up time.** Done: see "Setting up".
7. **Hexes.** Tried: see "Hexes", "Hexes on the compressor" and "In place on a Grid". Next is why the converged flow still differs from the structured one with
   the trailing edge circle in the wall distance.

### The structured solver

Nothing rules it out there, but it needs residuals gathered at nodes, one time step per
node, dissipation in the residual, and the linear solver above in place of the present multigrid. That
means rewriting the fused kernels, and small changes to production answers. At 27 against 59 us per node
there may be something in it. Decide after step 1.

## Where the trial code is

It was in `bench/implicit_trial`, with a README on how to run it, and has been removed: check out
`v0.10.1` for the last of it. The scripts for the single-pass runs were
not kept, but their kernels were in `mgl.c`, and `kind=None` there ran plain passes on
stored blocks.
