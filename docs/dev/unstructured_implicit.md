# Trial: an implicit time step for the unstructured solver

2026-12-24. Status: a throwaway trial on tetrahedra. Nothing here is in the package.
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
- **Not tried:** blades, shocks, viscous flow, hexes.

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

The slow last part is not from the solve, the CFL or the age of the blocks. The likely cause is the
first-order implicit side against the second-order residual.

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

In order. Each is a point at which to stop if it fails.

1. **A case that matters, still in the script.** A blade passage, then one with a shock. Judge by
   pressure and loss as well as steps. A straight inviscid duct is close to uniform when
   converged, so it flatters any method.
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
   - Take the pressure derivative from the fluid, for real gases
6. **Speed up the slow last part** on flows that are not uniform, as most steps go there.
7. **Viscous terms.** Thin cells are thinnest there and explicit steps smallest, so the gain should
   be largest. Look at the grouping again then.
8. **Hexes.** The blocks need links between pairs of nodes, which hexes do not have. An approximate
   set on the implicit side only would leave the answer nearly alone.

### The structured solver

Nothing rules it out there, but it needs residuals gathered at nodes, one time step per
node, dissipation in the residual, and the linear solver above in place of the present multigrid. That
means rewriting the fused kernels, and small changes to production answers. At 27 against 59 us per node
there may be something in it. Decide after steps 1 and 7.

## Where the trial code is

`bench/implicit_trial`, with a README on how to run it. The scripts for the single-pass runs were
not kept, but their kernels are in `mgl.c`, and `kind=None` there runs plain passes on
stored blocks.
