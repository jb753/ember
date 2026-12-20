# Multigrid divergence on the OH radial compressor

2026-12-13. turbigen's `examples/radial_compressor.yaml` at commit 5893178
(branch `cusp-cap-radial-datum`): PR_tt 2.0, Ma1_rel 0.6, 9 blades, OHP mesh
with a tip gap, round trailing edge, RK march (`n_stage: 4`). The multigrid
prototypes named here were environment variables while they were tried.

The sensor has since become one solver setting, `Solver.sensor_mgrid`, the
threshold s0 (`EMBER_MG_SENSOR` below). The other variables were fixed at the
values the runs favoured: p 1 (`EMBER_MG_SENSOR_POW`), the cube at the block's
deepest level (`_CUBE` 0), no dilation (`_DILATE` 0) and a refresh every 10
steps (`_EVERY`); the weight is written s0/(s0 + s), the same as
1/(1 + s/s0).

The sensor was removed on 2026-12-20, so what follows on it is history. On
turbigen's `examples/radial_compressor.yaml`, an H mesh of one block, with
`lag_mgrid` 0.5, the steps of a cold start until the loss stayed within 1 per
cent of its final value were:

| sensor_mgrid | L2 fac 0.2 | L2 0.3 | L2 0.4 | L3 0.2 | L3 0.3 | L3 0.4 |
|---|---|---|---|---|---|---|
| off | 2080 | 1720 | diverged at 50 | 1740 | 1420 | diverged at 26 |
| 0.004 | 2260 | 1920 | 1700 | 2060 | 1720 | 1520 |
| 0.002 | 2360 | 2040 | 1820 | 2220 | 1880 | 1680 |
| 0.001 | 2520 | 2220 | 2000 | 2420 | 2120 | 1900 |

It made `fac_mgrid` 0.4 stable, but no faster than 0.3 without it.

At `fac_mgrid` 0.25 without the sensor, steps to 1 per cent against `cfl`:

| cfl | 3.5 | 4 | 4.25 | 4.5 | 4.75 | 5 |
|---|---|---|---|---|---|---|
| 2 levels | 2160 | 1880 | 1780 | 1680 | diverged at 92 | diverged at 29 |
| 3 levels | 1780 | 1540 | 1460 | 1400 | diverged at 35 | diverged at 20 |

The final residual is the same at 3.5 and 4, and by 4.5 up to 75 per cent higher.
The defaults became 3 levels at `fac_mgrid` 0.25 and `cfl` 4, on which turbigen's
six examples all settle.

The runs are in turbigen's `runs/mgcap`, which is gitignored and so only on the
machine they ran on: `<case>.out` is each console log, `<case>/` its run
directory (diverged runs keep `grid.emb`), and `capped_run.py` the wrapper the
per-block depth caps used, and `noguard_run.py` the wrapper that restores
the old depth rule. The duct scripts and the offline analyses were in a
session scratchpad and are not kept, except `tools/mg_lag_probe.py` in ember.

## Summary

- With the config's settings (`dampin` 10, `fac_mgrid` 0.2) the OH compressor
  does not converge with multigrid at either depth: at 2 levels it diverges at
  step 895, at 3 levels at step 542. With multigrid off it converges, on the
  current trailing edge and on a blunt one.
- The divergences start at two places: the hub corner of the round trailing
  edge, and the blade tip over the inducer leading edge (the tip edge, the tip
  gap and the casing above). Both are where the flow expands hard round a
  convex edge, and usually a single node goes to non-positive pressure.
- It is not a start-up transient: restarts from converged fields diverge too,
  about twice as late.
- Ruled out as causes: misaligned coarse cells across block interfaces (duct
  tests and per-block depth caps), wall-node velocity (tangency prototype), a
  single bad coarse increment (positivity cap prototype), over-driving of small
  cells by the coarse time step (ratio at or below 1 at the sites), CFL (an
  earlier session's CFL 3 runs fail at the same corner), and edge resolution or
  shape (finer or blunter edges move the failure to the other corner).
- The H mesh, with the same design and solver settings, converges at 3 levels.
  Most likely because it has neither feature: a capped cusp instead of a round
  trailing edge, and a zero-thickness tip with no tip face. Not yet tested
  directly.
- `dampin` 10 to 3 converges at 2 and 3 levels with a config change only, but
  stalls at about 6e-8 and is not acceptable for production.
- A sensor-weighted multigrid (ember prototype `EMBER_MG_SENSOR`): the JST
  pressure sensor, maximised over each cube at the block's deepest level,
  scales down both the residual entering the coarse sums and the correction
  injected back. With s0 0.00125, p 1 it runs 3 levels at the default `dampin`
  10 for 6000 steps without diverging, but past step 3000 a slow mode grows at
  the round trailing edge and in the tip gap (the saved, time-averaged field is
  still as converged as no multigrid's).
- The sensor plus `sf2` 0.4 runs 3 levels stably for 6000 steps at the default
  `dampin` 10: the residual flat at the no-multigrid floor (1.39e-8 against
  1.36e-8), mass flow settled 1000 steps sooner than without multigrid, and
  eta_tt, PR_tt and loss unchanged within the run-to-run spread. Either change
  alone fails. Shown on this case only.
- Other prototypes that did not help: leaving wall cells out of the coarse sums
  (moves the failure), the positivity cap (reverted), separate fine and coarse
  limiters (slightly worse, removed), wall-node tangency.
- The root cause found later: the dissipation is a post-step filter, so at a
  converged state the residual balances it rather than vanishing, and plain
  block-sum multigrid keeps pushing a converged solution, hardest at the
  corners. `Solver.lag_mgrid` corrects the block sums by the previous step's
  realised change so the coarse correction vanishes at convergence. With it
  the config's settings converge at 2 levels and at 3 (with the tip-gap
  block, 8 cells by 8 across, held to 2), restarts at those settings hold, eta_tt matches no multigrid, and the
  loss settles
  2.6 to 3 times sooner. At production settings with the sensor it matches
  no multigrid and settles 17 per cent sooner, 26 per cent with the sensor
  at 0.004 or `expon_mgrid` 1; without the sensor it settles faster but
  cannot hold the converged state at the tip. Scree with IRS converges with
  the lag and no sensor, but 2.5 times slower in wall time than RK4. See
  the last section of 7.

## 1. Coarse cells across block interfaces: duct tests

Ember's multigrid is a per-block Denton block sum: coarse cells are counted
from each block's own origin, no coarse correction crosses a patch, and a block
coarsens only as deep as its cell counts divide by two
(`Block.n_levels_max`). Two whole blocks butted together therefore always
share a coarse-cell line at their interface; misalignment only happens where
one face carries several patches with edges off the `2**L` lattice. On the OH
mesh that is the main O block's outer face (patch edges at i = 26, 66, 122,
162) and the tip-gap blocks; the H mesh is one block with every patch edge on
the 8-cell lattice.

Two scripts (not kept) isolate it, with the compressor's
solver settings:

- `mg_duct.py`: straight duct 104 x 32 x 32, Mach 0.5, split spanwise into a
  whole-length block A and B0 | B1 | B2, with B1 aligned or 4 cells off A's
  level-3 lattice.
- `mg_slab.py`: duct 104 x 40 x 32 with a tanh shear layer (Mach 0.75 to
  0.25) and an 8-cell slab block in it, whole-length, aligned, or 4 cells off.
  At 3 levels one coarse cell fills the slab's height, as in the tip gap.

| sheared slab duct | steps to 1e-7 (L0/L2/L3) | final residual (L0/L2/L3) |
|---|---|---|
| one block | 250 / 200 / 200 | 2.47e-8 / 2.45e-8 / 2.45e-8 |
| slab, whole length | 250 / 200 / 200 | 2.79e-8 / 2.75e-8 / 2.75e-8 |
| slab, aligned cuts | 250 / 200 / 200 | 3.30e-8 / 3.21e-8 / 3.21e-8 |
| slab, offset cuts | 250 / 200 / 200 | 3.48e-8 / 3.40e-8 / 3.40e-8 |

No run diverged. Multigrid shifts every layout by the same 2 to 3%; misaligned
coarse cells, a thin block and neighbours at different depths have no effect
on it. More blocks raise the residual floor, but equally with multigrid off.

## 2. Which blocks: per-block depth caps on the compressor

`capped_run.py` wraps `turbigen run`, capping chosen blocks' multigrid depth
through `MG_CAP` (it patches `Block.n_levels_max`; ember unchanged). All runs at
`n_levels: 3` unless every block is capped.

| case | held to 2 levels | diverged at | where |
|---|---|---|---|
| base | none | 542 | `row0_tipO` i=110 j=8 k=0: casing over the tip edge |
| tipO2 | `row0_tipO` | 586 | `row0_O` i=108 j=96 k=1: casing over the tip edge |
| O2 | `row0_O` | 853 | `row0_O` i=203 j=0 k=0: hub, trailing edge |
| only_tipO3 | all but `row0_tipO` | 897 | `row0_O` i=203 j=0 k=0 |
| all2 | all | 895 | `row0_O` i=203 j=0 k=0 |
| plainL2 | (n_levels 2, no wrapper) | 895 | `row0_O` i=203 j=0 k=0 |

plainL2 reproduces all2 to the digit (min P_nd -0.1985), so the wrapper is
exact. Two separate failures: at any depth, the hub corner of the trailing
edge; with level 3 in the main or tip-gap O block, earlier, at the tip over
the leading edge. The 3-level failure sits beside patch edges that are on the
lattice.

## 3. The hub corner at the trailing edge

`row0_O` i = 203 is the apex of the round trailing edge at the hub
(r = 220.8 mm). Its radius of curvature is 0.40 mm there, covered by about
12 nodes 110 to 140 um apart.

At step 895 (plainL2) the hub section is still loaded at the trailing edge:
2.4 bar on one side against 1.3 bar on the other, where mid-span has 1.6 bar on
both. The flow wraps round the edge at Ma_rel 1.4 to 1.7, the corner node
reaches -0.07 bar and T = -82 K. Its velocity is 555 m/s, 547 m/s of it
pointing into the blade; one node up the span 275 m/s, on the flank 0.5 m/s.
Ember's walls are Denton style: wall faces carry no mass flux, but nothing holds
a wall node's own velocity tangent to the wall.

The stationary diffuser hub starts at r = 279.7 mm, well downstream, and is not
involved.

A blunter trailing edge (`TE_ratio`, trailing edge over maximum thickness):

| run | TE_ratio | hub TE radius | diverged at | where |
|---|---|---|---|---|
| plainL2 | 0.35 | 0.40 mm | 895 | hub, trailing edge |
| te07 | 0.7 | 0.81 mm | 725 | `row0_O` i=108 j=88 k=0: tip edge at the leading edge |
| te10 | 1.0 | 1.20 mm | 851 | `row0_tipO` i=114 j=0-1: tip face at the leading edge |

At TE_ratio 0.7 the hub trailing edge peaks at Ma_rel 0.83 with 0.43 bar
minimum: cured. Both blunt runs then fail at the tip leading edge instead,
somewhat sooner, perhaps through the operating point moving with the thicker
blade (not checked).

## 4. The tip over the inducer leading edge

On te10 the nose at the tip has a 0.32 mm radius at `row0_O` i = 104,
covered by about 9 nodes 68 to 110 um apart (`ds_LE: 0.005` halves the
default spacing there). The flow arriving at the tip is already at Ma_rel 1.0
to 1.2, by design: the committed config's comment noted Ma1_rel 0.55 left the
leading edge near sonic at the tip, and this design has 0.6. Round the nose it
over-expands to Ma_rel 2.1 to 2.4 on the blade face, 4.7 at the casing above the
tip edge, and 4.2 on the tip face inside the gap, at 6 to 10 kPa. Every
leading-edge failure is on that tip edge or beside it.

## 5. Why OH differs from H

The H run (capped cusp, 3 levels) converged on the same design: PR_tt 2.115,
eta_tt 0.936, peak Ma_rel 1.78 within 2 mm of the tip leading edge. The H mesh
has neither failure site:

1. A capped cusp trailing edge gives no round edge for the hub flow to wrap
   round.
2. Its tip gap is the two blade faces made periodic with each other over
   j = 64 to 72: a zero-thickness tip, with no tip face and no convex edge
   along the nose. OH resolves a real tip face meeting the nose at 90 degrees.

Both OH failure sites are convex corners where two walls meet, carrying a
supersonic expansion.

## 6. Why multigrid differs from no multigrid

| run | levels | result | PR_tt | eta_tt | tip LE peak Ma_rel |
|---|---|---|---|---|---|
| L0 (TE_ratio 0.35) | 0 | converged | 2.125 | 0.951 | |
| te10L0 (TE_ratio 1.0) | 0 | converged | 2.123 | 0.949 | 1.45 |
| te10 | 2 | diverged at 851 | | | 6.3 |
| H, cap3_L3 | 3 | converged | 2.115 | 0.936 | 1.78 |

The fine march handles both sites. Multigrid's residuals instead climb from
step 500 (2 levels: 1.2e-7 at 500 to 2.3e-7 at 800) until a node goes
negative.

Not over-driving of small cells: on damp3's converged field the cube's
volume-weighted harmonic-mean dt/vol over each cell's own is 0.34 to 1.0 at
level 3 at the three failure sites in `row0_O` (block-wide p99 1.8, max 2.7),
so those cells are if anything under-driven; only the tip face inside the gap
reaches 1.43. Weighting the injected correction by each cell's own time step
would not help.

The kernel (`mg_restrict_levels`, `mg_fine_scatter_tile` in ember's
`scree.f90`) sums the fine residuals over each `2**L` cube, multiplies by the
cube's volume-weighted harmonic mean time step and
`fac_mgrid / b**2 * expon_mgrid**-(L-1)`, and adds the same conserved
increment to every cell in the cube. For a smooth error each level adds 0.4 of
a fine step (1.8 times in all at 2 levels, 2.2 at 3). At the tip nose a level-2
cube is 0.3 to 0.45 mm and a level-3 cube 0.6 to 0.9 mm, against a nose about
1 mm round: the correction spreads the one-signed residual of the whole
expansion evenly, wall-corner nodes included. The `dampin` limiter clips each
increment against the block's mean increment, and knows nothing of how much
internal energy the node has left. The deeper the level, the bigger the cube
and the sooner it fails.

## 7. Making the correction safer

### Config-only checks (2 levels, current trailing edge)

| run | change | result |
|---|---|---|
| fac01 | `fac_mgrid` 0.2 to 0.1 | converged: PR_tt 2.107, eta_tt 0.949, mdot 5.006, Alpha2_rel -62.1, final residuals 5.2e-8 to 1.0e-7 |
| damp3 | `dampin` 10 to 3 | converged: PR_tt 2.111, eta_tt 0.949, mdot 5.005 (target 5.0), Alpha2_rel -62.0, final residuals 2.6e-8 to 5.6e-8 |
| maskwall | `EMBER_MG_MASK=wall`: wall cells left out of the coarse sums (a prototype from an earlier session, since removed) | diverged at 1080 (unmasked: 895). The hub trailing edge survived; the tip over the leading edge failed instead, over a region (`row0_O` i 100-119, j 81-96, k 0-8, 780 nodes, min P_nd -338) rather than one node |

### Config-only checks at 3 levels

| run | change | result |
|---|---|---|
| damp3L3 | `dampin` 10 to 3 | converged: PR_tt 2.113, eta_tt 0.949, mdot 5.034, Alpha2_rel -62.1, final residuals 3.1e-8 to 5.9e-8 |
| fac01L3 | `fac_mgrid` 0.2 to 0.1 | diverged at 1588 (default 3 levels: 542), hub trailing edge `row0_O` i=205 |

`dampin: 3` is enough for the OH compressor at 3 levels, with no ember
change. Halving the correction only delays the failure.

### Convergence with `dampin` 3

Energy residual in the main march:

| step | L0, no multigrid | damp3, 2 levels | damp3L3, 3 levels |
|---|---|---|---|
| 500 | 7.3e-8 | 9.9e-8 | 9.5e-8 |
| 1000 | 3.4e-8 | 6.1e-8 | 9.0e-8 |
| 1900 | 1.9e-8 | 5.6e-8 | 5.9e-8 |

Stable, but the local residual stalls three times higher than with no
multigrid. Where multigrid does help is the global mass flow: both `dampin` 3
runs settle on the 5.0 kg/s target, while L0's reported mass flow is 3% low.
That figure is taken from L0's field averaged over its last 500 steps, while
it was still settling: the throttle's own error was -0.5% at step 1900.

### Positivity cap on the coarse part (ember prototype, reverted)

Was in `../ember` as `mg_pos.f90`, `mg_pos_state.c` and edits to the scatter
tile and `solver.py`; removed after these runs, leaving ember as it was.

- `EMBER_MG_POS=alpha` turns it on (RK only, perfect fluid only); unset, the
  kernel skips the pass and the march is unchanged (ember's multigrid tests
  pass; the slab duct reproduces its residual to the digit).
- After each cell's increment is assembled, and before `dampin`, it splits off
  the fine part (`scale * dt_vol * q`) and keeps the largest fraction of the
  coarse part, from 1 halving to 1/16 and then 0, that leaves every one of the
  cell's eight nodes with density and rho (u + cv T_dtm), proportional to
  pressure, at least alpha of their present values. ember's u is measured from
  a datum, hence the cv T_dtm. That quantity is concave in the conserved
  variables, so a node's averaged increment, and any further scaling by
  `dampin`, keep the bound.
- Node radii (`block.r_nd`), alpha and the offset are kernel arguments; nothing
  is allocated or copied per step. Every 100 steps the solver logs how many
  cell-stage corrections it cut.

| run | levels | result | cells capped |
|---|---|---|---|
| posL2 | 2 | diverged at 894, hub trailing edge `row0_O` i=203 (uncapped: 895, same node) | 39 to 1157 per 100 steps |
| posL3 | 3 | diverged at 593, tip face past the leading edge `row0_tipO` i=107 (uncapped: 542) | 111 rising to 17,606 per 100 steps |

The cap does not rescue either depth. At 2 levels it changes almost nothing,
so no single coarse increment takes a node through zero: the corner state
degrades over hundreds of steps until a step the cap permits finishes it. At
3 levels the cap fires ever more often as the instability grows round it. What
does work is weakening multigrid everywhere (`dampin` 3, `fac_mgrid` 0.1),
which changes how the march evolves near the corners rather than the size of
one step.

### Separate limiters for the fine and coarse parts (ember prototype)

`EMBER_DAMPIN_COARSE=d` (RK only; removed from `../ember` after these
runs): the fine part
of each cell's increment soft-clipped at `dampin` times the block mean
increment, the coarse part at d times it, each by its own factor.

| run | levels | fine / coarse limit | diverged at | where |
|---|---|---|---|---|
| splitL2 | 2 | 10 / 3 | 936 (default: 895) | `row0_O` i=110 j=88 k=0: tip edge at the leading edge |
| splitL3 | 3 | 10 / 3 | 499 (default: 542) | `row0_O` i=3 j=0 k=0: hub, trailing edge |

No help, and slightly worse at 3 levels. Where the fine and coarse parts have
opposite signs the single limiter sees a small total and leaves it, but the
split clips the coarse part and passes the fine part, so the net increment
grows. Near convergence the coarse correction often does oppose the fine term.
`dampin` 3 works by clipping the combined increment where the two add.

### Transient or steady? Restarts from converged fields

Restarted from the converged no-multigrid field (`L0/restart.npz`), default
settings (`dampin` 10, `fac_mgrid` 0.2):

| run | levels | diverged at | where |
|---|---|---|---|
| rsL2 | 2 | 1653 (cold start: 895) | `row0_O` i=113 j=96 k=0: casing corner over the tip, leading edge |
| rsL3 | 3 | 1069 (cold start: 542) | `row0_O` i=110 j=96 k=0: casing corner over the tip, leading edge |
| d10fromd3 | 2, from the converged damp3 field | 1817 | `row0_O` i=109-111 j=96 k=0-2: casing corner over the tip, leading edge |

At default settings the converged OH solution is unstable under multigrid at
both depths: a converged start only roughly doubles the time to failure. From
a converged start the tip leading edge goes first even at 2 levels; the hub
trailing edge only wins from a cold start. `dampin` 3 and `fac_mgrid` 0.1 are
therefore stability fixes at 2 levels, not just a way through the start.

### Mesh refinement round the edges

| run | mesh | start | levels | diverged at | where |
|---|---|---|---|---|---|
| tf5L2, tf5L3 | `mesh.tune.turn_fine` 10 to 5 (tip nose 9 to 19 nodes, hub TE 10 to 12, 0.77 to 0.99 M cells) | cold | 2, 3 | 92, in the soft start | `row0_O` i=249/256 j=73-74: round trailing edge at 75% span |
| tf5rsL3 | `turn_fine` 5 | converged L0 field | 3 | 1050 (default mesh: 1069) | `row0_O` i=249-250/256 j=1-3: trailing edge near the hub |
| dsle25L3 | `ds_LE` 0.005 to 0.0025 | cold | 3 | 542, as base | as base |

`ds_LE` 0.0025 makes a mesh identical to 0.005: at a tight edge `turn_fine`
sets the spacing, so there is no setting that refines the leading edge alone.
Doubling the nodes round the tip nose stops the tip leading-edge failure, and
the instability moves to the round trailing edge, which `turn_fine` 5 also
sharpens (measured hub radius 0.42 to 0.25 mm) so far that the cold start
fails there without multigrid. As with the blunt trailing edge, curing one
corner hands the failure to the other: resolution is not the root cause.

### Wall-node tangency (ember prototype)

`EMBER_WALL_TANGENT=all|edge` (a prototype on `mg-sensor-prototypes`,
since removed): after each RK stage, before
the boundary conditions, remove the momentum component along each adjacent
wall's normal at wall nodes, in the block's rotating frame, holding internal
energy. Normals come from the wall faces' area vectors, one per face family,
orthonormalised, so a two-wall edge keeps only velocity along the edge. Node
lists and normals are built once per block. `edge` acts only where two or more
walls meet (209 nodes, all in `row0_O`).

| run | mode | levels | diverged at | where |
|---|---|---|---|---|
| wtedgeL3 | edge | 3 | 542 (default: 542) | `row0_tipH` i=1 j=8 k=15: casing over the tip gap |
| wtallL3 | all | 3 | 553 (default: 542) | `row0_tipO` i=113 j=0 k=7: tip face past the leading edge |

No help. With every wall node held tangent the tip still goes at the same
step, so the velocity into the wall at the hub corner was a symptom, not the
cause, and the tip instability is not a wall-node effect.

### Where multigrid goes unstable, and a sensor for it

Ground truth from the restarts that started converged and diverged (rsL3,
rsL2, d10fromd3), against the converged L0 field on the same mesh. A plain
pressure difference is dominated by the operating point moving (multigrid
runs report the target mass flow, L0 reports 3% less), so the measure is the growth
of node-to-node roughness, the JST pressure sensor
|P+ - 2P + P-| / (P+ + 2P + P-):

| block | nodes roughened (rsL3 / rsL2 / d10fromd3) | where |
|---|---|---|
| `row0_tipO` | 23% / 25% / 24% | round the leading edge, i 90-121 |
| `row0_tipH` | 5.5% / 6.9% / 7.5% | its start, i 1-4 |
| `row0_O` | about 3% | full span, round the leading edge or the trailing-edge wrap |
| others | under 0.25% | |

Zone tests, multigrid off only in the tip-gap blocks (`MG_CAP=row0_tipO=0,row0_tipH=0`):

| run | levels | diverged at | where |
|---|---|---|---|
| tip0L3 | 3 | 565 (default: 542) | `row0_O` i=106 j=88 k=0: tip edge at the leading edge |
| tip0L2 | 2 | 809 (default: 895) | `row0_O` i=0/208 j=0 k=0: hub, trailing edge |

So the sensor must cover the tip gap, the main O block's tip edge round the
leading edge, and the hub trailing-edge corner. On the converged L0 field the
JST sensor, taken as its largest over each level-2 cube, does: at 0.005 it
flags 3% of the domain, 90% of the cubes at the tip edge round the leading
edge, 76% at the hub trailing edge, 58% round the leading edge in the tip gap.
Pointwise it is a poor predictor (top 5% of nodes cover under half the
roughened ones); at cube level it is selective.

### Sensor-weighted multigrid (ember prototype)

`EMBER_MG_SENSOR=s0` (`mg-sensor-prototypes`: `_fortran/mg_sensor.f90`,
the scatter tile and RK kernels in `scree.f90`, `solver.py`, and the two
kernel tests' arguments). Per cell, the JST sensor's largest value over its 8
nodes and then over its cube gives w = 1/(1 + (s/s0)**p); the residual
entering the coarse sums and the coarse correction injected back are both
multiplied by w. For the runs in this subsection p = 2 and the cube is the
level-2 one; later options are the exponent (`EMBER_MG_SENSOR_POW`), the cube's
level (`EMBER_MG_SENSOR_CUBE`, now defaulting to the block's deepest level)
and widening the damped region (`EMBER_MG_SENSOR_DILATE`). Weights refreshed every `EMBER_MG_SENSOR_EVERY` steps
(default 10) into arrays allocated once per block; nothing allocated per step;
off, the march is unchanged. On the converged L0 field at s0 = 0.005 it damps
3.6% of cells below 0.5 (42% of `row0_tipO`, 6.9% of `row0_O`).

| run | levels | result | PR_tt | eta_tt | mdot | residual at 500 / 1000 / 1900 | cells damped below 0.5 |
|---|---|---|---|---|---|---|---|
| sensL2 | 2 | converged, 2000 steps | 2.109 | 0.949 | 5.026 | 1.1e-7 / 1.1e-7 / 1.1e-7 | about 24% |
| sensL3 | 3 | converged, 2000 steps | 2.106 | 0.948 | 5.052 | 1.4e-7 / 2.8e-7 / 3.5e-7 | 7% rising to 33% |

The first runs to finish with multigrid on and the default `dampin` 10, but
not truly converging: sensL2 stalls, sensL3 creeps up while the damped
fraction grows.

Weights computed once from the soft-start solution and frozen
(`EMBER_MG_SENSOR_EVERY` very large) are worse, which suggests the growing damped
region was not the sensor feeding on itself but the sensor following an
instability that really spread, without damping it hard enough:

| run | levels | result | residual at 500 / 1000 / 1900 |
|---|---|---|---|
| frzL2 | 2 | finished 2000 steps, PR_tt 2.109, eta_tt 0.948, mdot 5.032 | 1.1e-7 / 1.3e-7 / 5.2e-7 |
| frzL3 | 3 | diverged at 891, hub trailing edge `row0_O` i=2-4 | |

Stronger damping, s0 halved to 0.0025 (weights refreshed every 10 steps). On
the converged L0 field this damps 7.7% of cells below 0.5 (13% of `row0_O`,
56% of `row0_tipO`; hub trailing edge mean w 0.19, tip edge at the leading
edge 0.02):

| run | levels | result | PR_tt | eta_tt | mdot | residual at 500 / 1000 / 1500 / 1900 | cells damped below 0.5 |
|---|---|---|---|---|---|---|---|
| s25L2 | 2 | finished 2000 steps | 2.111 | 0.949 | 5.008 | 9.2e-8 / 5.3e-8 / 6.2e-8 / 5.6e-8 | 46% after the soft start, settling at about 19% |
| s25L3 | 3 | finished 2000 steps | 2.111 | 0.949 | 5.021 | 1.0e-7 / 7.7e-8 / 9.6e-8 / 1.3e-7 | 46%, falling to 23%, creeping back to 29% |
| L0 (for comparison) | 0 | converged | 2.125 | 0.951 | 4.853 | 7.3e-8 / 3.4e-8 / 2.2e-8 / 1.9e-8 | |

At 2 levels this is stable with the default `dampin` 10, plateauing where
`dampin` 3 did (about 5.6e-8), but by damping about a fifth of the domain. At
3 levels the residual falls to step 1000 and then drifts back up as the damped
region grows again. Neither beats no multigrid on the residual; both hold the
mass flow target. The damped fraction peaks right after the soft start, so the
early main march is the roughest stretch.

Wall time is not comparable with the other runs: these shared the machine
with two more runs for part of the march (about 20 minutes instead of 11).

Dilating the damped region by one cube in every direction
(`EMBER_MG_SENSOR_DILATE=1`, s0 = 0.005; on the converged L0 field 10.5% of
cells damped, 21% of `row0_O`, 90% of `row0_tipO`, hub trailing edge mean w
0.12):

| run | levels | result | PR_tt | eta_tt | mdot | residual at 500 / 1000 / 1500 / 1900 | cells damped below 0.5 |
|---|---|---|---|---|---|---|---|
| dilL2 | 2 | finished 2000 steps | 2.112 | 0.949 | 5.010 | 1.1e-7 / 6.4e-8 / 6.0e-8 / 7.3e-8 | 44%, settling at about 19-22% |
| dilL3 | 3 | finished 2000 steps | 2.110 | 0.949 | 5.018 | 1.1e-7 / 1.4e-7 / 1.8e-7 / 2.5e-7 | 44%, falling to 27%, rising to 39% |

No better than s0 = 0.0025 without dilation: 2 levels plateaus at about
6-7e-8, 3 levels drifts up while the damped region grows. Damping wherever the
sensor fires stabilises 2 levels but does not let either depth converge below
the plateau, and at 3 levels it chases an instability that keeps spreading.

A gentler roll-off, w = 1/(1 + (s/s0)**p) with p = 1 instead of 2
(`EMBER_MG_SENSOR_POW=1`, s0 = 0.0025). On the converged L0 field the same
7.7% of cells fall below 0.5, but 64% are below 0.9 instead of 27% (mean w
0.80 against 0.88), while the corners keep a little more (hub trailing edge
0.29, tip edge at the leading edge 0.07):

| run | p | levels | PR_tt | eta_tt | mdot | residual at 500 / 1000 / 1500 / 1900 | cells damped below 0.5 |
|---|---|---|---|---|---|---|---|
| p1L2 | 1 | 2 | 2.112 | 0.949 | 5.000 | 1.0e-7 / 4.6e-8 / 3.8e-8 / 3.1e-8 | 46% falling steadily to 13% |
| p1L3 | 1 | 3 | 2.111 | 0.949 | 5.015 | 1.1e-7 / 6.7e-8 / 7.0e-8 / 7.3e-8 | 46%, settling at 20-23% |
| s25L2 | 2 | 2 | 2.111 | 0.949 | 5.008 | 9.2e-8 / 5.3e-8 / 6.2e-8 / 5.6e-8 | settling at about 19% |
| s25L3 | 2 | 3 | 2.111 | 0.949 | 5.021 | 1.0e-7 / 7.7e-8 / 9.6e-8 / 1.3e-7 | creeping to 29% |
| p05L2 | 0.5 | 2 | 2.112 | 0.949 | 4.984 | 1.0e-7 / 4.7e-8 / 3.4e-8 / 2.5e-8 | 45% falling steadily to 11% |
| p05L3 | 0.5 | 3 | 2.110 | 0.949 | 5.005 | 1.1e-7 / 7.2e-8 / 7.8e-8 / 6.1e-8 | 46%, settling at about 20% |

The best multigrid runs so far. At 2 levels the residual keeps falling
(3.1e-8 at step 1900, still above no multigrid's 1.9e-8) while the damped
region shrinks, and the mass flow lands exactly on target. At 3 levels it no
longer drifts up but holds at about 7e-8 with a steady damped fraction. Both
at the default `dampin` 10.

p = 0.5 continues the trend (on the converged L0 field 97% of cells below
0.9, mean w 0.69; corners 0.38 and 0.20): 2 levels reaches 2.5e-8 at step
1900, still falling and the closest yet to no multigrid's 1.9e-8, and 3 levels
edges down to 6.1e-8. A gentler roll-off is better for the residual. As p falls
the weight tends to a uniform 0.5 everywhere; since it scales both the
restricted residual and the injected correction, that is a quarter of the
coarse correction, like `fac_mgrid` 0.05 (untested; 0.1 alone diverged at 3
levels). p = 0.5 keeps much stronger damping at the corners than elsewhere.

### Tuning the sensor at 3 levels

All at 3 levels, default `dampin` 10, cold start. Weights on the converged L0
field, then the run:

| run | s0 | p | L0 field: below 0.5 / mean w / hub TE / tip LE | residual at 500 / 1000 / 1500 / 1900 | fall 500 to 1900 | damped at steps 100 / 900 / 1900 | mdot error under 0.5% from | Po_out within 1% from |
|---|---|---|---|---|---|---|---|---|
| p05L3 | 0.0025 | 0.5 | 7.7% / 0.69 / 0.38 / 0.20 | 1.1e-7 / 7.2e-8 / 7.8e-8 / 6.1e-8 | 1.7x | 46 / 20 / 20% | 1500 | 1200 |
| t3C | 0.0025 | 0.25 | 7.7% / 0.61 / 0.44 / 0.33 | 1.2e-7 / 6.0e-8 / 5.8e-8 / 5.5e-8 | 2.1x | 45 / 20 / 17% | 1600 | 1300 |
| t3A | 0.00125 | 0.5 | 18% / 0.62 / 0.30 / 0.15 | 1.1e-7 / 5.8e-8 / 3.1e-8 / 2.6e-8 | 4.2x | 68 / 38 / 25% | 1600 | 1300 |
| t3B | 0.00125 | 1 | 18% / 0.70 / 0.18 / 0.04 | 1.0e-7 / 4.6e-8 / 2.5e-8 / 2.0e-8 | 5.1x | 68 / 36 / 24% | 1600 | 1300 |
| t3D | 0.000625 | 0.5 | 37% / 0.55 / 0.24 / 0.11 | 9.7e-8 / 4.9e-8 / 2.5e-8 / 1.9e-8 | 5.1x | 85 / 59 / 42% | 1700 | 1400 |
| L0, no multigrid | | | | 7.3e-8 / 3.4e-8 / 2.2e-8 / 1.9e-8 | 3.9x | | never | 1600 |
| damp3L3 | | | | 9.5e-8 / 9.0e-8 / 6.6e-8 / 5.9e-8 | 1.6x | | 1400 | 1000 |

PR_tt 2.109 to 2.114 and eta_tt 0.949 to 0.950 throughout. A lower
threshold fixes 3 levels: t3B (s0 0.00125, p 1) and t3D (s0 0.000625, p 0.5)
bring the residual down to no multigrid's level (2.0e-8 and 1.9e-8 at step
1900, falling 5 times over the march, faster than no multigrid's 3.9). The
damping has to bite hard at the corners: t3C, which leaves them the most
(0.44 and 0.33), stalls. The price is the global speed-up: the more of the
domain is damped, the closer settling gets to no multigrid (t3D, damping 42%
at the end, needs 1700 steps for the mass flow, against 1500 for p05L3, 1400
for `dampin` 3, and never within 0.5% without). t3B is the best balance: the
residual of no multigrid, mass flow settled by 1600, Po_out by 1300, and a
damped fraction falling to 24%.

### t3B's settings at 2 levels, and for longer at 3

| run | levels | steps | PR_tt | eta_tt | mdot | residual at 500 / 1000 / 1500 / 1900 | fall | damped at 100 / 900 / 1900 | mdot error under 0.5% from | Po_out within 1% from |
|---|---|---|---|---|---|---|---|---|---|---|
| t3BL2 | 2 | 2000 | 2.115 | 0.950 | 4.975 | 1.0e-7 / 4.0e-8 / 2.5e-8 / 1.9e-8 | 5.3x | 68 / 34 / 21% | 1700 | 1400 |
| p05L2 (for comparison) | 2 | 2000 | 2.112 | 0.949 | 4.984 | 1.0e-7 / 4.7e-8 / 3.4e-8 / 2.5e-8 | 4.2x | 45 / 18 / 11% | 1600 | 1300 |

At 2 levels the same trade-off as at 3: the no-multigrid residual, 100 steps
slower to settle than p05L2.

t3Blong, 3 levels for 4000 steps:

| main-march step | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 3900 |
|---|---|---|---|---|---|---|---|---|
| residual | 1.0e-7 | 4.6e-8 | 2.5e-8 | 2.0e-8 | 2.7e-8 | 3.4e-8 | 4.8e-8 | 5.3e-8 |
| damped below 0.5 (logged 100 steps earlier) | 51% | 36% | 26% | 24% | 28% | 32% | 35% | 40% |
| mdot error | | -2.0% | -0.6% | +0.3% | +0.1% | -0.1% | 0.0% | 0.0% |

The first 2000 steps reproduce t3B; after that the residual turns and climbs
back to 5.3e-8 while the damped region grows to 40%. The global answer is
unaffected (mass flow on target, PR_tt 2.118, eta_tt 0.950) and it does not
diverge within 4000 steps, but at 3 levels the sensor delays the instability
rather than removing it. The 2-level runs have not been run past 2000 steps.

### 3 levels, 4000 steps: targeting the coarsest level

All on top of t3B (s0 0.00125, p 1), default `dampin` 10, cold start, 8
threads each, four at once:

| run | change from t3B | residual at 1000 / 2000 / 2500 / 3000 / 3500 / 3900 | damped at 900 / 1900 / 2900 / 3900 | PR_tt | eta_tt | mdot |
|---|---|---|---|---|---|---|---|---|
| t3Blong | none | 4.6e-8 / 2.0e-8 / 2.7e-8 / 3.4e-8 / 4.8e-8 / 5.3e-8 | 36 / 24 / 32 / 40% | 2.118 | 0.950 | 5.000 |
| t3E | `expon_mgrid` 3 | 4.1e-8 / 1.8e-8 / 1.5e-8 / 1.6e-8 / 1.8e-8 / 2.1e-8 | 34 / 21 / 21 / 25% | 2.124 | 0.950 | 4.994 |
| t3F | `expon_mgrid` 4 | 4.0e-8 / 1.7e-8 / 1.5e-8 / 1.4e-8 / 1.6e-8 / 1.7e-8 | 33 / 21 / 20 / 23% | 2.126 | 0.950 | 4.993 |
| t3G | sensor over level-3 cubes (`EMBER_MG_SENSOR_CUBE=3`) | 4.8e-8 / 2.0e-8 / 1.5e-8 / 1.4e-8 / 1.4e-8 / 1.5e-8 | 49 / 36 / 32 / 33% | 2.127 | 0.951 | 4.999 |
| t3H | s0 halved to 0.000625 | 4.0e-8 / 1.7e-8 / 1.5e-8 / 1.6e-8 / 1.8e-8 / 1.9e-8 | 56 / 40 / 40 / 44% | 2.124 | 0.950 | 4.993 |

All four beat t3B past step 2000: the residual reaches about 1.4e-8 to 1.5e-8
and stays within a factor of 1.5 of its minimum to step 3900, where t3B
climbed 2.7 times. t3G is the closest to stable: 1.38e-8 at 3000, 1.45e-8 at
3900, with a steady damped fraction of about 32%. t3F (`expon_mgrid` 4) is
next and damps the least (20-23%). E and H turn up more after step 3000. Sizing
the sensor's cube to the coarsest level, or weakening that level, is what
matters at 3 levels; a stronger threshold alone helps less. A slight upward
drift remains in every run.

t3G for 6000 steps (`t3Glong`; the sensor's cube now defaults to the
block's deepest level, so this is t3G's setting with no override):

| main-march step | 1000 | 2000 | 3000 | 4000 | 5000 | 5500 | 5900 |
|---|---|---|---|---|---|---|---|
| residual | 4.8e-8 | 2.0e-8 | 1.4e-8 | 1.5e-8 | 1.7e-8 | 1.9e-8 | 2.0e-8 |
| damped below 0.5 | | 36% (1900) | 32% | 33% | 35% | | 38% |

It reproduces t3G to step 4000 and does not diverge. PR_tt 2.123, eta_tt
0.950 and mass flow 5.001 hold, but the logged residual creeps up 40% from
step 3000 to the end while the damped region grows.

A no-multigrid reference run as long (`L0long`, cfl 4, 6000 steps; same
operating point, mdot 5.006, PR_tt 2.128, eta_tt 0.950) flattens at 1.36e-8
from step 4000. The two cross at step 3500:

| main-march step | 2000 | 3000 | 3500 | 4000 | 4500 | 5000 | 5900 |
|---|---|---|---|---|---|---|---|
| L0long, no multigrid | 1.9e-8 | 1.5e-8 | 1.4e-8 | 1.35e-8 | 1.36e-8 | 1.36e-8 | 1.36e-8 |
| t3Glong | 2.0e-8 | 1.4e-8 | 1.4e-8 | 1.5e-8 | 1.6e-8 | 1.7e-8 | 2.0e-8 |

But the creep is in the instantaneous state only. ember replaces the final
field by its average over the last `n_step_avg` steps (500 here), and that is
what is saved and reported. Evaluated on the saved fields, t3G's residual
equals the reference's: total energy residual ratio 1.00, every block within
a few per cent. So past step 3000 multigrid adds a small unsteady wobble on a
mean flow that is as converged as without it, not a drift to a worse solution.
The roughness t3G keeps over the reference sits deep inside damped cubes (all
eight surrounding cells weighted about 0.02), at the main O block's trailing
edge (i 202-205) and round the leading edge in the tip gap: regions marching
without multigrid, moved by the flow around them. The logged residual is
therefore a poor gauge of convergence here; it measures the wobble. It grew
about 40% from step 3000 to 5900, and whether it levels off over much longer
marches is not known.

Restarted from t3G's converged (averaged) field with the same settings,
`n_step_avg` 1 so the saved field is instantaneous, and no soft start
(`snapG`, 4000 steps):

| step | 1000 | 2000 | 3000 | 3500 | 3900 |
|---|---|---|---|---|---|
| snapG, from the converged mean | 1.54e-8 | 1.36e-8 | 1.36e-8 | 1.41e-8 | 1.46e-8 |
| t3Glong, cold start | 4.8e-8 | 2.0e-8 | 1.38e-8 | 1.41e-8 | 1.45e-8 |

It sits exactly on the no-multigrid floor to step 3000, then the creep returns
at the same rate as in t3G's own run (PR_tt 2.127, eta_tt 0.950, mdot on
target). So the converged state is weakly unstable under this setting: the
kick of switching multigrid back on takes about 3000 steps to grow to where
it shows, as the creep in t3G also began about 3000 steps in.

The disturbance itself, snapG's instantaneous field at step 4000 minus t3G's
converged mean, |dP|/P: median 4.5e-4 over the mesh, up to 8.6e-2. The top
0.5% of nodes:

| block | nodes | where | weight of the surrounding cells |
|---|---|---|---|
| `row0_O` | 3666 (1.1%) | the trailing edge, i 201-203, full span, next to the blade | median 0.05, 8% above 0.5 |
| `row0_tipO` | 507 (3.0%) | the tip gap near the leading edge (i 107) and the trailing edge (i 204-205) | median 0.02 |
| `row0_tipH` | 70 (0.4%) | its start | median 0.11 |

It grows where the sensor has already cut multigrid to a few per cent, so
multigrid is not driving it locally. An untested hypothesis: the wake of the
round trailing edge and the tip leakage are close to physically unstable; the
plain pseudo-time march damps them with its small local steps, and multigrid's
larger effective step in the cells round them lets a weak mode (something like
shedding from the blunt edge) grow. That would explain why every fix moves the
failure between the same two features, and why the H mesh, with a cusp and no
tip face, is free of it.

For reference, the axial turbine sweep in `../ember-paper/sweep3` runs
`n_levels: 3` throughout (all 5150 configs), on H meshes, with `expon_mgrid`
2, `fac_mgrid` 0.2, `cfl` 4 and `dampin` 25: 3 levels is the production
setting there, with a looser limiter than this case's 10.

### More second-order smoothing (`sf2`)

The JST sensor that the multigrid sensor uses also drives `adaptive_smoothing`,
so raising `sf2` adds dissipation in the same places. The config's comment keeps
`sf2 * cfl` well under 1.5; 0.4 at cfl 4 is 1.6 (the axial turbine sweep runs
0.5 at cfl 4).

| run | sf2 | sensor | levels | steps | result |
|---|---|---|---|---|---|
| sf03L3 | 0.3 | off | 3 | 4000 | diverged at 586 (sf2 0.2: 542), `row0_O` i=112-113 j=88: tip edge |
| sf04L3 | 0.4 | off | 3 | 4000 | diverged at 586, the same node |
| sf04L2 | 0.4 | off | 2 | 2000 | diverged at 1275 (sf2 0.2: 895), `row0_O` i=201-202 j=0: hub trailing edge |
| sf04G | 0.4 | t3G (s0 0.00125, p 1) | 3 | 4000 | finished: PR_tt 2.131, eta_tt 0.9505, mdot 5.002 |

| main-march step | 1000 | 2000 | 3000 | 3500 | 3900 |
|---|---|---|---|---|---|
| t3Glong (sf2 0.2) | 4.8e-8 | 2.0e-8 | 1.38e-8 | 1.41e-8 | 1.45e-8 |
| sf04G (sf2 0.4) | 4.8e-8 | 1.9e-8 | 1.41e-8 | 1.39e-8 | 1.39e-8 |
| L0long, no multigrid | 3.4e-8 | 1.9e-8 | 1.48e-8 | 1.39e-8 | 1.35e-8 (4000) |

On its own, more smoothing only delays the failure at either depth. With the
sensor it holds the logged residual flat at the no-multigrid floor.

The same for 6000 steps (`sf04Glong`), against the two other 6000-step runs:

| main-march step | 3000 | 4000 | 5000 | 5500 | 5900 |
|---|---|---|---|---|---|
| L0long, no multigrid | 1.48e-8 | 1.35e-8 | 1.36e-8 | 1.36e-8 | 1.36e-8 |
| t3Glong, sensor, sf2 0.2 | 1.38e-8 | 1.48e-8 | 1.73e-8 | 1.89e-8 | 1.98e-8 |
| sf04Glong, sensor, sf2 0.4 | 1.41e-8 | 1.39e-8 | 1.39e-8 | 1.39e-8 | 1.39e-8 |

| run | eta_tt | PR_tt | Ys | mdot | mdot error under 0.5% from | Po_out within 1% of final from |
|---|---|---|---|---|---|---|
| L0long | 0.9503 | 2.128 | 0.05043 | 5.006 | 2600 | 1500 |
| t3Glong | 0.9504 | 2.123 | 0.05026 | 5.001 | 1600 | 1200 |
| sf04Glong | 0.9505 | 2.131 | 0.05033 | 5.004 | 1600 | 1200 |

sf04Glong holds the instantaneous residual flat at 1.39e-8, within 2% of no
multigrid, from step 4000 to the end, with a steady damped fraction of 31%:
the slow creep is gone. It keeps multigrid's speed-up (mass flow within 0.5%
1000 steps sooner than without) and the answer is unchanged within the
run-to-run spread. The sensor stops the fast instability at the corners, which
smoothing alone cannot; the extra smoothing damps the slow mode at the round
trailing edge and in the tip gap that the sensor alone lets grow. eta_tt does
not move measurably with `sf2` (0.9505 for both at 4000 steps, Ys +0.2%, the
size of the run-to-run spread).

### Limiter and gain with the sensor and sf2 0.4

All with the sensor (s0 0.00125, p 1), `sf2` 0.4, 3 levels, 6000 steps, 4
threads each:

| run | dampin | fac_mgrid | residual at 3000 / 4000 / 5000 / 5900 | mdot error under 0.5% from | Po_out within 1% from | eta_tt | PR_tt | Ys |
|---|---|---|---|---|---|---|---|---|
| L0long, no multigrid | 10 | | 1.48e-8 / 1.35e-8 / 1.36e-8 / 1.36e-8 | 2600 | 1500 | 0.9503 | 2.128 | 0.0504 |
| sf04Glong | 10 | 0.2 | 1.41e-8 / 1.39e-8 / 1.39e-8 / 1.39e-8 | 1600 | 1200 | 0.9505 | 2.131 | 0.0503 |
| d25 | 25 | 0.2 | 1.75e-8 / 1.83e-8 / 1.63e-8 / 1.51e-8 | 1500 | 1100 | 0.9505 | 2.127 | 0.0502 |
| d25f04 | 25 | 0.4 | 3.2e-8 / 5.3e-8 / 5.5e-8 / 4.6e-8 | 1400 | 1100 | 0.9502 | 2.122 | 0.0504 |
| f04 | 10 | 0.4 | 9.3e-8 / 8.6e-8 / 9.8e-8 / 1.1e-7 | 1500 | 1200 | 0.9499 | 2.122 | 0.0507 |

`dampin` 25 is a reasonable alternative to 10: slightly faster settling, the
same eta_tt, a residual that wanders more and ends a little higher (1.5e-8,
still falling). `fac_mgrid` 0.4 does not pay: settling improves by only 100 to
200 steps, and with either limiter the march sits in a persistent oscillation
at 3 to 8 times the converged residual; f04 also moves eta_tt down slightly.
`damp_shared` is on in every run here, as the config sets it.

### The H mesh for 6000 steps

`H6000` (`rc_h.yaml`, 3 levels, default settings, no sensor):

| step | 2000 | 3000 | 4000 | 4500 | 5000 | 5500 | 5900 |
|---|---|---|---|---|---|---|---|
| residual | 2.5e-9 | 1.8e-9 | 1.59e-9 | 1.74e-9 | 1.78e-9 | 1.86e-9 | 1.84e-9 |

It too turns up after step 4000, about 17%, but levels off over the last 1000
steps, where t3G on the OH mesh rose 43% from step 3000 and was still rising:
a much weaker form of the same thing, saturating. Its answer differs from the
OH mesh's by more than any solver setting moved it: eta_tt 0.937, PR_tt 2.122,
Ys 0.0646, mdot 4.998, against sf04Glong's 0.9505, 2.131, 0.0503 and 5.004.
That is a mesh effect (cusp against round trailing edge, zero-thickness tip
against a real one, resolution), not checked against anything else here.

### Tuning selective frequency damping (SFD)

Fixed for every run: OH radial compressor, 3 levels, cfl 4, `fac_mgrid` 0.2,
`dampin` 25, `sf2` 0.5 with `sf2_max` 0.3, the sensor at s0 0.001 and p 1,
`n_step_dt` 1 (which SFD needs; the control has it too), 6000 steps, 4 threads
each. Only `gain_filt` and `delta_filt` vary. Scored by `sfd_score.py`.

Round 1:

| run | gain_filt | delta_filt | residual at 1000 | first under 2e-8 | mdot within 0.5% from | Po_out within 1% from | final residual | eta_tt | Ys |
|---|---|---|---|---|---|---|---|---|---|
| L0long, no multigrid | | | 3.4e-8 | 1600 | 2600 | 1500 | 1.36e-8 | 0.9503 | 0.0504 |
| sfd_g0, control | 0 | | 3.7e-8 | 1600 | 1600 | 1200 | 1.33e-8 | 0.9505 | 0.0503 |
| sfd_g05d01 | 0.5 | 0.1 | 2.3e-8 | 1300 | 1600 | 1200 | 1.33e-8 | 0.9505 | 0.0503 |
| sfd_g1d01 | 1 | 0.1 | 2.0e-8 | 1100 | 1600 | 1300 | 1.33e-8 | 0.9505 | 0.0503 |
| sfd_g2d01 | 2 | 0.1 | 1.9e-8 | 1000 | 1800 | 1400 | 1.32e-8 | 0.9505 | 0.0503 |
| sfd_g1d03 | 1 | 0.3 | 2.0e-8 | 1000 | 1800 | 1400 | 1.32e-8 | 0.9507 | 0.0501 |
| sfd_g05d1 | 0.5 | 1 | 2.2e-8 | 1100 | 1900 | 1500 | 1.32e-8 | 0.9512 | 0.0496 |
| sfd_g1d1 | 1 | 1 | 2.1e-8 | 1100 | 2200 | 1900 | 1.32e-8 | 0.9519 | 0.0489 |
| sfd_g2d1 | 2 | 1 | 2.0e-8 | 1000 | 2900 | 2800 | 1.21e-8 | 0.9532 | 0.0476 |

- These base settings are stable on their own: the control holds 1.33e-8
  from step 4000 with no creep, and settles the global quantities as fast as
  any SFD run.
- A wide filter changes the answer: at `delta_filt` 1, eta_tt rises with the
  gain from 0.9505 to 0.9532 and Ys falls from 0.0503 to 0.0476, while mass
  flow settles later (to step 2900). A slow filter lags the flow, so its force
  never dies away within the run. The narrow filter (0.1) leaves the answer at
  the control's values exactly.
- With the narrow filter SFD speeds the residual's early fall (2e-8 at step
  1100 at gain 1, against 1600) without changing global settling; gain 2 is
  faster locally, slower globally.

Round 2, narrower filters and higher gains (same fixed settings):

| run | gain_filt | delta_filt | first under 2e-8 | mdot within 0.5% from | Po_out within 1% from |
|---|---|---|---|---|---|
| sfd_g1d005 | 1 | 0.05 | 1100 | 1600 | 1200 |
| sfd_g2d003 | 2 | 0.03 | 1100 | 1600 | 1200 |
| sfd_g1d003 | 1 | 0.03 | 1200 | 1600 | 1200 |
| sfd_g15d01 | 1.5 | 0.1 | 1000 | 1700 | 1300 |
| sfd_g2d005 | 2 | 0.05 | 1000 | 1700 | 1300 |
| sfd_g4d003 | 4 | 0.03 | 1100 | 1700 | 1300 |
| sfd_g4d005 | 4 | 0.05 | 1000 | 1800 | 1400 |
| sfd_g4d01 | 4 | 0.1 | 1100 | 2000 | 1600 |

Every narrow-filter run, both rounds, gives the same answer (eta_tt 0.9505,
PR_tt 2.129, Ys 0.0503) and the same floor (1.33e-8, no creep). The optimum is
flat: gains 1 to 2 with widths 0.03 to 0.1 lie within 100 steps, the logging
resolution. More gain, or a wider filter, slows the mass flow; gain 4 at 0.1
is the worst of these.

Tuned: `gain_filt` 1, `delta_filt` 0.05 (with `n_step_dt` 1, which SFD
needs). The residual reaches 2e-8 by step 1100 against 1600 without SFD, with
no loss in global settling and an unchanged answer.

Cost, from two 1500-step runs side by side at 4 threads each (`time_dt5`, the
base without SFD at the config's `n_step_dt` 5, and `time_sfd`, the tuned
setting): about 0.307 against 0.325 us per node per step, so SFD costs about 6%
more per step, from refreshing the time step and filter every step.
`n_step_dt` 5 or 1 makes no difference to the base's convergence (residual
9.75e-8 against 9.84e-8 at step 500), and `time_sfd` reproduces `sfd_g1d005`
to every digit.

So in wall time: to a residual of 2e-8 the tuned SFD is about 27% faster
(1100 steps at 1.06 against 1600 at 1.00); to settled performance (mass flow
within 0.5%, exit pressure within 1%) it takes the same steps and so about 6%
longer. With these base settings SFD is not needed for stability; it pays only
where convergence is judged on the residual.

### Sensor threshold, sensor power and gain on the SFD base, without SFD

The SFD base settings (3 levels, cfl 4, `fac_mgrid` 0.2, `dampin` 25, `sf2`
0.5 with `sf2_max` 0.3) at the config's `n_step_dt` 5 and no SFD, 6000 steps,
4 threads each:

| run | s0 | p | fac_mgrid | residual at 1000 / 2000 / 3000 / 4000 / 5000 / 5900 | first under 2e-8 | mdot within 0.5% from | Po_out within 1% from | eta_tt | PR_tt | Ys |
|---|---|---|---|---|---|---|---|---|---|---|
| sfd_g0 (`n_step_dt` 1) | 0.001 | 1 | 0.2 | 3.72e-8 / 1.67e-8 / 1.37e-8 / 1.33e-8 / 1.33e-8 / 1.33e-8 | 1600 | 1600 | 1200 | 0.9505 | 2.129 | 0.0503 |
| dt5long | 0.001 | 1 | 0.2 | 3.66e-8 / 1.66e-8 / 1.37e-8 / 1.33e-8 / 1.33e-8 / 1.33e-8 | 1600 | 1600 | 1200 | 0.9505 | 2.129 | 0.0503 |
| s001p2 | 0.001 | 2 | 0.2 | 3.31e-8 / 1.59e-8 / 1.34e-8 / 1.33e-8 / 1.33e-8 / 1.33e-8 | 1600 | 1500 | 1200 | 0.9506 | 2.129 | 0.0503 |
| s002p1 | 0.002 | 1 | 0.2 | 4.61e-8 / 2.89e-8 / 3.78e-8 / 4.34e-8 / 5.33e-8 / 6.58e-8 | never | 1500 | 1100 | 0.9503 | 2.123 | 0.0503 |
| s002p2 | 0.002 | 2 | 0.2 | 3.00e-8 / 1.51e-8 / 1.80e-8 / 3.50e-8 / 4.03e-8 / 3.86e-8 | 1500 | 1400 | 1100 | 0.9502 | 2.123 | 0.0505 |
| dt5f04 | 0.001 | 1 | 0.4 | 3.83e-8 / 1.67e-8 / 1.72e-8 / 3.20e-8 / 4.23e-8 / 3.27e-8 | 1700 | 1400 | 1100 | 0.9502 | 2.124 | 0.0504 |

- `n_step_dt` is not what made the base stable: at 5 (dt5long) it follows
  sfd_g0 at 1 to three figures and holds the same floor. The stability came
  from the sensor with more `sf2`, as sf04Glong, also at `n_step_dt` 5, had
  already shown.
- p 2 at s0 0.001 is as stable as p 1 and a little quicker early (3.3e-8
  against 3.7e-8 at step 1000, mass flow settled 100 steps sooner), with the
  same answer. The fraction of cells weighted below 0.5 is the same (37.6%),
  since the weight is 0.5 at s0 whatever p is.
- s0 0.002, cutting multigrid back in fewer cells (35% below 0.5), loses the
  steady floor: p 1 creeps up from step 2000 to 6.6e-8 by the end, and p 2
  reaches 1.5e-8 at step 2000 and then rises to about 4e-8. Both still
  settle the globals 100 to 200 steps sooner, but PR_tt moves from 2.129 to
  2.123.
- `fac_mgrid` 0.4 behaves the same way: quicker global settling (1400 / 1100),
  then a rise from step 3000 to 3e-8 to 4e-8 and PR_tt 2.124. Doubling the
  gain also doubles the fraction weighted below 0.5 (52%), so the sensor
  takes back much of the extra gain.
- So s0 0.001 is close to the edge: the margin between it and 0.002 is under
  a factor of 2. Any gain from a weaker cutback or a stronger multigrid comes
  with a late rise and a 0.3% shift in PR_tt.

### The same study at 2 levels

The five runs above repeated at `n_levels` 2, nothing else changed (6000
steps, 4 threads each). The sensor's cube is then the 2-level cube.
"eta flat" uses eta_tt rebuilt from the logged inlet and outlet To and Po every
100 steps: it reads about 0.926 where the post-processed value is 0.9505
(different stations and averaging), so only its changes are compared; the step
given is the first after which it stays within the band of its final value.
The log prints the exit To to 0.1 K, about 0.0012 in eta_tt, so the 0.0005
column is mostly that rounding; the loss in `conv.cnv` (next section) is the
better measure.

| run | levels | s0 | p | fac_mgrid | cells weighted below 0.5 | residual at 1000 / 3000 / 5900 | mdot within 0.5% from | Po_out within 1% from | eta flat to 0.002 / 0.0005 from | PR_tt | eta_tt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0long, no multigrid | 0 | | | | | 3.41e-8 / 1.48e-8 / 1.36e-8 | 2600 | 1500 | 2000 / 5100 | 2.128 | 0.9503 |
| L2base | 2 | 0.001 | 1 | 0.2 | 24.7% | 2.81e-8 / 1.33e-8 / 1.33e-8 | 1600 | 1200 | 1600 / 3300 | 2.129 | 0.9505 |
| L2s001p2 | 2 | 0.001 | 2 | 0.2 | 24.6% | 2.80e-8 / 1.33e-8 / 1.33e-8 | 1500 | 1200 | 1500 / 3200 | 2.129 | 0.9505 |
| L2s002p1 | 2 | 0.002 | 1 | 0.2 | 11.0% | 3.24e-8 / 1.33e-8 / 1.33e-8 | 1500 | 1100 | 1500 / 3100 | 2.129 | 0.9506 |
| L2s002p2 | 2 | 0.002 | 2 | 0.2 | 14.6% | 3.00e-8 / 1.52e-8 / 2.34e-8 | 1400 | 1100 | 1500 / 4800 | 2.125 | 0.9504 |
| L2f04 | 2 | 0.001 | 1 | 0.4 | 40.0% | 2.63e-8 / 2.07e-8 / 3.86e-8 | 1400 | 1100 | 1600 / never | 2.123 | 0.9501 |
| dt5long | 3 | 0.001 | 1 | 0.2 | 37.6% | 3.66e-8 / 1.37e-8 / 1.33e-8 | 1600 | 1200 | 1600 / 3200 | 2.129 | 0.9505 |
| s001p2 | 3 | 0.001 | 2 | 0.2 | 37.6% | 3.31e-8 / 1.34e-8 / 1.33e-8 | 1500 | 1200 | 1600 / 3200 | 2.129 | 0.9506 |

- 2 levels is at least as fast as 3 on every measure, with the same answer
  and the same floor; the third level buys nothing here.
- 2 levels has more margin: s0 0.002 at p 1 holds the floor at 2 levels
  (L2s002p1, multigrid cut back in only 11% of cells) where at 3 levels it
  crept to 6.6e-8. p 2 at s0 0.002 and `fac_mgrid` 0.4 still rise late at 2
  levels, with PR_tt shifted by 0.2 to 0.3%.
- The best of all runs here is L2s002p1: stable, mass flow settled at 1500,
  exit pressure at 1100, eta flat to 0.002 at 1500 and to 0.0005 at 3100,
  against 2600, 1500, 2000 and 5100 without multigrid.
- Against no multigrid, the gain in steps is largest for mass flow (about
  40% fewer) and for a tight eta_tt tolerance; to 0.002 in eta_tt it is
  about 25% fewer steps. Per-step costs logged in these runs (0.31 to 0.40 us
  per node per step, with several jobs sharing the machine) are too noisy to
  separate 2 levels from 3 or from no multigrid. L0long also differs from the
  multigrid runs in `sf2`, `sf2_max` and `dampin`; the next section has a
  matched pair.

### Settling measured on the loss, and the throttle

`conv.cnv` (`ember.convergence_history.ConvergenceHistory.read_cnv`) holds the
entropy rise `zeta` every 100 steps at full precision. Here 1 - eta_tt is
about 0.074, so a relative change b in zeta is about 0.074 b in eta_tt; bands
below are quoted as that eta_tt equivalent. On the loss the runs above give,
to 0.002 / 0.001 / 0.0005 in eta_tt:

| run | loss settled from | swing after step 3000 |
|---|---|---|
| L0long, no multigrid | 2100 / 2300 / 4200 | 0.0009 |
| L2s002p1 | 1500 / 1700 / 3000 | 0.00045 |
| L2base | 1600 / 1800 / 3200 | 0.0006 |
| dt5long, 3 levels | 1700 / 1900 / 3300 | 0.0007 |

The late wander is not unsteadiness (the residual is flat). At a fixed exit
pressure (no throttle) loss and mass flow creep monotonically onto their final
values, a slow global mode decaying over several hundred steps; at 2 levels it
starts about 3 times smaller and is gone about 1000 steps sooner:

| step | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 | 5000 |
|---|---|---|---|---|---|---|---|
| fixPL0, loss as eta_tt | -0.0033 | -0.0015 | -0.0008 | -0.0006 | -0.0004 | -0.0002 | -0.0001 |
| fixPL2, loss as eta_tt | -0.0010 | -0.0006 | -0.0004 | -0.0002 | -0.0001 | 0 | 0 |

With the throttle, its integral chases that mode and overshoots: the
example's gains (Kp 0.25, Ki 0.005) give L0long an exit-pressure swing of
570 Pa at a period of about 3000 steps. Gains and outlet condition, 6000
steps, L2 = L2s002p1's settings, L0 = L0long's:

| outlet | levels | loss to 0.001 / 0.0005 | loss swing after 3000 | mdot within 0.1% | trim swing after 3000 |
|---|---|---|---|---|---|
| Kp 0.25, Ki 0.005 (example) | 0 | 2300 / 4200 | 0.0009 | 4300 | 568 Pa |
| | 2 | 1700 / 3000 | 0.00045 | 2500 | 126 Pa |
| Kp 0.5, Ki 0.002 (ember default) | 0 | 2400 / 2600 | 0.0005 | 4400 | 662 Pa |
| | 2 | 1800 / 1900 | 0.0004 | 3300 | 146 Pa |
| Kp 0.5, Ki 0.001 | 0 | 2400 / 2600 | 0.0002 | 4100 | 359 Pa |
| | 2 | 1700 / 1800 | 0.0002 | 3100 | 26 Pa |
| fixed, `DP_adjust` 0.1116 | 0 | 2900 / 3800 | 0.0008 | 3000 | |
| | 2 | 2100 / 2800 | 0.0004 | 1800 | |

- Ki 0.001 cuts the late swing 2 to 5 times. Without multigrid the throttle
  still swings 360 Pa, the mode it fights being slower.
- A fixed exit pressure is slower for the loss: the throttle drives the
  operating point rather than waiting for the mode to decay. (At the same
  pressure L0 ends at 4.999 kg/s, L2 at 5.004.)

Matched pair (`cleanL0`, `cleanL2`): the same `cfl` 4, `n_step_dt` 5,
`sf2` 0.5, `sf2_max` 0.3, `dampin` 25 and throttle Kp 0.5, Ki 0.001; L2 adds
`n_levels` 2 and `sensor_mgrid` 0.002. Run together, pinned to cores 0-3
and 4-7, nothing else on the machine:

| | no multigrid | 2 levels | fewer steps |
|---|---|---|---|
| loss to 0.002 / 0.001 / 0.0005 | 2000 / 2200 / 2300 | 1500 / 1700 / 1800 | 25% / 23% / 22% |
| mdot within 0.5% / 0.1% | 3000 / 3900 | 1200 / 3100 | 60% / 21% |
| trim swing after 3000 | 243 Pa | 26 Pa | |
| PR_tt, eta_tt, mdot | 2.1283, 0.9504, 5.0056 | 2.1286, 0.9506, 5.0041 | |
| us per node per step, median (range) | 0.320 (0.297-0.331) | 0.296 (0.289-0.302) | |
| wall time, 6000 steps | 26.6 min | 24.5 min | |

cleanL2 reproduces the loss history of the same settings run earlier
(`thrL2_p05i001`) exactly. Matching the smoothing moved the no-multigrid loss
most of the way to the multigrid one. The per-step cost putting 2 levels 8%
under no multigrid is provisional: the no-multigrid run had core 0, which
also takes the system's interrupts; a swapped-core check is still to do. On
these numbers 2 levels reaches a settled eta_tt in about 25% less wall time
and a settled mass flow in up to 60% less.

### Settling speed of the global quantities

Steps of the main march until a quantity stays within a band (from the
100-step log summaries; `err` is the throttle's mass flow error against the
target):

| run | mdot error under 1% | under 0.5% | Po_out within 1% of final | psi within 1% | zeta within 2% |
|---|---|---|---|---|---|
| L0, no multigrid | 1800 | never | 1600 | 1600 | 1800 |
| te10L0, no multigrid | 1800 | 1800 | 1600 | 1600 | 1800 |
| damp3L3 | 1200 | 1400 | 1000 | 1000 | 1300 |
| s25L3 | 1200 | 1400 | 1100 | 1100 | 1500 |
| p1L3 | 1300 | 1500 | 1200 | 1200 | 1500 |
| p1L2 | 1400 | 1600 | 1300 | 1200 | 1600 |
| p05L3 | 1400 | 1500 | 1200 | 1200 | 1500 |
| p05L2 | 1400 | 1600 | 1300 | 1300 | 1600 |
| s25L2, dilL2, sensL2, fac01 | 1300-1400 | 1400-1600 | 1100-1300 | 1100-1200 | 1400-1500 |

Every multigrid variant settles the global quantities in about 1000 to 1400
steps against 1600 to 1800 without: 25 to 35% fewer steps, at about the same
wall time per step (11.3 to 11.7 minutes for 2000 steps, two runs at a time).
The sensor variants are within 100 to 200 steps of `dampin` 3, so p = 1 at 3
levels keeps most of its speed-up with the default limiter. Like for like at
6000 steps: L0long gets its mass flow error under 0.5% from step 2600 and
Po_out within 1% of final from 1500; t3Glong from 1600 and 1200. The throttle
behaves the same in short and long runs (L0 and L0long have identical error
histories to step 1900). At 0.2% bands
every run settles only in its last few hundred steps, the throttle still
trimming the exit pressure, so the comparison needs the looser bands above.

### Against the H mesh

The H runs from the previous session (`rc_h.yaml`: the same design and
solver settings, an H mesh with a capped cusp trailing edge; the session
scratchpad's `cap3` and `cap3_L3`). Residual levels are not comparable between
the meshes, their cells differing in size and number, but their rate of fall
and the settling steps are.

| run | residual at 500 / 1000 / 1500 / 1900 | fall 500 to 1900 | mdot error under 0.5% from | Po_out within 1% from | zeta within 2% from | wall time, 2000 steps |
|---|---|---|---|---|---|---|
| H, 2 levels | 1.9e-8 / 7.7e-9 / 4.4e-9 / 2.8e-9 | 6.8x | 1500 | 1300 | 1700 | 51.4 min |
| H, 3 levels | 2.0e-8 / 7.5e-9 / 4.4e-9 / 2.6e-9 | 7.7x | 1400 | 1100 | 1500 | 51.6 min |
| OH, no multigrid (L0) | 7.3e-8 / 3.4e-8 / 2.2e-8 / 1.9e-8 | 3.9x | never | 1600 | 1800 | 11.3 min |
| OH, sensor p 0.5 s0 0.0025, 2 levels (p05L2) | 1.0e-7 / 4.7e-8 / 3.4e-8 / 2.5e-8 | 4.2x | 1600 | 1300 | 1600 | 11.7 min |
| OH, sensor p 1 s0 0.00125, 3 levels (t3B) | 1.0e-7 / 4.6e-8 / 2.5e-8 / 2.0e-8 | 5.1x | 1600 | 1300 | not computed | 13.8 min, shared |
| OH, `dampin` 3, 3 levels (damp3L3) | 9.5e-8 / 9.0e-8 / 6.6e-8 / 5.9e-8 | 1.6x | 1400 | 1000 | 1300 | 10.1 min |

The H mesh has about 3.2 million nodes against the OH mesh's 0.85 million, at
a similar cost per node per step (0.40 against 0.33 us), so a step costs about
four times as much. With the sensor, OH settles the global quantities within
100 to 200 steps of H at the same depth, at about a quarter of the cost, but
its residual still falls more slowly (5.1 times over the main march at best,
against H's 7.7). Wall times are only indicative: the OH runs shared the
machine two or four at a time, and how the H runs were threaded was not
recorded, so the cost per node per step is the fairer comparison.

### Lower CFL (an earlier session)

Tried on 12 December in another session, whose scratchpad is not kept,
on the same design and OH mesh type:

| run | levels | cfl | result |
|---|---|---|---|
| rc_var3/L_cfl3, rc_datum4 | 3 | 3 | diverged at 337, `row0_O` i=114 j=95: casing over the tip at the leading edge |
| rc_datum5, rc_var4/N0_control | 3 | 3 | diverged at 395, `row0_O` i=116 j=96: the same |
| rc_var4/N6_lev2 | 2 | 3 | converged, 800 steps |
| rc_var4/N5_nomg (three, to 5000 steps) | off | 3 | converged |

Lowering the CFL to 3 does not stabilise 3 levels: it fails at the same tip
corner, sooner. So the CFL penalty that ember's `docs/dev/mg_stability.md`
measures on a clustered duct (a streamwise-uniform wall mode) is not what fails
here; the OH instability starts locally at the convex corners.

### The lagged total-change correction (`Solver.lag_mgrid`)

Added 14 December (ember commits a1de6ef and 37705a6, on `dev`).

**Why plain block-sum multigrid keeps pushing.** ember's dissipation is a
post-step filter (`Grid.smooth`), not part of the residual. At a fixed point
of `U <- B(S(U + Delta))` the march increment does not vanish: it balances the
filter and the boundary, periodic and non-matching applications. So the cell
residual stays nonzero wherever the dissipation works, and so do its block
sums, the only input to the coarse correction. Measured with
`tools/mg_lag_probe.py` on a small clustered duct (33 x 33 x 29 nodes, RK4,
`sf_resid` 1, cfl 4) at its multigrid-off fixed point, where the step's total
change was 2e-4 to 2e-3 of the march increment: the coarse correction plain
multigrid would inject there was 23 to 57 per cent of the fine increment, rms
(fac 0.4, 1 and 2 levels). That is a push on a converged solution, which the
fine level has to undo every step. It is largest where the filter works
hardest, which on the OH compressor are the convex corners where it fails,
and it explains why restarts from converged fields diverged too.

Two side findings from the same probe, for every run, multigrid or not:

- The converged answer depends on `sf_resid`. At the fixed point the
  IRS-smoothed residual balances the filter, so the flux residual is
  `(I - eps delta^2)` times it: IRS multiplies the effective dissipation by up
  to 1 + 4 eps per direction at high wavenumbers. On the small duct, IRS off
  against on (cfl 2) moved the field 2.2 to 4.3 times as much as doubling
  `sf4`, and the entropy rise by 0.8 per cent against 0.15. The
  `Grid.update_residual` docstring's claim that IRS does not change the
  steady state is wrong for this formulation. CFL 2 against 4 moved it at
  most a tenth as much as doubling `sf4`.
- The residual monitor floors at the dissipation balance, not at the
  convergence error: at the duct's fixed point `mean|R|` was 2.5e-7 while the
  per-step change was 1000 times smaller. Residual "floors" and "stalls" in
  the runs above are partly this. The per-step change
  `|U^{n+1} - U^n| / (cfl dt)` would be an honest monitor.

**The correction.** With `lag_mgrid`, the level-1 sums `s` of the fine
quantity become `s + A - s_prev`. `A` is the previous step's realised nodal
change with its coarse part removed, `e = U^{n+1} - U^n - P(c^n)` (filter,
boundary and interface changes included), converted to residual units by
dividing by the nodal time step and applying the normalised transpose of the
cell-to-node scatter. `s_prev` is the previous step's own sums. At a fixed
point `q` repeats and `e = -P(c)`, so `c = 0` is the only consistent
correction whatever the conversion, and the solution is the one multigrid off
converges to. Away from one the input is about the residual plus the lagged
filter and boundary change, plus a cube-face leakage fix. RK keeps one set of
sums per stage, since each stage restricts the residual of its own stage
state (at the duct's fixed point stage residuals differ from the step-top
one by up to 12 per cent), and keeps `U^n + P(c)` in its step-top snapshot,
so it costs no new nodal array. Scree needs one. The two kernels cost about
10 ns per node per step together on a million-node block (8 threads),
against several hundred for a step.

Three design points were found by breaking them:

- Converting with each cell's own `dt` grew a wall mode on the clustered duct
  at 2 levels: neighbours' increments are weighted by their `dt` over the
  cell's, which near a clustered wall inflates the sums. Dividing by the
  nodal `dt` before the transpose reproduces a uniform increment exactly and
  removed it.
- A frozen `M d` term alone (the first plan) cut the push only 2 to 3.5 times,
  for cube-face leakage. Converting the total change instead makes exactness
  independent of the conversion.
- A level-3 cube spanning a whole block diverges with the lag: on the OH mesh
  the tip-gap block is 8 cells across, and `lagL3` died within 40 steps of
  multigrid starting. Leaving block-face nodes out of the conversion did not
  help (`lagL3fx`, step 41). Capping that block to 2 levels did (`lagL3capTip`).
  `Block.n_levels_max` capped such a level for a while, for plain multigrid
  too (see "The depth guard" below); the cap was removed before 0.7.0.

On the small clustered duct, scree, cfl 0.8: from a converged state, 200
steps with the lag end 0.2 to 0.3 of no multigrid's own movement away from
where no multigrid ends, plain multigrid 13 to 16 times; RK the same. From a
cold start on a 32 x 32 x 32-cell duct the lag settled the entropy rise to 0.1
per cent in 4400 to 5300 steps against 11700 without multigrid, to the
no-multigrid answer within 4e-3 to 6e-3 of the field variation; plain
multigrid at 3 levels, fac 0.2 settled as fast but 4.7 per cent low in
entropy rise. The lag does not raise the multigrid CFL limit: 3 levels at
fac 0.4 needs cfl 0.6 there, as `mg_stability.md` predicts.

**OH compressor, 6000 steps, lag on** (`lagcfg/` holds the configs; the
`mg_sensor*` prototype keys of the older configs replaced by `sensor_mgrid`).
Loss settling is in eta_tt-equivalent bands, as above.

| run | settings | PR_tt | eta_tt | mdot | loss settled to 0.002 / 0.001 / 0.0005 | without the lag |
|---|---|---|---|---|---|---|
| cleanL0 | production, no multigrid | 2.1283 | 0.9504 | 5.0056 | 2000 / 2200 / 2300 | |
| cleanL2 | production, 2 levels, sensor | 2.1286 | 0.9506 | 5.0041 | 1500 / 1700 / 1800 | |
| lagS2 | production, 2 levels, sensor, lag | 2.1284 | 0.9504 | 5.0041 | 1600 / 1800 / 1900 | (cleanL2) |
| lagN2 | production, 2 levels, no sensor, lag | 2.1244 | 0.9501 | 5.0024 | 1100 / 1300 / 1400 | |
| L0long | config (`dampin` 10, `sf2` 0.2), no multigrid | 2.1277 | 0.9503 | 5.0063 | 2100 / 2300 / 4200 | |
| lagL2 | config, 2 levels, lag | 2.1209 | 0.9503 | 5.0009 | 1300 / 1500 / 1600 | diverged at 895 |
| lagL3capTip | config, 3 levels (tip-gap block 2), lag | 2.1214 | 0.9503 | 5.0012 | 1200 / 1300 / 1400 | diverged at 542 |
| lagR3g | config, 3 levels, restart from L0long, lag | 2.1223 | 0.9503 | 5.0013 | zeta moved 2% over the run | diverged by 50 |

"Production" is cleanL2's settings: `cfl` 4, `dampin` 25 shared, `sf2` 0.5,
`sf2_max` 0.3, `n_step_dt` 5, throttle Kp 0.5, Ki 0.001. "Config" is the
example's: `dampin` 10, `sf2` 0.2 and its throttle gains, under which L0long's
mass flow never settles within 0.1 per cent, so its PR_tt and mdot are at a
different operating point and only eta_tt compares cleanly (identical).
`lagL3capAll` (every block capped to 2) reproduced `lagL2` exactly.

- The lag fixes every config-settings failure: 2 levels, 3 levels with the
  guard, and the 3-level restart, all converge, with eta_tt identical to no
  multigrid and the loss settled 2.6 to 3 times sooner at the tightest band.
- At production settings with the sensor (lagS2) the answer matches no
  multigrid at least as closely as plain multigrid does, and the loss settles
  17 per cent sooner than without multigrid (cleanL2 22 per cent).
- Without the sensor (lagN2) it is stable, which plain multigrid was not, and
  settles 39 per cent sooner, but onto a slightly different steady state:
  from step 2400 its loss and loading are flat at zeta 0.0542 and psi 3.0089
  against cleanL0's 0.0540 and 3.0151, with a residual plateau 2.7 times
  higher. Chased below: it is a stability limit, not a consistency one.

Wall times are not comparable with the matched pair: these runs shared the
machine up to eight at a time.

**The depth guard, relaxed.** The first guard (37705a6) kept two coarsest
cubes across every direction. On this mesh that held 7 of the 10 blocks to 2
levels, since their span is 8 cells, so `lagS3` (the production settings at 3
levels with the lag and sensor) came out the same as `lagS2` to 4 digits. Only
the tip-gap block had failed, and it is the only one spanned by one cube in
two directions: `lagL3capTip` had run the 8-cell-span blocks at 3 levels
without trouble, and settled faster than 2 levels. `Block.n_levels_max` then
capped only a level whose coarsest cube would span the block in two directions
or more; on this mesh `row0_tipO` runs 2 levels and `row0_tipH` 2 (its cell
counts), the rest 3.

**The depth guard, removed (0.7.0).** Its only evidence is `lagL3`, at the
config's settings without the sensor, and it changed plain multigrid on every
mesh. The SFD base (sensor, `sf2` 0.5, `sf2_max` 0.3) had already run 3 levels
for 6000 steps uncapped, without the lag. `Block.n_levels_max` is again the
divisibility of the cell counts alone, so `lagL3capTip`, `lagR3g` and `lagS3r`
need a per-block cap to reproduce. Not run: the lag with the sensor at 3
levels, uncapped.

**Chasing lagN2's offset.**

| run | settings | PR_tt | eta_tt | psi | mdot | result |
|---|---|---|---|---|---|---|
| cleanL0 | production, no multigrid, `dampin` 25 | 2.1283 | 0.9504 | 3.0155 | 5.0056 | converged |
| L0d0 | production, no multigrid, `dampin` 0 | 2.1196 | 0.9501 | 2.9990 | 5.0010 | converged |
| lagN2 | production, 2 levels, lag, no sensor, `dampin` 25 | 2.1244 | 0.9501 | 3.0089 | 5.0024 | converged to a nearby state |
| lagN2d0 | as lagN2, `dampin` 0 | | | | | diverged at 18, `row0_tipO` |
| lagN2R2 | as lagN2, restarted from cleanL0's field and `DP_adjust`, no soft start | | | | | diverged at 99, `row0_tipH` |
| L0R | as cleanL0, restarted the same way | | | 3.0159 at 1800 | | holds |

- The limiter changes the no-multigrid answer by 0.4 per cent in PR_tt
  (cleanL0 against L0d0): its increment does not vanish at convergence, so
  `dampin` 25 keeps clipping it, as for IRS above.
- The lag does not need the limiter folded in. It captures the realised
  change, clipping included, so at a fixed point the total change is zero
  whatever the limiter did and the coarse correction is forced to zero: a
  fixed point with the lag is exactly the no-multigrid one with the same
  limiter. (An earlier note here said the opposite; it was wrong.)
- What is different is stability. Started on cleanL0's converged state at the
  right exit pressure, lagN2's settings diverge within 100 steps at the tip,
  where the no-multigrid run holds it. So that fixed point is unstable with
  multigrid and no sensor, and the cold-start lagN2 most likely settled into a
  nearby unsteady state: its residual plateau is 2.7 times cleanL0's, and its
  500-step average is 0.2 per cent off in PR_tt. Without the limiter it does
  not survive at all. The sensor is what holds the corners: lagS2 matches the
  reference.
- A restart from a field without its exit pressure is not a hold test: the
  first lagN2R started from `DP_adjust` 0 with a 6.5 per cent mass-flow
  error and diverged at 97. Pass the field's `DP_adjust` (from its
  `output.yaml`) with `-s operating_point.DP_adjust=...`.
- It is a linear instability, not a start-up kick. Restarted as lagN2R2
  but logged every 5 steps (`lagN2R5`), the residual is flat for 20 steps and
  then grows smoothly by about 5 per cent a step, density residual 3.4e-9 at
  step 30 to 5.3e-8 at 90, diverging at 99 in `row0_tipH`. Every march's
  first step used to be plain multigrid, which on a converged field injects
  the whole persistent push once; with that step multigrid-free
  (`lagN2R5f`, now the code's behaviour) the growth is the same and it
  diverges at 105 in `row0_tipO`. So the converged state is a fixed point of
  the lagged march but an unstable one: the lag removes the push, not the
  multigrid gain a tip mode sees. lagN3 (the same at 3 levels) diverged from
  its cold start at step 52, `row0_tipO`.

So the production choice is lagS2's settings: the lag with the sensor, which
matches no multigrid and settles 17 per cent sooner. lagN2's 39 per cent is
not safe.

**3 levels with the sensor (`lagS3r`, relaxed guard).** PR_tt 2.1245, eta_tt
0.9503, psi 3.0088, loss settled to 0.002 / 0.001 / 0.0005 at 1500 / 1700 /
1900: no faster than 2 levels at the tightest band. Its energy residual
bottoms out at 2.9e-8 near step 2500 and creeps up to 5.4e-8 by 6000, the
late 3-level wobble of the sensor runs above, and its PR_tt ends 0.2 per cent
low, lagN2's signature. 2 levels stays the choice.

**Scree with IRS on this case** (`sL0`, `sP2`, `sLag2`, `sLag3`: the
production settings with `n_stage` 0, cfl 0.8, 30000 steps, averaged over the
last 2500, no sensor).

| run | PR_tt | eta_tt | mdot | psi | loss settled to 0.002 / 0.001 / 0.0005 (scree steps) |
|---|---|---|---|---|---|
| sL0, no multigrid | 2.1282 | 0.9504 | 5.0060 | 3.0155 | 10300 / 11400 / 12100 |
| sP2, 2 levels, plain | 2.1283 | 0.9505 | 5.0025 | 3.0145 | 5600 / 6200 / 10900 |
| sLag2, 2 levels, lag | 2.1284 | 0.9504 | 5.0040 | 3.0157 | 5900 / 6600 / 11500 |
| sLag3, 3 levels, lag | 2.1284 | 0.9504 | 5.0040 | 3.0157 | 4800 / 8700 / 10900 |

- All four converge, the lagged ones without the sensor at 2 levels and 3,
  where RK4 without it diverges at the tip: scree's much smaller step per
  residual evaluation presumably keeps the tip mode damped.
- Scree and RK4 converge to the same answer here, to 1e-4 in PR_tt and
  eta_tt.
- Multigrid roughly halves scree's settling at the looser bands; at the
  tightest it gains 5 to 10 per cent, the last 0.0005 being the slow global
  mode and the throttle.
- Scree is the slower route all the same: on each run's own pace, sLag2
  reaches the tightest band in about 27 minutes of wall time against lagS2's
  11 on RK4 (all shared the machine, so the ratio is rough).

**Tuning round on lagS2** (each one change; RK4, 2 levels, lag, production
settings; the last column is the energy residual at 6000 over that at 3000,
above 1 where a slow mode grows).

| run | change | PR_tt | eta_tt | psi | loss settled to 0.002 / 0.001 / 0.0005 | residual trend |
|---|---|---|---|---|---|---|
| lagS2 | base: `fac_mgrid` 0.2, `expon_mgrid` 2, sensor 0.002 | 2.1284 | 0.9504 | 3.0158 | 1600 / 1800 / 1900 | 1.00 |
| tF3 | `fac_mgrid` 0.3 | 2.1280 | 0.9504 | 3.0150 | 1400 / 1600 / 1700 | 0.99 |
| tF4 | `fac_mgrid` 0.4 | 2.1213 | 0.9500 | 3.0022 | 1300 / 1500 / 1600 | 1.48 |
| tE1 | `expon_mgrid` 1, `fac_mgrid` 0.133 (lagS2's smooth-mode gain) | 2.1284 | 0.9504 | 3.0158 | 1600 / 1800 / 1900 | 1.00 |
| tE1F2 | `expon_mgrid` 1, `fac_mgrid` 0.2 | 2.1284 | 0.9504 | 3.0157 | 1400 / 1600 / 1700 | 1.00 |
| tS4 | sensor 0.004 | 2.1284 | 0.9504 | 3.0158 | 1400 / 1600 / 1700 | 0.98 |
| tS1 | sensor 0.001 | 2.1284 | 0.9504 | 3.0158 | 1700 / 1900 / 2000 | 0.99 |

- More gain (`fac_mgrid` 0.3), the same weight shifted to the coarser level
  at higher gain (`expon_mgrid` 1, fac 0.2), and a looser sensor (0.004) each
  take the speed-up at the tightest band from 17 to 26 per cent against
  cleanL0's 2300, ahead of plain multigrid's 22, with the reference answer
  (tF3 within 0.02 per cent in PR_tt).
- `fac_mgrid` 0.4 is past it: a slow mode grows after step 3000 and the
  answer is 0.3 per cent off, the tip again.
- Reweighting the levels at the same smooth-mode gain changes nothing (tE1
  reproduces lagS2), and a tighter sensor is slower.
- Wall times are not comparable: the six ran together, and the two on cores
  8 to 15 took 28 minutes against 44 for the rest.

### Relaxing the lag (`lag_mgrid` 0.5, the default)

Added 20 December. The tip mode that lagN2R5 grows flips sign every step
(correlation between successive changes about -0.95), and the correction
`L = A - s_prev` is a step old, so `L` is now relaxed: `lag_mgrid` is the weight on
its new value, 1 being the correction as above and 0 off. From cleanL0's field
converged further without multigrid, at 2 levels with no sensor, 1 diverged at step
105 and 0.5, 0.25 and 0.1 each held for the 300 steps run. Not run on this case: a
cold start, a full-length march, or 3 levels.

`L` and `s_prev` enter the next step only as `(1 - f) L - f s`, which the saved-sums
array holds, so the relaxation needs no storage of its own. It starts from
`L = -s`, its value at a fixed point.

On `examples/run_stage.py`, which without the lag and without selective frequency
damping diverges at step 19 after its soft start, 0.5 and 1 both complete, as does
selective frequency damping without the lag. At 4 threads the lag costs 4 per cent of
a step there, 9 before its kernels were threaded on smaller blocks and vectorised.

## Open

- `Solver.sf2_max` (default infinity, so off): a cap on the adaptive
  smoother's local second-order factor, `sf2 * cfl * sensor`, which can reach
  `sf2 * cfl` where the sensor saturates, past the 0.5 at which the smoother's
  block-face rows amplify. On `mg-sensor-prototypes`. Its own test
  (`cap03G`, `cap03d25`: sf04Glong and d25 with `sf2_max` 0.3) was stopped at
  step 1100 to 1200, matching the uncapped runs to that point (4.84e-8 and
  3.74e-8 at step 1000); the SFD base uses it and is stable, but no run
  isolates what the cap alone does over 6000 steps.
- Before the SFD base could be a default: other cases (the H mesh, the
  3-level axial turbine sweep, where multigrid already works), the config
  comment's limit of 1.5 on `sf2 * cfl` (0.5 at cfl 4 is 2.0, though capped
  locally at 0.3). The sensor is now `Solver.sensor_mgrid`, with tests.
- What drives the late wobble at 3 levels with the sensor and default `sf2` is
  not known. It is a slowly growing disturbance at the round trailing edge and
  in the tip gap, where multigrid is already mostly off; the hypothesis above
  (a weakly unstable physical mode released by multigrid's larger effective
  step nearby) is untested. The throttle is unlikely (mass flow error 0.000
  throughout).
- The H mesh with a round trailing edge at 3 levels would test directly whether
  the OH features are what makes the difference.
- `dampin` 3 is not acceptable for production. Why it stalls at 6e-8, mapped on
  damp3L3's converged field: the two corners hold under 0.1% of the energy
  residual, but the limiter clips them hard every step (increments 120 to 258
  times the block mean). The residual left is in `row0_TE` (40%), `row0_Pout`
  (23%) and `row0_O` (21%), the largest cells on the hub at the downstream end
  of `row0_Pout`, r = 268 to 278 mm, just before the hub stops rotating at
  r = 279.7 mm, with increments 26 times the mean.
- The sensor is now the setting `Solver.sensor_mgrid`. The `EMBER_MG_MASK` and
  `EMBER_WALL_TANGENT` prototypes did not help and were removed, as were the
  positivity cap and the split limiter.
- `examples/radial_compressor.yaml` is unchanged: `n_levels: 2`, `dampin` 10,
  throttle Kp 0.25, Ki 0.005, with the comment that three levels diverge. The
  runs here point to the L2s002p1 settings (`sensor_mgrid` 0.002, `sf2` 0.5,
  `sf2_max` 0.3, `dampin` 25, `n_step_dt` 5) and throttle Kp 0.5, Ki 0.001,
  now with `lag_mgrid` (lagS2).
- `lag_mgrid` tuning: three single changes from lagS2 each reach 26 per cent
  fewer steps than no multigrid (`fac_mgrid` 0.3, `expon_mgrid` 1 at fac
  0.2, sensor 0.004). Whether they compound (sensor 0.004 with fac 0.3, or
  with `expon_mgrid` 1, or all three) is the next round, watching the late
  residual trend for the tip mode that fac 0.4 shows. `Solver.soft()` now
  gives scree a soft CFL of 0.4: RK's 1.5 is past scree's limit.
- `lag_mgrid` without the sensor cannot hold the converged state at the tip:
  a tip mode grows by about 5 per cent a step with multigrid on (lagN2R5).
  Ways to drop the sensor would be to give the coarse levels real damping (a
  coarse operator and dissipation, as FAS has, or a coarse selective
  frequency damping consistent at steady state), or to coarsen less at the
  tip.
- `lag_mgrid` became a default on ember's three flow examples. Still to run with
  it: the H mesh and the 3-level axial turbine sweep as regressions.
- The per-step cost of 2 levels against none on a quiet machine with the
  cores swapped (see the matched pair above).
