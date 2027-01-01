# Cell values, gradients and named fields on a Block

2027-01-01. Status: implemented, all six steps. Written against `6898a0a` as a design, revised after review, and brought up to date with the code.

## Summary

Four additions to `ember.block.Block`, and one change to what is there:

| Feature | Interface | Gives |
|---|---|---|
| 1. Turbulent viscosity | `mu_turb`, as now | A true nodal field, where it is now a cell value kept at a node |
| 2. Cell values | `cells` | A read-only `Block` of the values at cell centres |
| 3. Gradients | `grad(array)` | Gradient at cells of any nodal array |
| 4. Velocity gradients | `vorticity`, `vorticity_rel`, `strain_rate` | Vorticity vector in either frame, and strain rate magnitude, at cells |
| 5. Named fields | `set_field(name, value)`, `fields` | Any nodal field of the user's, carried with the block |

Each is of use in post-processing by itself. Together they are what a later solver for transport equations, such as a
turbulence model or a coolant tracer, needs from a `Block`. That solver is not part of this work: see "What comes later".

One rule says where things go: **values at a point are on `block` and `block.cells`, and anything formed from the grid is
on `block`.** So volumes, areas, gradients and vorticity are on `block`, in cell arrays of the same shape as
`block.cells.P`.

Example, the dissipation by molecular viscosity in a block:

```python
phi = block.cells.mu * block.strain_rate**2   # W/m^3, of incompressible flow
loss = (phi * block.vol).sum()                # W
```

And the gradient of a field that ember does not know of:

```python
g = block.grad((Po1 - block.Po) / (Po1 - P1))   # (ni-1, nj-1, nk-1, 3), per metre
```

## Background: what is there now

- All raw fields of a block are columns of one nodal array, `_data`, of shape `(ni, nj, nk, nvar)`. The names of the
  columns are a class attribute, `Block._data_keys`, of 11 names, and `nvar` is its length.
- Each instance also has `_data_inds`, a dictionary from name to column. Views share it, and a pickle holds it.
- Each name has a version number in `_versions`, which setters raise. Cached properties compare versions to tell if they
  are out of date. Views share the versions, but each has its own cache, `_store`, which a pickle leaves out.
- Cell arrays exist: `vol`, `F_body_nd`, `residual_nd`, `dt_vol_nd`. There is no general way to get a flow property at cells.
- The viscous kernel forms velocity and temperature gradients at cells and keeps none of them.
- `mu_turb` is an exception. The solver stores the value of a cell at the first of its nodes, in a nodal column, and
  leaves the last node along each axis unwritten. It is stored nondimensionally, and read in kg/m/s. Section 1 does away with this.

## 1. `mu_turb` at nodes

### What it means

**A property with the shape of the nodes is nodal. It slices, flips, cuts and interpolates as `P` does.** A true cell quantity is
one of a 3D block only. On a 2D slice it raises, as `vol` does, and it never turns into something else without saying so.

`mu_turb` breaks this now. It has the shape of the nodes but holds the value of a cell at the first of its nodes. So:

- A slice at constant i gives values from half a cell to one side, and the last plane gives whatever was there before the run.
- `flip` reverses the nodes, so the first node of a cell is no longer where its value is. Tried with cell values 1, 2, 3, 4 and padding
  of 99: after `flip(0)` the first nodes give 99, 4, 3, 2, where the cells hold 4, 3, 2, 1.

Only three things use the cell meaning: the viscous kernel, which writes it again at each update of the sources, the limit
on the time step, and the matrix of the implicit solver. All else takes it as nodal already: `set_mu_turb`, the initial guesses, interpolation
between grids, and the plugins that read it from other solvers.

So `block.mu_turb` becomes a nodal field, and the solver keeps its cell values to itself.

### During a run

The cell values go in a buffer of shape `(ni-1, nj-1, nk-1)`, `Block._mu_turb_cell_nd`, allocated once as `dt_vol_nd` is. Views do not carry it.

1. At the start of a march, before the first time step, it is filled with the mean of the 8 corners of the nodal column, or zero if that was never set.
2. The viscous kernel writes it, and the time step and the implicit matrix read it. They take cell arrays in place of nodal ones.
3. At the end of a march, diverged or not, the nodes are written from it and the version of `mu_turb` is raised. An
   inviscid run leaves the nodes as they were.

Each node takes the mean of the cells of its block that touch it, but **nodes on a viscous wall are zero**. Those are the nodes of any face that
`ijk_wall_visc` has as a wall.

Each level of a full multigrid start is a march of its own, so the nodal column is valid when it is interpolated to the next.

### What it costs

Cells to nodes and back is an average with weights 1/4, 1/2, 1/4 along each direction. The error is `h^2 / 4` times the second derivative
along each. This is the price of a field that can be stored and sliced as all the others are. For `mu_turb` it is a small one:

- The flow is not smeared. It is stored at nodes, and the solver uses its own cell values for the whole of a run.
- It does not build up over restarts. The kernel finds `mu_turb` from the flow again at the first update of the sources. `ImplicitSolver` does that before it reads `mu_turb`, so a restart does not depend on
  what was stored. `Solver` sets its first time step before that, from the stored values, and blends it out over the updates after. That only matters where the
  diffusive limit sets the time step, and then only to the history of convergence, not what it converges to.
- Nothing is lost. In the mixing length model `mu_turb` is a function of the nodal flow, `wdist` and `fac_lam`, so the cell values can be found again.

Zero at a wall is right physically, and is also what makes the cells there come out well. In a log layer `mu_turb` is linear in distance from the wall. Tried for that, the
value after the round trip over that before:

| Growth of cells | First cell, wall nodes zero | First cell, wall nodes from the cell inside | Worst of the others |
|---|---|---|---|
| 1.0 | 1.000 | 1.500 | 1.000 |
| 1.1 | 1.025 | 1.525 | 1.017 |
| 1.2 | 1.050 | 1.550 | 1.034 |
| 1.3 | 1.075 | 1.575 | 1.052 |

**Seams.** A node on the boundary of a block takes only the cells on its own side, so the two sides of a seam may differ a little. That shows only in
the stored field. It can be mended with an exchange if it is ever seen to matter.

**Old files.** They hold the cell value at the first node, and so are half a cell out, until the solver is run on them again.

The exact cell values of the solver are not made public. If something needs them they can be, under a name of their own and for a 3D block only.

### Tests

- A uniform `mu_turb` in the cells is the same at all nodes but those of viscous walls, which are zero. Nodes of slip walls and permeable faces are not.
- One linear in index comes back from the round trip to rounding, away from the boundaries.
- After a run of either solver every node is written, the last of each axis among them, and `block.flip(0).mu_turb` is `block.mu_turb[::-1]`.
- An inviscid run does not change `mu_turb`.
- A converged run started again stays converged.
- Tests that take `mu_turb[:-1, :-1, :-1]` for the cells read the buffer instead: `test_fac_lam.py`, `test_viscous_shapes.py`,
  `test_viscous_phases_golden.py`, `test_mu_turb_units.py` and `viscous_util.py`. The golden values do not change.

## 2. Cell values: `block.cells`

### Interface

`block.cells` is a `Block` of shape `(ni-1, nj-1, nk-1)` whose points are the cell centres. All the point properties of
`Block` work on it, in the usual units:

```python
c = block.cells
mass = (c.rho * block.vol).sum()
T_mean = (c.T * c.rho * block.vol).sum() / mass
```

It needs a 3D block, and raises `ValueError` otherwise, as `vol` does.

### What a cell value is

| Column | Cell value |
|---|---|
| `x`, `r`, `t`, `wdist`, `fac_lam`, `mu_turb`, named fields | Mean of the 8 corners |
| `rho`, `rhoVx`, `rhoVr`, `rhorVt` | Mean of the 8 corners |
| `rhoe` | `<rho u> + (<rhoVx>^2 + <rhoVr>^2 + (<rhorVt>/<r>)^2) / (2 <rho>)` |

**Why `rhoe` is not the mean.** Kinetic energy is quadratic in velocity. If `rhoe` were averaged, the kinetic energy of the
variation of velocity over the cell would be counted as internal energy, and raise pressure and temperature. That is not
small where a wall function is used and one cell spans much of the velocity. Tried on a cell with 0 m/s on one
side and 300 m/s on the other, air at a uniform 1 bar and 300 K:

| | P | T |
|---|---|---|
| From `<rhoe>` | 105 224 Pa | 315.7 K |
| From `<rho u>`, as above | 100 000 Pa | 300.0 K |

For a perfect gas `P` is linear in `rho` and `rho u`, so `cells.P` is the mean of the 8 corner pressures: to 6e-8 in that test.
This matters, as it is the mean that the residual takes on faces and that the polar source
balances. For a `RealFluid` it differs from that mean only by the curvature of the gas properties.

Two things for the docstring:

- `cells.rhoe` is not the mean of `block.rhoe`.
- Other properties that are not linear, such as `s` or `Ma`, are those of the cell values above, not the
  mean of the nodal property. The difference is second order in the size of the cell.
- `cells.mu_turb` is smoother than what the solver used, as in section 1.

### What raises

A `Block` forms volumes and areas from its coordinates, and would take the cell centres for nodes of a grid. Tried: `vol` of
such a block has shape `(39, 15, 15)` where there are `(40, 16, 16)` cells, and no error.

So `cells` is a private subclass, `_CellBlock(Block)`, on which these raise `AttributeError`:

- Geometry: `vol`, `dAi`, `dAj`, `dAk`, `dA_quad`, and their `_nd` forms.
- The new ones: `cells`, `grad`, `vorticity`, `vorticity_rel`, `strain_rate`.
- Shapes of the cells and faces of a grid: `shape_cell`, `shape_iface` and the like.
- What belongs to walls, patches and the solver: `ijk_wall_conv`, `ijk_wall_visc`, `Omega_wall`, `i_cusp`, `j_cusp`,
  `residual_nd`, `F_body_nd`, `dt_vol_nd`, `scratch`, `store` and the like.

The message says where to go: "vol needs the grid nodes, which block.cells does not have: use block.vol". A test goes over
every public property of `Block` and checks that each is either in the list or gives an array of the shape of the cells, so that
a property added later has to be put on one side or the other.

Slices and copies keep the class, so they raise as well. `concatenate` makes a plain `Block`, which would not, so it refuses a cell block.

**Why not return the volumes of the parent from `cells.vol`?** A slice would have to keep track of which part of its parent it is, and areas and
gradients would be expected next. One place for each thing is simpler.

### Read-only

Every setter raises, as on a frozen block. `freeze()` is not the means, as it returns a copy. Instead mark the array of the cell
block read-only, which is what `frozen` tests, and unlock it only to refresh it. `cells.copy()` can be written to.

### Caching

The cell block is made once and kept in `_store`. Each access compares versions and refreshes only what has changed:

| Group | Refreshed when the version changes of |
|---|---|
| Coordinates | `x`, `r`, `t` |
| Flow | Any of the five conserved variables, or `r`, which is in the kinetic energy |
| `wdist`, `fac_lam`, `mu_turb`, each named field | Its own |

- A refresh raises the versions of the cell block, so its own cached `P_nd` and so on are formed again.
- It is done in place, as cached arrays are now. So `c = block.cells`, then a change to the flow, then `block.cells`
  alters `c` too. The docstring says to `copy()` a state that is to be kept.
- Metadata, such as `fluid`, `Omega` and `Nb`, are copied over on each access, bar the patches.
- As everywhere, writing to `conserved_nd` needs `update_cached_conserved()` after it.
- Fields never set are left so, and raise when read, as on any block. Coordinates work with no flow set.

### Cost

About 44 MB per million cells, and 4 MB for each named field. Measured at 1M cells on one thread, and on eight, in ns per cell: 0.57 (0.10) for the
average of one column, 6.4 (1.8) for the flow, and 34 on one thread for all of it from nothing. An access with nothing to refresh takes 12 us. The flow
refresh also needs `u`, which the solver has cached. Nothing is made unless `cells` is used, so the solver as it is now
does not change.

### Tests

- The pressure case above: `cells.P` is the mean of the corners for a perfect gas, with shear and swirl.
- **The polar source.** `((c.P - P_offset) + c.rho * c.Vt**2) / c.r * block.vol` is what `set_polar_source` in `adapt.f90` adds to
  `F_body_nd[..., 2]`, to rounding. That tests averages, units and signs against the solver at once.
- After each setter `cells` is up to date, and a named field that is set again refreshes only itself.
- The list of what raises, on the cell block and on a slice of it.
- Setters raise. `copy()` can be written to, and does not affect the parent.

## 3. Gradients: `block.grad(array)`

### Interface

```python
g = block.grad(block.P)                 # (ni-1, nj-1, nk-1, 3)
g = block.grad(block.P / block.rho)
g = block.grad(block.fields["c"])
```

- The components are `(d/dx, d/dr, (1/r) d/dtheta)`, per metre, times the units of the array.
- It takes an array of the shape of the block, one number a node, and raises `ValueError` for any other shape.
- **It takes no names.** `grad("P")` would be a second way to write `grad(block.P)`, and would need rules on which names are allowed and a list of
  those that are not. Such a list stops nothing, as the same field can be passed as an array.
- Components are on the last axis, as for `Vxrt` and `conserved`. The face areas `dAi`, `dAj` and `dAk` have them on the first. The docstring
  says so, as the two are likely to be multiplied.
- `Vr` and `Vt` are along directions that turn with theta. Their derivatives are not components of the velocity gradient without
  terms such as `Vt/r`. An array says nothing of what it is, so this cannot be checked. The docstring has a warning, and it is for the user to heed:

  > The result is the plain derivatives of the numbers given. For `block.Vr`, `block.Vt`, `block.Vt_rel`, or an array made from one that is still a
  > component along r or theta, such as `block.rhoVr`, these are not the gradient of the velocity: as those directions turn with theta, it has further
  > terms such as `Vt/r`. Use `vorticity` or `strain_rate`, or add the terms. `block.Vx`, magnitudes such as `block.V`, and the angular momentum
  > `block.r * block.Vt` are scalars, and need none.

- With the terms added it is of use for velocity too. The divergence, which nothing else here gives:

  ```python
  c = block.cells
  div = (block.grad(block.Vx)[..., 0] + block.grad(block.Vr)[..., 1]
         + block.grad(block.Vt)[..., 2] + c.Vr / c.r)
  ```

- It is not cached: three arrays for every field would add up. Keep the result in a variable.
- It needs a 3D block.

### Method

Gauss over the faces of the cell, each face value the mean of its 4 corners, less the mean of the 8 corners:

```
grad f = (1 / vol) sum_faces (f_face - <f>) dA      dA outwards
```

The viscous kernel does not subtract the mean. It takes `sum_faces f_face dA / vol` and corrects the radial part
by `-<f>/<r>`, as in polar coordinates the areas of a cell sum to `vol/r` along r and not to zero. Both come to the same, but the
form above needs no special case for r, gives exactly zero for a uniform field, and loses less to rounding when a field varies
little about a large mean, as pressure does.

The kernel uses a shorter form that is equal to it. Along each index a cell has a low and a high face, with areas that both point to the high
side, and

```
grad f = (1 / 2 vol) sum_ijk (f_high - f_low) (dA_high + dA_low)
```

The two are the same because the face means of each pair add to twice the mean of the corners. Only differences of `f` are left, so a uniform field
gives zero by itself.

Tried in double precision on a twisted, skewed polar mesh with single precision areas and volumes, for
`f = sin(20 x) r^2 cos(3 theta)`, the largest error over the largest gradient:

| Nodes each way | Error | Uniform field, above | Uniform field, as the viscous kernel |
|---|---|---|---|
| 9 | 5.2e-3 | 0 | 1.6e-4 |
| 17 | 1.4e-3 | 0 | 5.4e-5 |
| 33 | 3.5e-4 | 0 | 4.2e-5 |

So it is second order. The result uses only the nodes of the block, so there is nothing to exchange with a neighbour, and the cells at
the two sides of a seam agree as far as their nodes do.

### Implementation

A compiled kernel, one pass over the cells, in single precision, threaded as the others are. It goes with the kernel for the flow of `cells` in a
new C file, `src/ember/_cells_c/cells.c`, built by `CExtension` and called through ctypes from `src/ember/_cells.py`, as
`_visc_c` and `_march_c` are. That keeps it out of the whole-program build of the Fortran. The caller passes the output array,
and the kernel allocates nothing. Add the library to `build_extensions` in `setup.py` and to the files that `make compile` removes.

It is built without the fast mathematics of the other kernels. One gradient takes 6.6 ns per cell at 1M cells on one thread and 1.9 on eight. The viscous
kernel does four gradients, the stress and the fluxes in about 45.

### Tests

- A uniform field gives exactly zero.
- Second order convergence on the mesh above, for each component.
- `grad(block.x)` is `(1, 0, 0)` and `grad(block.r)` is `(0, 1, 0)`, to rounding, or to second order on the skewed mesh.
- The gradient on a slice, `block[i0:i1].grad(f[i0:i1])`, is the same as that part of `block.grad(f)`.
- The divergence above is zero for solid body rotation and for uniform flow along a fixed Cartesian direction, to second order.
- An array of another shape raises: a cell array such as `vol`, a stack such as `Vxrt`, and a string.

## 4. Velocity gradients: `vorticity`, `vorticity_rel` and `strain_rate`

### Interface

```python
block.vorticity       # (ni-1, nj-1, nk-1, 3), components x, r, theta [1/s]
block.vorticity_rel   # the same, in the frame of the block
block.strain_rate     # (ni-1, nj-1, nk-1), sqrt(2 S_ij S_ij) [1/s]
```

With the derivatives those of section 3, `dt` short for `(1/r) d/dtheta`, and the absolute velocity:

```
omega_x = dVt/dr + Vt/r - dVr/dt        S_xx = dVx/dx
omega_r = dVx/dt - dVt/dx               S_rr = dVr/dr
omega_t = dVr/dx - dVx/dr               S_tt = dVt/dt + Vr/r
                                        S_xr = (dVx/dr + dVr/dx) / 2
                                        S_xt = (dVx/dt + dVt/dx) / 2
                                        S_rt = (dVr/dt + dVt/dr - Vt/r) / 2
```

`Vt/r` and `Vr/r` are of the corner means, `<Vt>/<r>`.

Vorticity is a vector so that it can be resolved along the flow, for secondary flow. Strain rate is only wanted as a magnitude,
and neither model nor plot has yet asked for the whole tensor. The name does not say that it is a magnitude, so the docstring does.

### Frames

`vorticity` is that of the absolute velocity, and `vorticity_rel` that of the velocity relative to the block, named as `Vt_rel` and `Vxrt_rel` are. The
axial component of the second is less by twice the speed of rotation:

```python
block.vorticity_rel == block.vorticity - [2 * block.Omega, 0, 0]
```

There is no `strain_rate_rel`. Solid body rotation has no strain, so it would be the same.

The mixing length uses the magnitude of `vorticity_rel`. A turbulence model will have to say which it wants.

### Strain rate and the viscous stress

`strain_rate` is the textbook one. The solver's normal stresses leave out the factor of 2, `Vr/r` and the divergence, as noted at the top of `visc.c`.
So `mu * strain_rate**2` is not exactly the work that the solver's stress does.

### Implementation

One kernel forms vorticity and strain rate, as they need the same nine derivatives, and either output may be left out. `vorticity_rel` is a
subtraction after it. The velocity is formed from the conserved
variables in the kernel, with no nodal copy. Both together take 21 ns per cell at 1M cells on one thread and 3.6 on eight. None is cached, in line with other properties in SI units.

### Tests

- Solid body rotation, `Vt = A r`: vorticity `(2 A, 0, 0)` and no strain rate. In a block that turns at `Omega = A`, `vorticity_rel` is zero.
  With the formulas above, `omega_x / 2A` was between
  0.99996 and 1.00001 on the skewed mesh at 9 nodes.
- Free vortex, `Vt = A / r`: no vorticity, and strain rate `2 A / r^2`, to second order.
- Uniform flow along a fixed Cartesian direction, so that `Vr` and `Vt` vary with theta: no vorticity and no strain rate, to second order. That
  needs all of the polar terms.
- Axial shear, `Vx(r)`: both are `|dVx/dr|`.
- The magnitude of `vorticity_rel` gives the cell values of `mu_turb` that the viscous kernel writes, in the buffer of section 1, by
  `<rho> (0.41 <d>)^2 |vorticity_rel|`, where it is under the limit of `3000 mu`. `tests/test_mu_turb_units.py` has that for solid body
  rotation, where the vorticity is known.

## 5. Named fields

### Interface

```python
block.set_field("c", value)   # nodal, broadcast to the shape of the block
block.fields["c"]             # read-only nodal array
list(block.fields)            # the names that this block holds
"c" in block.fields
```

- They are called fields, and not scalars, as all that is promised is a number at each node that goes with the block. It need not be transported, nor
  independent of direction, and the block checks neither. The docs of `block.py` already use "scalar" for metadata, and
  a later solver will want it for what it transports.
- The first `set_field` of a name adds a column. Later ones write to it. There is no separate call to declare one.
- Values are kept in the units given. There is no nondimensional form, and `set_L_ref` and `set_fluid` leave them alone.
- Values must be finite, as for the other setters.
- `name` must be a Python identifier with no leading underscore, and not a data key or a metadata key, as those share the
  record of versions. Otherwise `ValueError`. It may be the same as a property of `Block`, as only `fields` looks it up. So a
  property added to ember later cannot clash with a name in an old file.
- It is for fields that should go with the block. To work on an array once, such as to take its gradient, there is no need of it.
- `fields` is a read-only `Mapping`, in the order of the columns. It is made on access and reads from the instance, so on a view it gives
  the part in the view, and `block.cells.fields` gives cell values.
- `fields` has only what was added by `set_field`. `P`, `x` and the like are fields too, so someone may look for them there. A name that is not there raises
  `KeyError`, listing those that are, and if `Block` has a property of that name says so: "P is a property: use block.P".
- `block.fields["c"] = value` raises `TypeError` and points to `set_field`, as all writes to a block go through a setter.
- They are not attributes made on the fly, so that a misspelt name cannot create a field or hide a method.

### Names belong to the instance

`_data_inds` becomes the record of what columns an instance has. `_data_keys` is only what a new one starts with.

| Where | Now | Change |
|---|---|---|
| `_struct.py`, `__init__` | Uses `nvar`, then makes `_data_inds` | Make `_data_inds` first |
| `_struct.py`, `nvar` | `len(self._data_keys)` | `len(self._data_inds)` |
| `_struct.py`, `_set_metadata_by_key` | Clash test on `_data_keys` | On `_data_inds` |
| `_struct.py`, `empty` | New instance has the class columns | Give it the names and width of the original |
| `block.py`, `memory_usage` | Lists `_data_keys` | List `_data_inds` |
| `block_util.py`, `concatenate` | `Block(shape)`, loops over `_data_keys` | Carry the names, and see "Several blocks" |
| `unstructured.py`, `_nodes_like` | `Block((n_node,))` | Carry the names |

This also mends a fault waiting to happen. If ever a name is added to `Block._data_keys`, a block from an older `.emb`
file has more names than columns, and `reshape` fails. Tried with two names added:
`cannot reshape array of size 130339 into shape (11849,13)`. With `nvar` from `_data_inds` it is the width that was saved.

### Adding a column

`_data` is one contiguous array, so a new column means a new array:

1. Make a Fortran-ordered array one column wider, and copy the old one in.
2. Bind it, and a new `_data_inds` with the name added. The old dictionary is not altered, as old views still hold it.
3. Raise the layout count, as under "Other views".
4. Point the patches of the block at the new array.
5. Write the values and raise the version of the name.

It costs one copy of `_data`, 44 MB per million nodes.

**Patches.** A patch keeps two views of its block, `_block_view` and `_block_view_offset_1`. After a column is added these
would read and write the old array, with no error. Tried: after widening and then setting `Vx` to 55, a patch view still gave 300.

Do not call `attach_to_block` again to mend this. It does far more than make the views, and
`MixingPatch.attach_to_block` drops the settled frame and the step of a run in progress. Move the two lines that make the views into
a method, `Patch._take_views(block)`, for `attach_to_block` and `set_field` both to call.

**Other views.** A view that the user took before, `v = block[0]`, still holds the old array. Left alone it would go on reading and writing that with no
error. The block cannot mend it, as it does not know its views, but the view can tell:

- Views share `_versions` with their parent. It gets one more entry, `_layout`, that counts the columns added since the block was made.
- Each instance keeps the count as it was when its `_data` was taken, in `self._layout`, which `_bare_copy` hands on. If the two differ, the view is stale.
- A stale view raises `ValueError`: "A field was added to the Block that this is a view of after the view was taken, so it has old data: take the view again."
- The check goes in `_get_data_by_keys`, `_set_data_by_keys` and `_bare_copy`, which covers properties, setters, and all
  views and copies of a view. Functions that take `_data` itself, in `block_util.py`, `cut.py`, `_traverse.py`, `unstructured.py` and `average.py`, go through the
  check of names under "Several blocks", which does this too.
- `empty` and `_nodes_like` copy the versions, so they copy the count with them. In a file from before this both are absent, and count as zero.
- `mean` and `nanmean` have data of their own but share the versions, so would be called stale when they are not. They take a copy of the
  versions instead. A `reshape` or `transpose` that numpy had to copy also raises, when it need not. That is safe, and rare.

It costs a lookup and a comparison at each read, in a function that runs over a thousand times a step. A step of `Solver` takes the same time as before, at
8,000 cells and at 150,000, and with five named fields set.

With that:

- Only `set_field` ever adds a column. No solver does so behind the user's back.
- The docstring says to set new fields before taking views.
- A `block.cells` taken before is stale too, and raises. The next `block.cells` is a new one, which has the field.
- No column may be added while a solver runs: `ImplicitSolver` takes the addresses of arrays when it starts.

**On a view.** A view cannot widen its parent, so `set_field` of a new name on one raises, and says to call it on the
whole block, or on a `copy()`. An existing name can be set through a view, as any other field can. A block is a view if
`self._metadata["patches"]._block is not self`, which pickling already uses to tell. The results of `mean` and `nanmean` count as views by this
test although their data are their own, and need a `copy()` first.

**Through `masked`.** `_MaskedBlock` copies the whole array, runs a setter, then puts back what the mask leaves out. A setter that
changes the width breaks that. `set_field` of a new name through a mask raises; of an existing one it works.

### What carries named fields

| Operation | How |
|---|---|
| Slices, `view`, `flip`, `transpose`, `squeeze`, `reshape`, `mean` | No change, once `nvar` is from the instance |
| `copy`, `freeze`, `empty` | `empty` as above, its named fields NaN |
| `.emb` files | No change. Files without named fields still load |
| `Grid.resample` | No change but `empty`: it interpolates every column |
| `interp_from_grid` | Interpolate the named fields of the source with the properties in `STATE`, and `set_field` them on the target |
| `concatenate`, cuts, traverses | Take the width from `_data`, so only need the names, and the check below |
| Averages that mix out | Not carried. They solve for a flow, and a named field has no part in that |

`interp_from_grid(src, fields=False)` leaves them out. Both solvers use that to go from a coarse level to a finer one, where the fields of the coarse grid
are only what was resampled from the fine, and would be written back smeared.

`interp_from_arrays` takes a fixed list of arrays from the user, and stays as it is.

**Several blocks.** `concatenate`, `cut` and the multi-block traverses join the `_data` of several blocks. If the blocks do
not have the same names in the same order, columns would be mixed up with no error. So they check, over the blocks that the cut reaches: the same names in another
order are put in that of the first block, and different names raise `ValueError` with the names that differ.

### Tests

- A field linear in index survives each operation in the table. For those that interpolate, to rounding.
- `block_view` of every kind of patch reads and writes the new array after a column is added, and a mixing patch keeps its settled frame.
- A view taken before a column is added raises when read, set, sliced, copied or cut, and so does a slice of it. One taken after does not, nor
  does a `copy` or a `mean` from before. Setting a name that is there already makes nothing stale.
- A new name on a view or through a mask raises. An existing one writes through to the parent.
- An `.emb` file written before this change loads, and `reshape`, a cut and `set_field` work on it.
- Blocks with the same names in another order cut correctly. With different names they raise.
- Two blocks with different named fields do not affect each other.
- `fields` lists names in the order they were added, also from a file, and is empty on a new block. Its arrays are read-only. Setting an item raises, and so does
  a name that is not there, with a pointer to the property for `fields["P"]`.
- A field with the name of a property, such as `P`, leaves `block.P` as it was.

## Order of work

1. `mu_turb` at nodes, with the solver's cell values in a buffer.
2. `_cells.py` and its kernel, `_CellBlock` and `cells`.
3. `grad`.
4. `vorticity`, `vorticity_rel` and `strain_rate`.
5. Names in `_data_inds` and the check for stale views, with no new interface. All existing tests pass unchanged.
6. `set_field` and `fields`, with what carries them, `cells` among them.

Each can be merged by itself. Named fields come last as they have the most risk, and as `grad` takes arrays nothing else needs them. Each
needs the new names in the lists at the top of `block.py` and a line in `CHANGELOG.rst`. An
example of secondary flow or loss at a cut through a blade row would show them together.

Step 1 changes the solver, but only where it keeps `mu_turb`. It does not use any of the others yet. On a duct of 150,000 cells the flow from both
solvers was bitwise the same as before, from an unset and a uniform viscosity, and the time of a step did not change. A restart is also the same from
the stored viscosity as from the exact cell values, unless the diffusive limit sets the time step of `Solver`: on the duct that took `fac_visc = 100`.

## What comes later

How a solver for transport equations would use these, to show that they are enough. It is not designed in detail here.
Its transported scalars are kept as named fields.

- The user writes a source term for each equation as a function of a block: `block.cells` for values, `block.grad`, `vorticity` and
  `strain_rate` for derivatives.
- The solver marches the cell values of each scalar, upwind and with sinks taken implicitly, once per step. After each it averages them to the nodes
  and closes the seams, so that the nodal column, and so `grad`, cuts and plots, are always valid. This is what section 1 does for `mu_turb`.
- During a run the cell values are then the original and the nodes the copy. So the solver writes the columns of `cells` for its scalars itself, and does
  not raise the version of the nodal one, or `cells` would average the nodes back over them. `set_field` does raise it, so a
  change by the user is taken up. The caching by column in section 2 is there to allow this.
- `update_cached_conserved` raises the versions of the flow only, so it leaves the scalars alone.

**Restarts are a larger matter than for `mu_turb`.** The cell values of a scalar are the solution, and cannot be found again from
anything else. They would be in the cache of the block, which `clear_cache` and pickling drop. To start again from the nodes smears them by the average in
section 1, once for each restart. A converged steady answer should come back to the same, but a run would not go on exactly from where it
stopped, and one stopped early keeps the smearing. If that matters, the solver can save its cell values as restart data of its own, apart from `Block`.

Nothing in that changes the interfaces here. What it adds is its own: the kernel for transport, the exchange of cells at seams, boundary
values of scalars, and a viscous kernel that takes `mu_turb` as given.

## Put right on the way

Found while checking this design, and changed on 2027-01-01:

1. **`block.mu_turb` was not in kg/m/s after a run.** The viscous kernel wrote its nondimensional number straight to a column that `set_mu_turb` and
   the getter took as kg/m/s. The column is now nondimensional for both, on the scale of `mu_nd`, and the getter, `set_mu_turb`,
   `set_fluid` and `set_L_ref` convert. The solver always read the column as nondimensional, so the only change to a run is that a viscosity set
   beforehand now limits the first time step as it should.
2. **The documentation had the mixing length on absolute vorticity.** It is, and is meant to be, that in the frame of the block. The text at the top of
   `solver.py` now says so.

## Left out, and why

- **Spare columns kept in every block,** in place of adding them when wanted. Names would still have to belong to the instance, which is most of
  the work, and any number of spares is a limit.
- **Cell values kept in nodal columns with padding,** as `mu_turb` is. Cuts and averages would be half a cell out, faces at the high end would
  hold no data, and `flip` would put the padding at the wrong end.
- **A general average from nodes to cells,** such as `to_cells(array)`. `cells` has the point properties, and most else can be formed from those:
  `(Po1 - c.Po) / (Po1 - P1)`, with `c = block.cells`, differs from the average of the nodal field only to second order.
- **`cells.mu_turb` from the first node, or raising.** The first fails on a flipped block, and the second leaves out a property that is wanted for loss.
- **Names in `grad`.** See section 3.
- **The velocity gradient tensor and second derivatives.** They can be added when something needs them.
