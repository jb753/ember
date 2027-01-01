# Named scalars, cell values and gradients on a Block

2027-01-01. Status: design, none of the four features implemented. Written against `6898a0a`.

## Summary

Four additions to `ember.block.Block`:

| Feature | Interface | Gives |
|---|---|---|
| Named scalars | `set_scalar(name, value)`, `get_scalar(name)` | Any nodal field, carried with the block |
| Cell values | `cells` | A read-only `Block` of the values at cell centres |
| Gradients | `grad(field)` | Gradient at cells of a nodal property, named scalar or array |
| Velocity gradients | `vorticity`, `strain` | Vorticity vector and strain rate magnitude at cells |

Each is of use in post-processing by itself. Together they are what a later solver for transport equations, such as a
turbulence model or a coolant tracer, needs from a `Block`. That solver is not part of this work: see "What comes later".

One rule says where things go: **values at a point are on `block` and `block.cells`, and anything formed from the grid is
on `block`.** So volumes, areas, gradients and vorticity are on `block`, in cell arrays of the same shape as
`block.cells.P`.

Example, the dissipation by molecular viscosity in a block:

```python
phi = block.cells.mu * block.strain**2      # W/m^3, of incompressible flow
loss = (phi * block.vol).sum()              # W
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
  leaves the last node along each axis unwritten. It is stored nondimensionally, and read in kg/m/s.

## 1. Named scalars

### Interface

```python
block.set_scalar(name, value)   # nodal, broadcast to the shape of the block
block.get_scalar(name)          # read-only nodal view
```

- The first `set_scalar` of a name adds a column. Later ones write to it. There is no separate call to declare one.
- Values are kept in the units given. There is no nondimensional form, and `set_L_ref` and `set_fluid` leave them alone.
- Values must be finite, as for the other setters.
- `name` must be a Python identifier that is not an attribute of `Block`, a data key or a metadata key. So
  `grad(name)` can never be ambiguous. Otherwise `ValueError`.
- `get_scalar` of a name that is not there raises `KeyError`, listing those that are.
- `get_scalar` and `set_scalar`, and not attributes made on the fly, so that a misspelt name cannot create a field or hide
  a method.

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
3. Point the patches of the block at the new array.
4. Write the values and raise the version of the name.

It costs one copy of `_data`, 44 MB per million nodes.

**Patches.** A patch keeps two views of its block, `_block_view` and `_block_view_offset_1`. After a column is added these
would read and write the old array, with no error. Tried: after widening and then setting `Vx` to 55, a patch view still gave 300.

Do not call `attach_to_block` again to mend this. It does far more than make the views, and
`MixingPatch.attach_to_block` drops the settled frame and the step of a run in progress. Move the two lines that make the views into
a method, `Patch._take_views(block)`, for `attach_to_block` and `set_scalar` both to call.

**Other views.** A view that the user took before, `v = block[0]`, goes on reading the old array. This cannot be detected
or mended from the block. So:

- Only `set_scalar` ever adds a column. No solver does so behind the user's back.
- The docstring says to set scalars before taking views.
- No column may be added while a solver runs: `ImplicitSolver` takes the addresses of arrays when it starts.

**On a view.** A view cannot widen its parent, so `set_scalar` of a new name on one raises, and says to call it on the
whole block, or on a `copy()`. An existing name can be set through a view, as any other field can. A block is a view if
`self._metadata["patches"]._block is not self`, which pickling already uses to tell. The results of `mean` and `nanmean` count as views by this
test although their data are their own, and need a `copy()` first.

**Through `masked`.** `_MaskedBlock` copies the whole array, runs a setter, then puts back what the mask leaves out. A setter that
changes the width breaks that. `set_scalar` of a new name through a mask raises; of an existing one it works.

### What carries scalars

| Operation | How |
|---|---|
| Slices, `view`, `flip`, `transpose`, `squeeze`, `reshape`, `mean` | No change, once `nvar` is from the instance |
| `copy`, `freeze`, `empty` | `empty` as above, its scalars NaN |
| `.emb` files | No change. Files without scalars still load |
| `Grid.resample` | No change but `empty`: it interpolates every column |
| `interp_from_grid` | Interpolate the scalars of the source with the fields in `STATE`, and `set_scalar` them on the target |
| `concatenate`, cuts, traverses | Take the width from `_data`, so only need the names, and the check below |
| Averages that mix out | Not carried. They solve for a flow, and a scalar has no part in that |

`interp_from_arrays` takes a fixed list of arrays from the user, and stays as it is.

**Several blocks.** `concatenate`, `cut` and the multi-block traverses join the `_data` of several blocks. If the blocks do
not have the same names in the same order, columns would be mixed up with no error. They must check: the same names in another
order are put in that of the first block, and different names raise `ValueError` with the names that differ.

### Tests

- A scalar linear in index survives each operation in the table. For those that interpolate, to rounding.
- `block_view` of every kind of patch reads and writes the new array after a column is added, and a mixing patch keeps its settled frame.
- A new name on a view or through a mask raises. An existing one writes through to the parent.
- An `.emb` file written before this change loads, and `reshape`, a cut and `set_scalar` work on it.
- Blocks with the same names in another order cut correctly. With different names they raise.
- Two blocks with different scalars do not affect each other.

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
| `x`, `r`, `t`, `wdist`, `fac_lam`, scalars | Mean of the 8 corners |
| `rho`, `rhoVx`, `rhoVr`, `rhorVt` | Mean of the 8 corners |
| `rhoe` | `<rho u> + (<rhoVx>^2 + <rhoVr>^2 + (<rhorVt>/<r>)^2) / (2 <rho>)` |
| `mu_turb` | The value at the first node, which is that of the cell. Not a mean. |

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
  mean of the nodal property. The difference is second order in the size of the cell. To average a nodal field as it is, use
  `set_scalar`.

### What raises

A `Block` forms volumes and areas from its coordinates, and would take the cell centres for nodes of a grid. Tried: `vol` of
such a block has shape `(39, 15, 15)` where there are `(40, 16, 16)` cells, and no error.

So `cells` is a private subclass, `_CellBlock(Block)`, on which these raise `AttributeError`:

- Geometry: `vol`, `dAi`, `dAj`, `dAk`, `dA_quad`, and their `_nd` forms.
- The new ones: `cells`, `grad`, `vorticity`, `strain`.
- What belongs to walls, patches and the solver: `ijk_wall_conv`, `ijk_wall_visc`, `Omega_wall`, `i_cusp`, `j_cusp`,
  `residual_nd`, `F_body_nd`, `dt_vol_nd`, `scratch`, `store` and the like.

The message says where to go: "vol needs the grid nodes, which block.cells does not have: use block.vol". A test goes over
every public property of `Block` and checks that each is either in the list or gives an array of the shape of the cells, so that
a property added later has to be put on one side or the other.

Slices and copies keep the class, so they raise as well.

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
| Flow | Any of the five conserved variables |
| `wdist`, `fac_lam`, `mu_turb`, each scalar | Its own |

- A refresh raises the versions of the cell block, so its own cached `P_nd` and so on are formed again.
- It is done in place, as cached arrays are now. So `c = block.cells`, then a change to the flow, then `block.cells`
  alters `c` too. The docstring says to `copy()` a state that is to be kept.
- Metadata, such as `fluid`, `Omega` and `Nb`, are copied over on each access, bar the patches.
- As everywhere, writing to `conserved_nd` needs `update_cached_conserved()` after it.
- Fields never set are left so, and raise when read, as on any block. Coordinates work with no flow set.

### Cost

About 44 MB per million cells, and 4 MB for each scalar. `node_to_cell` on five columns takes 4.8 ns per cell on one thread
at 1M cells. The flow refresh also needs `u`, which the solver has cached. Nothing is made unless `cells` is used, so the solver as it is now
does not change.

### Tests

- The pressure case above: `cells.P` is the mean of the corners for a perfect gas, with shear and swirl.
- **The polar source.** `((c.P - P_offset) + c.rho * c.Vt**2) / c.r * block.vol` is what `set_polar_source` in `adapt.f90` adds to
  `F_body_nd[..., 2]`, to rounding. That tests averages, units and signs against the solver at once.
- After each setter `cells` is up to date, and a scalar that is set again refreshes only itself.
- The list of what raises, on the cell block and on a slice of it.
- Setters raise. `copy()` can be written to, and does not affect the parent.

## 3. Gradients: `block.grad(field)`

### Interface

```python
g = block.grad("P")                     # (ni-1, nj-1, nk-1, 3)
g = block.grad(block.P / block.rho)     # of any nodal array
```

- The components are `(d/dx, d/dr, (1/r) d/dtheta)`, per metre, times the units of the field.
- `field` is a name or an array. A name is that of a named scalar, or of a property of `Block` that is a nodal array, such as `P`, `T`,
  `s`, `Ma` or `rhorVt`. An array has the shape of the block, one number a node, or `ValueError`.
- `Vr` and `Vt` are along directions that turn with theta. Their derivatives are not components of the velocity gradient without
  terms such as `Vt/r`. By name, `Vr`, `Vt`, `Vt_rel` and `rhoVr` raise `ValueError` and point to `vorticity` and `strain`. `Vx` is allowed.
- **An array says nothing of what it is, so `block.grad(block.Vt)` cannot be refused.** It gives the plain derivatives of the numbers. The
  docstring has a warning, and it is for the user to heed:

  > Only for scalars. Do not pass `block.Vr`, `block.Vt`, `block.Vt_rel`, or an array made from one that is still a component along r or theta,
  > such as `block.rhoVr`. As those directions turn with theta, the result lacks terms such as `Vt/r` and is not the gradient of the velocity. Use
  > `vorticity` or `strain`. `block.Vx`, magnitudes such as `block.V`, and the angular momentum `block.r * block.Vt` are scalars, and safe.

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

Speed has not been measured. The viscous kernel does four gradients, the stress and the fluxes in about 45 ns per cell, so a target of 10 ns per cell
for one gradient is reasonable.

### Tests

- A uniform field gives exactly zero.
- Second order convergence on the mesh above, for each component.
- `grad("x")` is `(1, 0, 0)` and `grad("r")` is `(0, 1, 0)`, to rounding, or to second order on the skewed mesh.
- `block[i0:i1].grad(name)` is the same as that part of `block.grad(name)`, and `grad("P")` the same as `grad(block.P)`.
- A name that does not exist, one that is not nodal such as `vol`, and the velocity components by name raise. So does an array of
  another shape.

## 4. Velocity gradients: `vorticity` and `strain`

### Interface

```python
block.vorticity     # (ni-1, nj-1, nk-1, 3), components x, r, theta [1/s]
block.strain        # (ni-1, nj-1, nk-1), sqrt(2 S_ij S_ij) [1/s]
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
and neither model nor plot has yet asked for the whole tensor.

### Frames

Vorticity is that of the absolute velocity. In the frame of the block the axial component is less by twice the speed of
rotation:

```python
w_rel = block.vorticity - [2 * block.Omega, 0, 0]
```

Strain is the same in both, as solid body rotation has none.

The mixing length uses the vorticity in the frame of the block, which is `w_rel`. A turbulence model will have to say which it wants.

### Strain and the viscous stress

`strain` is the textbook one. The solver's normal stresses leave out the factor of 2, `Vr/r` and the divergence, as noted at the top of `visc.c`.
So `mu * strain**2` is not exactly the work that the solver's stress does.

### Implementation

One kernel forms both, as they need the same nine derivatives, and either output may be left out. The velocity is formed from the conserved
variables in the kernel, with no nodal copy. Neither is cached, in line with other properties in SI units.

### Tests

- Solid body rotation, `Vt = A r`: vorticity `(2 A, 0, 0)` and no strain. With the formulas above, `omega_x / 2A` was between
  0.99996 and 1.00001 on the skewed mesh at 9 nodes.
- Free vortex, `Vt = A / r`: no vorticity, and strain `2 A / r^2`, to second order.
- Uniform flow along a fixed Cartesian direction, so that `Vr` and `Vt` vary with theta: no vorticity and no strain, to second order. That
  needs all of the polar terms.
- Axial shear, `Vx(r)`: both are `|dVx/dr|`.
- The magnitude of `w_rel` gives the `mu_turb` of the viscous kernel by `<rho> (0.41 <d>)^2 |w_rel|`, where it is under the limit
  of `3000 mu`. `tests/test_mu_turb_units.py` has that for solid body rotation, where the vorticity is known.

## Order of work

1. Names in `_data_inds`, with no new interface. All existing tests pass unchanged.
2. `set_scalar` and `get_scalar`, with what carries them.
3. `_cells.py` and its kernel, `_CellBlock` and `cells`.
4. `grad`.
5. `vorticity` and `strain`.

Each can be merged by itself. Each needs the new names in the lists at the top of `block.py` and a line in `CHANGELOG.rst`. An
example of secondary flow or loss at a cut through a blade row would show all four.

The solver does not use any of them yet, so its speed and results should not change. Check that the width of `_data`
with a scalar set makes no difference to a step: columns are contiguous, so kernels never touch the new one.

## What comes later

How a solver for transport equations would use these, to show that they are enough. It is not designed in detail here.

- The user writes a source term for each equation as a function of a block: `block.cells` for values, `block.grad`, `vorticity` and
  `strain` for derivatives.
- The solver marches the cell values of each scalar, upwind and with sinks taken implicitly, once per step. After each it averages them to the nodes
  and closes the seams, so that the nodal column, and so `grad`, cuts and plots, are always valid.
- During a run the cell values are then the original and the nodes the copy. So the solver writes the scalar columns of `cells` itself, and does
  not raise the version of the nodal one, or `cells` would average the nodes back over them. `set_scalar` does raise it, so a
  change by the user is taken up. The caching by column in section 2 is there to allow this.
- `update_cached_conserved` raises the versions of the flow only, so it leaves the scalars alone.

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
- **A general average from nodes to cells,** such as `to_cells(array)`. `set_scalar` and `cells` do it.
- **The velocity gradient tensor and second derivatives.** They can be added when something needs them.

## Open question

Should `mu_turb` move to a proper cell array? It would do away with the exception in section 2, but interpolation between grids and the plugins
use the nodal column.
