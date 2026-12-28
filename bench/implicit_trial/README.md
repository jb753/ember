# Trial of an implicit step on tetrahedra

The throwaway scripts behind `docs/dev/unstructured_implicit.md`, as they were run
but for their paths. `gridin.c` and `gridin.py` are now `src/ember/_implicit_c/implicit.c` and
`src/ember/_implicit.py`, which have moved on from here: cusps, and a fix to reads outside arrays. Dense, not linted, and to be replaced by kernels in the solver.

Most need `ember.unstructured_solver`, which has been removed: run them at commit 3612ada.

| File | Holds |
|---|---|
| `mgl.c` | Assembly of the 5x5 blocks, their sums over groups, sweeps, V-cycle, pairing of nodes; and the earlier single passes |
| `fast.c`, `fast.py` | The tuned step: the fine level without stored blocks. Needs `mgl.c` for the coarse levels |
| `step.py`, `geo_fast.py` | Drivers of the tuned step, on the straight duct and on those that contract |
| `passage.py` | A multi-block periodic passage as tetrahedra. Writes `oh.pkl` from a turbigen run; needs scipy: `uv run --with scipy python bench/implicit_trial/passage.py bench/implicit_trial/oh.pkl` |
| `oh.py`, `hold.py` | The compressor passage, and the same with the flow at one edge of the blade held. `hold.py` needs `oh.py "n=900,ev=10,builds=20,w=.7,save='w.7'"` first |
| `visc.c`, `visc.py` | Viscous terms: linear elements, mixing length, wall function |
| `check_visc.py`, `check_wall.py` | The viscous residual against exact cases, and against the structured solver on a frozen flow |
| `duct_visc.py`, `ohv.py` | The viscous duct, and the viscous compressor passage. For the second, `passage.py <pickle> <grid.emb>` converts a mesh written by `Grid.write_emb` |
| `hexes.py` | The implicit step on hexahedra, with a matrix on links between pairs of nodes. `hexes.py check` holds the links to the real residual, `hexes.py geo "links='cell'"` runs the duct that contracts and swirls, and `hexes.py "links='cell',nc=1000000"` the straight one |
| `hvisc.c`, `hvisc.py` | Viscous terms on hexahedra, as the structured solver has them. `ohv.py` uses them if the passage is of hexahedra, which `passage.py <pickle> <grid.emb> hex` writes |
| `check_hvisc.py` | Those against the structured solver, node by node, on a duct and on a passage |
| `gridin.c`, `gridin.py` | The implicit step in place on a multi-block `Grid` of hexahedra, by the package's own kernels but for the linear equations. `Implicit(grid).run(60)` |
| `run_gridin.py` | That on the compressor: `run_gridin.py <pickle> <grid.emb> "n=70"`. The pickle is for the monitors alone. `GRIDSO=gridfull.so` for full precision |
| `lisa.py` | That on the turbine of `examples/run_stage.py`: `lisa.py "n=130,sfd=.0125"`, with the damping of its slow swing |
| `check_gridin.py`, `check_gridin.c` | Its kernels against those of `fast.c`, on one flow: `check_gridin.py <pickle> <grid.emb>` |
| `check_smooth.py` | Its filter against `smooth3d_adaptive` of the package, and their times: `check_smooth.py <grid.emb>` |
| `check_fast.py` | Tuned kernels against the plain ones |
| `mgl.py` | The implicit march, and a driver on the straight duct |
| `geo.py` | Implicit against explicit on ducts that contract and swirl |
| `dres.py` | Dissipation in the residual, explicit solver |
| `nr.py` | Inlet and outlet that do not reflect |

From the root of the repository:

```bash
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/mgl.so bench/implicit_trial/mgl.c -lm
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/fast.so bench/implicit_trial/fast.c bench/implicit_trial/mgl.c -lm
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/viscous.so bench/implicit_trial/visc.c -lm
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/hviscous.so bench/implicit_trial/hvisc.c -lm
gcc -DHALFS -Ofast -march=haswell -fopenmp -shared -fPIC -o bench/implicit_trial/gridkern.so bench/implicit_trial/gridin.c bench/implicit_trial/mgl.c -lm
gcc -Ofast -march=haswell -fopenmp -shared -fPIC -o bench/implicit_trial/gridfull.so bench/implicit_trial/gridin.c bench/implicit_trial/mgl.c -lm
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/check.so bench/implicit_trial/check_gridin.c bench/implicit_trial/mgl.c -lm
gcc -O3 -march=haswell -shared -fPIC -o bench/implicit_trial/setup.so bench/implicit_trial/setup.c -lm
export OMP_NUM_THREADS=1
uv run python bench/implicit_trial/check_visc.py
uv run python bench/implicit_trial/duct_visc.py 17 40 "n=200" "solver='struct',n=3000"
uv run python bench/implicit_trial/check_fast.py
uv run python bench/implicit_trial/step.py "cls='K2',nc=1000000,n=16,sig=.3,builds=(0,)"
uv run python bench/implicit_trial/mgl.py "nc=1,kind='ember',n=40"
GRID="dict(ncell=1000000)" uv run python bench/implicit_trial/mgl.py "nc=1,kind='ember',n=44"
uv run python bench/implicit_trial/geo.py "duct=dict(bump=.15,swirl=.3),om=.3,n=150"
```

- Best settings for viscous flow: `gam=2,gam1=1,vevery=3,vstart=5,builds=(0,5)+tuple(range(20,2000,20))` with `duct_visc.py` or `ohv.py`.
- Smoothing is by default that of the structured solver. For constant smoothing give `adaptive=False` with a small `sf2`, as `sf2=.0016`.
  `shock.py "(97,9,9)" ""` runs a normal shock. `passage.tail_wdist` leaves the trailing edge out of the wall distance.
- `kind` is `'ember'` for the groups of the package, `'pair'` for strongest links, `None` for
  `nc` plain passes. `ex=1` runs the explicit solver.
- `SHUF=1` puts the nodes in random order. `GRID` is passed to `build_duct_grid`.
- The 1M duct takes about 4 GB. Run no more than two at once.
