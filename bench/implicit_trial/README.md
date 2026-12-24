# Trial of an implicit step on tetrahedra

The throwaway scripts behind `docs/dev/unstructured_implicit.md`, as they were run
but for their paths. Dense, not linted, and to be replaced by kernels in the solver.

| File | Holds |
|---|---|
| `mgl.c` | Assembly of the 5x5 blocks, their sums over groups, sweeps, V-cycle, pairing of nodes; and the earlier single passes |
| `fast.c`, `fast.py` | The tuned step: the fine level without stored blocks. Needs `mgl.c` for the coarse levels |
| `step.py`, `geo_fast.py` | Drivers of the tuned step, on the straight duct and on those that contract |
| `check_fast.py` | Tuned kernels against the plain ones |
| `mgl.py` | The implicit march, and a driver on the straight duct |
| `geo.py` | Implicit against explicit on ducts that contract and swirl |
| `dres.py` | Dissipation in the residual, explicit solver |
| `nr.py` | Inlet and outlet that do not reflect |

From the root of the repository:

```bash
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/mgl.so bench/implicit_trial/mgl.c -lm
gcc -Ofast -march=haswell -fopenmp-simd -shared -fPIC -o bench/implicit_trial/fast.so bench/implicit_trial/fast.c bench/implicit_trial/mgl.c -lm
export OMP_NUM_THREADS=1
uv run python bench/implicit_trial/check_fast.py
uv run python bench/implicit_trial/step.py "cls='K2',nc=1000000,n=16,sig=.3,builds=(0,)"
uv run python bench/implicit_trial/mgl.py "nc=1,kind='ember',n=40"
GRID="dict(ncell=1000000)" uv run python bench/implicit_trial/mgl.py "nc=1,kind='ember',n=44"
uv run python bench/implicit_trial/geo.py "duct=dict(bump=.15,swirl=.3),om=.3,n=150"
```

- `kind` is `'ember'` for the groups of the package, `'pair'` for strongest links, `None` for
  `nc` plain passes. `ex=1` runs the explicit solver.
- `SHUF=1` puts the nodes in random order. `GRID` is passed to `build_duct_grid`.
- The 1M duct takes about 4 GB. Run no more than two at once.
