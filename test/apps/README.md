# Whole programs

Fortran programs that run through all of jforce: flang, the raising passes, the
runtime and a PJRT plugin. `run.py` builds each one for the host and for
jforce, runs both and compares the numbers they print.

```sh
test/apps/run.py                      # small/: 14 small programs, about a minute
test/apps/run.py apps                 # 12 applications
test/apps/run.py --gpu swm tealeaf    # on the GPU
test/apps/run.py gaps                 # small/gaps/: known to fail
```

`--lib` selects another `libjit-code-executor.so`. The applications are taken
from `speeddaemon/test-apps` (clones of the original repositories) and changed
with `patches/<name>.patch`. TeaLeaf, CloverLeaf, Nekbone and miniWeather need
OpenMPI built with flang (`$MPI_HOME`), although they run as one process.

## Applications

As they are, none of the applications runs. With the patches all 12 run, on the CPU
plugin and on one GPU, with small grids. The results were compared with the
same source built for the host, except where the program checks itself
(BabelStream, CloverLeaf, RI-MP2). Performance was not measured, and more than
one GPU was not tried.

| Application | Patch | Error | What had to change |
|---|---|---|---|
| seismic_cpml 2D | +40 -14 | 9e-15 | directives added (CPU code); the point source and the energy sums rewritten |
| seismic_cpml 3D | +68 -125 | 5e-15 | directives added; MPI removed; `x**2` to `x*x` |
| Himeno | +24 -9 | 3e-07 (real(4)) | directives added; module arrays passed as arguments |
| BabelStream | +78 -16 | checks itself | module arrays passed as arguments |
| NEMO tracer advection | +75 -8 | 0 | directives added; allocatable arrays passed as arguments |
| NEMOLite2D | +140 -12 | 2e-17 | directives added; allocatable arrays passed as arguments |
| SWM | +87 -95 | 4e-16 | OpenACC to OpenMP; pointers and assumed-shape arrays to explicit shape |
| TeaLeaf (CG solver) | +375 -424 | 1e-14 | `parallel` + `do` to one combined directive per loop; host `parallel` regions disabled |
| CloverLeaf | +338 -352 | checks itself | combined directives; a pointer passed as an argument; `do k=j,j+1` to `do k=0,1` |
| Nekbone (no multigrid) | +153 -2 | 3e-16 | CG and the operator rewritten with directives; the gather-scatter library (C) stays on the host |
| miniWeather (1 rank) | +250 -119 | 3e-10 | module arrays passed as arguments; private arrays, `x**2` and one array passed twice removed |
| RI-MP2 | +4 -2 | checks itself | a copy of `B32`, so that one array is not passed twice |

The patches also set small grids and write the results to a file.

Two more were not run as applications:

- **Parallel Research Kernels**: `small/prk_loops.f90` has the loops of nstream,
  dgemm, transpose and stencil and works. The tiled variants (`tiled`) and p2p
  (`wavefront`) do not. As they are, the programs use allocatable arrays.
- **POT3D**: not built. It needs HDF5 and MPI, its arrays are allocatable
  arrays of modules, 37 loops are `do concurrent`, and the halo exchange gives
  device pointers to MPI. Copies of its CG loops with array arguments work.

## What does not work

Every item has a program in `small/gaps/`; move it to `small/` when it works.

**Probably easy**

| Gap | Program | Seen in | Notes |
|---|---|---|---|
| `x**2` | `integer_power` | CloverLeaf, miniWeather, seismic_cpml | `math.fpowi` has no lowering; expand small constant powers |
| loop with a constant number of iterations but shifted bounds, `do k=i-1,i+1` | `shifted_bound` | CloverLeaf | shift the loop to start at 0 |
| runtime index in an array expression, `x(:,k) = 0` | `runtime_index_section` | NEMO | TranslatePass wants a constant; a dynamic slice would do |

**More work, but no new idea needed**

| Gap | Program | Seen in | Notes |
|---|---|---|---|
| allocatable, assumed-shape and pointer arrays used directly | `allocatable`, `module_allocatable`, `assumed_shape` | 9 of the 14 | the kernel gets a descriptor instead of the data. **The most common reason to change a program** |
| one array as two arguments | `same_array_twice` | RI-MP2, Nekbone, miniWeather | legal when it is only read. AliasingPass donates both; do not return arguments that are only read |
| scalar that is private at `parallel`, not at the loop | `private_at_parallel` | CloverLeaf, TeaLeaf | looks like a dependence between iterations |
| serial sum with an `if` inside | `serial_loop_if` | | rejected as a dependent loop |

**In our flang, not in jforce**

| Gap | Program | Seen in | Notes |
|---|---|---|---|
| `do concurrent` | `do_concurrent` | POT3D | FlattenTarget aborts |
| private arrays | `private_array` | miniWeather, PRK | |
| host `parallel do` with an `if` inside | `host_parallel_if` | TeaLeaf, PRK | rejected with `--jit-workdistribute`, although it stays on the host |
| `target update` of a section that is not contiguous | `noncontiguous_update` | | **wrong result without an error**: a contiguous range of the same size is transferred |

**Fundamental**

| Gap | Program | Seen in | Notes |
|---|---|---|---|
| number of iterations depends on an outer loop | `triangular` | PolyBench | StableHLO shapes are static; needs a mask or a fallback |
| tiled loops with `min()` bounds | `tiled` | PRK | same; undo the tiling instead |
| dependence between iterations | `wavefront` | PRK p2p | no data-parallel form; needs a fallback |
| MPI with device pointers | | POT3D | the address that the program sees is not a device buffer |
