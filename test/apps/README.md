# Whole programs

Fortran programs that run through all of jforce: flang, the raising passes, the
runtime and a PJRT plugin. `run.py` builds each one for the host and for
jforce, runs both and compares the numbers they print.

```sh
test/apps/run.py                      # small/: 20 small programs, about a minute
test/apps/run.py apps                 # 14 applications
test/apps/run.py --gpu swm tealeaf    # on the GPU
test/apps/run.py gaps                 # small/gaps/: known to fail
```

`--lib` selects another `libjit-code-executor.so`. The applications are taken
from `speeddaemon/test-apps` (clones of the original repositories). TeaLeaf,
CloverLeaf, Nekbone and miniWeather need OpenMPI built with flang (`$MPI_HOME`),
although they run as one process.

## Status of this branch

Checked at 80e5d26 with the CPU plugin. None of the ten applications without
workarounds runs yet. The fixes come from `jforce3/fix-bugs-claude`, in this
order; with all of them the ten applications give the right result.

| Order | Fix | Applications | Small programs | Done |
|---|---|---|---|---|
| 1 | 51e14a6, one element outside of loops | seismic_cpml 2D and 3D | `single_element` | yes |
| 2 | 0fb3f03 and 76dfb23, arrays passed by descriptor | BabelStream, PRK nstream, PRK stencil, Himeno, NEMO tracer advection, SWM | `descriptor_args` | |
| 3 | 72546b6, loops and stores inside an `if` | NEMOLite2D (**wrong without an error** once 2 is in) | `if_stores`, `if_scalars` | |
| 4 | 240d08e and 401cbe3, stores with a mask | TeaLeaf (**wrong without an error** now, also needs 3) | `masked_store`, `diagonal_store` | |

These small programs fail too, but no application needs them: `mapped_logical`,
`overlapping_args`, `private_scalars`, `serial_reductions`, `shifted_bound`,
`update_section`.

## Which source is used

- An application that ships OpenMP target directives is not changed. If it does
  not run, that is a gap of jforce.
- An application without target directives is ported with `patches/<name>.patch`.
  The port has the directives that one would write for any compiler, nothing
  that is only there for jforce: it also compiles with plain flang.
- MPI may be removed from a port.

`run.py` chooses a small problem by editing the copy (`edit` in `APPS`), not in
the patch.

## Applications

With all fixes of `jforce3/fix-bugs-claude`, these run on the CPU plugin and on
one GPU with the right result.

| Application | Source | Error | Notes |
|---|---|---|---|
| BabelStream | unmodified | checks itself | |
| PRK nstream | unmodified | checks itself | |
| PRK stencil | unmodified | checks itself | only with tile size = grid size, and the program reads at most 3 digits of the tile size, so n <= 999 |
| Himeno | port, +15 -3 | 4e-07 (real(4)) | |
| NEMO tracer advection | port, +86 -8 | 0 | |
| NEMOLite2D | port, +57 | 2e-17 | |
| SWM | port, +21 -21 | 4e-16 | OpenACC directives translated to OpenMP |
| seismic_cpml 2D | port, +51 -19 | 9e-15 | |
| seismic_cpml 3D | port, +112 -140 | 5e-15 | MPI removed |
| TeaLeaf (CG solver) | port, +400 -411 | 1e-14 | host `parallel` + `do` turned into one target directive per loop |

These do not run unmodified. The four with a patch run with workarounds for
jforce, which is not a result, only a test of everything else in them.

| Application | What stops it | Where |
|---|---|---|
| RI-MP2 | one array is passed as two arguments (`same_array_twice`) | jforce |
| Nekbone | same, in `glsc3(r,c,r,n)` | jforce |
| miniWeather | private arrays, `nowait`, `target update` with `depend`; then arrays passed twice | flang, jforce |
| CloverLeaf | 9 of 15 kernel files work. `PdV`, `advec_mom` and `advec_cell` have an `if` around the loops (`runtime_if`), `generate_chunk` and `update_halo` are not flattened, `field_summary` loses its sums (see below) | jforce, flang |
| PRK stencil (default), transpose | `min()` in the bounds of tiles (`tiled`), private arrays (`private_array`) | jforce, flang |
| PRK dgemm | host `parallel do` with an `if` (`host_parallel_if`) | flang |
| PRK p2p | the source is not valid Fortran (no `use prk`, no `end target`) | the program |
| POT3D | not built: HDF5. 37 loops are `do concurrent` (`do_concurrent`), and MPI gets device pointers | flang, jforce |

CloverLeaf is not a good reference even without jforce: `calc_dt` and
`field_summary` have a `reduction` on a `do` inside `target` without mapping the
scalar, so the sum is lost. Compiled with plain flang for the GPU it runs, but
reports NOT PASSED.

## What does not work

Every item has a program in `small/gaps/`; move it to `small/` when it works.

**In jforce**

| Gap | Program | Notes |
|---|---|---|
| `if` around the loops of a region | `runtime_if` | `scf.if` has no lowering; `stablehlo.if`, or a select of old and new values |
| runtime index in an array expression, `x(:,k) = 0` | `runtime_index_section` | TranslatePass wants a constant; a dynamic slice would do |
| serial sum with an `if` inside | `serial_loop_if` | rejected as a dependent loop |
| one array as two arguments | `same_array_twice` | legal when it is only read. AliasingPass donates both |

**In our flang**

| Gap | Program | Notes |
|---|---|---|
| `do concurrent` | `do_concurrent` | FlattenTarget.cpp:75 asserts integer loop bounds, these are `index`. Looks small |
| private arrays | `private_array` | |
| `nowait` or `depend` on a target region | `target_nowait` | `llvm_unreachable("JIT target with task unsupported")` in OMPIRBuilder. Launches wait for their end anyway, so running the regions in program order would be correct |
| `depend` on `target update` | `update_depend` | plain flang cannot compile it either |
| `parallel private(t)` with two loops | `private_two_loops` | |
| host `parallel do` with an `if` inside | `host_parallel_if` | rejected with `--jit-workdistribute`, although it stays on the host |
| `target update` of a section that is not contiguous | `noncontiguous_update` | **wrong result without an error**: a contiguous range of the same size is transferred. Plain flang has the same bug |

**Fundamental**

| Gap | Program | Notes |
|---|---|---|
| number of iterations depends on an outer loop | `triangular` | StableHLO shapes are static; needs a mask or a fallback |
| tiled loops with `min()` bounds | `tiled` | same; undo the tiling instead |
| dependence between iterations | `wavefront` | no data-parallel form. Plain flang cannot compile `ordered depend` either |
| MPI with device pointers | | the address that the program sees is not a device buffer |
