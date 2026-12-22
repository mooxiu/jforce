# calibrate

Measures how fast a machine is, for the sharding cost model. jforce reads the
result through `JFORCE_CALIBRATION`, which `JFORCE_FLOW_IN` requires
(`src/runtime/sharding/calibration-reader.h`). Measure once per machine.

```sh
cmake --build build-release --target jforce-calibrate jforce-calibrate-fit
tools/calibrate/run.py <dir> --devices 0 1 2 1,2 0,1,2
```

`run.py` runs `jforce-calibrate` once per device set and round (`--rounds`,
3 by default), each time once the GPUs of the set have no other process, and
then `jforce-calibrate-fit`, which writes `<dir>/calibration.json` and
`<dir>/summary.md`. A device set takes about 40 s per round. jforce chooses
only among the device sets in `calibration.json`, so give the sets jforce may
use; `nvidia-smi topo -m` shows how the GPUs are linked. `run.py --help` lists
the other options. To fit again, run `build-release/jforce-calibrate-fit <dir>`.

`jforce-calibrate` sets the environment and compile options with the same
functions as `JitManager` (`src/runtime/pjrt-options.h`), so it measures what
jforce gets. Measure again when those change. `run.py` takes `PJRT_PLUGIN_PATH`
and `LD_LIBRARY_PATH` from the environment, or else from the speeddaemon
checkout around jforce (`deps/`).

## What to measure

`run.py` passes `default.json` (or `--config`) to `jforce-calibrate` and
copies it to `<dir>/config.json`. A config lists the modules to measure, in
order:

```json
[
  {"kind": "dot", "sizes": [1024, 2048, 4096, 8192]},
  {"kind": "all-gather", "sizes": [8192, 32768]}
]
```

The kinds, and what a size is for each, are listed at the top of
`calibrate.cpp`. On one device the collectives are skipped. For a quick
measurement, pass the config inline (with `PJRT_PLUGIN_PATH` and
`LD_LIBRARY_PATH` as in `run.py`):

```sh
CUDA_VISIBLE_DEVICES=1,2 build-release/jforce-calibrate <(echo '[{"kind": "all-gather", "sizes": [1048576]}]')
```

## calibration.json

```json
{
  "compute": {
    "0": {
        "f64_flops": 1.92e13, 
        "f32_flops": 1.37e14, 
        "bandwidth": 1.54e12
    }
  },
  "collectives": {
    "0+1": {
      "all-gather": {
        "alpha_s": 1.49e-4, 
        "beta_bytes_per_s": 3.79e9, 
        "max_rel_error": 0.16
      }
    }
  }
}
```

- A device set is named by its `CUDA_VISIBLE_DEVICES` ids joined by `+`.
- `compute`: peak of one device, in flops/s and bytes/s.
- `collectives`: time = `alpha_s` + bytes / `beta_bytes_per_s`, for
  `all-gather`, `all-reduce`, `all-to-all` (and `reduce-scatter`, which jforce
  does not use). `bytes` is the size of the whole logical tensor that is
  communicated: the result of an all-gather, the summed tensor of an
  all-reduce, the whole matrix of an all-to-all.

Measurement details and the results of the development machine are in
speeddaemon's `docs/calibrate/README.md`.
