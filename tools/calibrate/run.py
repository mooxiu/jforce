#!/usr/bin/env python3
"""Measures a machine for jforce's sharding cost model.

Runs jforce-calibrate on every device set given with --devices, --rounds times,
then fits the results with jforce-calibrate-fit. Writes into <output-dir>:
raw.csv, stderr.log, config.json (the config used), and calibration.json and
summary.md from the fit.

jforce chooses only among the device sets in calibration.json, so give the sets
jforce may use; `nvidia-smi topo -m` shows how the GPUs are linked. A set is
written as CUDA_VISIBLE_DEVICES is, e.g. --devices 0 1 1,2 0,1,2.

Every device set gets its own process, as CUDA_VISIBLE_DEVICES has to be set
before CUDA starts. A process starts once the GPUs of its set have no other
process. Rounds are the outer loop, so a change of load over time spreads over
the device sets. Before each process a comment line in raw.csv records the
time, the load average and the processes on the other GPUs.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JFORCE = HERE.parents[1]
# The PJRT plugin and libraries of the speeddaemon checkout around jforce, for
# the variables the environment does not set.
DEPS = JFORCE.parent / "deps"
DEFAULT_ENV = {
    "PJRT_PLUGIN_PATH": f"{DEPS}/pjrt-plugins/pjrt_c_api_gpu_plugin.cuda.so",
    "LD_LIBRARY_PATH": f"{DEPS}/llvm-project/build/lib:{DEPS}/cuda-libs",
    "XLA_FLAGS": "--xla_gpu_unsafe_fallback_to_driver_on_ptxas_not_found=true",
    "TF_CPP_MIN_LOG_LEVEL": "2",
}
TIMEOUT_S = 1800


def query(what, fields):
    """Rows of `nvidia-smi --query-<what>=<fields>`."""
    out = subprocess.run(
        ["nvidia-smi", f"--query-{what}={fields}", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout
    return [[f.strip() for f in line.split(",")]
            for line in out.splitlines() if line.strip()]


def processes(gpu_of_uuid):
    """{GPU id: [pid, ...]} of the GPUs that have a process."""
    busy = {}
    for uuid, pid in query("compute-apps", "gpu_uuid,pid"):
        busy.setdefault(gpu_of_uuid[uuid], []).append(pid)
    return busy


def describe(busy):
    """"GPU 0: pid 123 456, GPU 2: pid 789", or "none"."""
    return ", ".join(f"GPU {g}: pid {' '.join(pids)}"
                     for g, pids in sorted(busy.items())) or "none"


def parse_devices(sets, gpus):
    """The device sets as lists of GPU ids; exits on a malformed one."""
    parsed = []
    for s in sets:
        try:
            ids = [int(i) for i in s.split(",")]
        except ValueError:
            sys.exit(f"not a device set: {s}")
        if len(set(ids)) != len(ids):
            sys.exit(f"a GPU appears twice in {s}")
        missing = [i for i in ids if i not in gpus]
        if missing:
            sys.exit(f"no GPU {missing[0]} in {s}; nvidia-smi lists "
                     f"{sorted(gpus)}")
        parsed.append(ids)
    return parsed


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--devices", nargs="+", required=True, metavar="SET",
                        help="device sets, e.g. 0 1 1,2 0,1,2")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--config", type=Path,
                        default=HERE / "default.json",
                        help="what to measure (default: default.json)")
    parser.add_argument("--build-dir", type=Path,
                        default=JFORCE / "build-release",
                        help="where jforce-calibrate and jforce-calibrate-fit "
                        "are (default: jforce/build-release)")
    args = parser.parse_args()

    calibrate = args.build_dir / "jforce-calibrate"
    fit = args.build_dir / "jforce-calibrate-fit"
    for tool in (calibrate, fit):
        if not tool.is_file():
            sys.exit(f"no {tool}; build it first")
    gpu_of_uuid = {uuid: int(index)
                   for index, uuid in query("gpu", "index,uuid")}
    device_sets = parse_devices(args.devices, set(gpu_of_uuid.values()))

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = out_dir / "config.json"
    shutil.copyfile(args.config, config)
    raw = out_dir / "raw.csv"
    raw.write_text("devices,kind,dtype,bytes,flops,reps,median_s,min_s\n")
    env = dict(os.environ)
    for name, value in DEFAULT_ENV.items():
        env.setdefault(name, value)

    failed = 0
    for r in range(1, args.rounds + 1):
        for ids in device_sets:
            name = ",".join(map(str, ids))
            waiting = False
            while busy := {g: p for g, p in processes(gpu_of_uuid).items()
                           if g in ids}:
                if not waiting:
                    print(f"waiting for {describe(busy)} "
                          f"({time.strftime('%T')})", flush=True)
                    waiting = True
                time.sleep(5)
            others = processes(gpu_of_uuid)
            load = " ".join(Path("/proc/loadavg").read_text().split()[:3])
            print(f"round {r} devices {name} ({time.strftime('%T')})",
                  flush=True)
            with open(raw, "a") as out, \
                    open(out_dir / "stderr.log", "a") as err:
                out.write(f"# round {r} devices {name} "
                          f"{time.strftime('%T')} load {load} "
                          f"other processes {describe(others)}\n")
                out.flush()
                try:
                    code = subprocess.run(
                        [calibrate, config], stdout=out, stderr=err,
                        stdin=subprocess.DEVNULL, timeout=TIMEOUT_S,
                        env=dict(env, CUDA_VISIBLE_DEVICES=name)).returncode
                except subprocess.TimeoutExpired:
                    code = "timeout"
                if code != 0:
                    out.write(f"# exit code {code} for devices {name}\n")
                    failed += 1
    print(f"all measured ({time.strftime('%T')})", flush=True)

    if failed:
        print(f"{failed} jforce-calibrate processes failed; see the "
              f"'# exit code' lines of {raw} and {out_dir / 'stderr.log'}",
              file=sys.stderr, flush=True)
    if subprocess.run([fit, out_dir]).returncode != 0 or failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
