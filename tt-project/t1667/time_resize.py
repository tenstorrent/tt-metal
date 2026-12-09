"""t1667: time prepare_reference_frames on a full-length 1080p reference, base tree against head tree.

    time_resize.py <base tree> <head tree>     prints one JSON object

328 seeded random uint8 frames of 1920x1080, match mode onto a 1344x768 canvas. Each run is its own process
(`--one <tree>`), base and head take turns, 3 runs each. The head runs with its default thread cap.
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

REPEATS = 3
FRAMES, HEIGHT, WIDTH = 328, 1080, 1920
THREADS_ENV = "MINIMAX_H3_REFERENCE_RESIZE_THREADS"


def one(tree):
    sys.path.insert(0, tree)
    import numpy as np

    from models.tt_dit.pipelines.minimax_h3 import packing_ref2va as rp

    if not os.path.realpath(rp.__file__).startswith(os.path.realpath(tree) + os.sep):
        sys.exit(f"packing_ref2va came from {rp.__file__}, not from {tree}")
    frames = np.random.default_rng(1667).integers(0, 256, (FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    threads = getattr(rp, "_reference_resize_threads", lambda n: 1)(len(frames))
    start = time.perf_counter()
    out = rp.prepare_reference_frames(frames, FRAMES, mode="match", target_width=1344, target_height=768)
    seconds = time.perf_counter() - start
    print(
        json.dumps(
            {
                "seconds": round(seconds, 3),
                "threads": threads,
                "shape": list(out.shape),
                "dtype": str(out.dtype),
                "sha256": hashlib.sha256(np.ascontiguousarray(out)).hexdigest(),
            }
        )
    )


def main(base, head):
    os.environ.pop(THREADS_ENV, None)  # the default cap
    trees = {"base": base, "head": head}
    runs = {name: [] for name in trees}
    for _ in range(REPEATS):
        for name, tree in trees.items():
            with open("/proc/loadavg") as f:
                load = float(f.read().split()[0])
            done = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--one", tree], capture_output=True, text=True, cwd=tree
            )
            if done.returncode:
                sys.exit(f"{name} run failed ({done.returncode}): {done.stderr[-600:]}")
            runs[name].append(dict(json.loads(done.stdout.strip().splitlines()[-1]), load1_before=load))
    result = {
        "frames": [FRAMES, HEIGHT, WIDTH, 3],
        "cpus_allowed": len(os.sched_getaffinity(0)),
        "cpus_total": os.cpu_count(),
    }
    for name, rows in runs.items():
        seconds = [row["seconds"] for row in rows]
        result[name] = {
            "threads": rows[0]["threads"],
            "min_s": min(seconds),
            "median_s": statistics.median(seconds),
            "runs_s": seconds,
            "load1_before": [row["load1_before"] for row in rows],
        }
    hashes = {row["sha256"] for rows in runs.values() for row in rows}
    result["output_shape"] = runs["head"][0]["shape"]
    result["output_dtype"] = runs["head"][0]["dtype"]
    result["head_equals_base"] = len(hashes) == 1
    result["sha256"] = sorted(hashes)
    result["speedup_min"] = round(result["base"]["min_s"] / result["head"]["min_s"], 2)
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2])
