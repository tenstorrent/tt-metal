# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 rtexp, not for merge). Device time per denoising step and per transformer block of a profiled Wan
# perf-test run (WAN_PERF_STEPS=3 after the pipeline's 2-step warm-up), from the raw per-launch device report
# (cpp_device_perf_report.csv[.gz]: one row per program and device, OP NAME, DEVICE KERNEL DURATION [ns]).
# Structure: every transformer block launches one RingJointSDPA; a step is 2 CFG passes of NB blocks; the 2 warm-up
# steps and the 3 timed steps are split by the warm-up's VAE decode and the timed call's text encoding.
#   step window   from a step's first ring launch to the next step's first ring launch (every op of one step once:
#                 its blocks, the pass pre/post ops and the solver update); timed steps 1 and 2, warm-up step 1
#   block window  from one ring launch to the next inside a pass (the block's ops once, rotated)
# Times are sums of DEVICE KERNEL DURATION per device (kernel time, no host gaps); "max" is the slowest device.
# usage: devperf_steps.py REPORT LABEL [--json OUT]
import csv
import gzip
import json
import statistics
import sys
from collections import defaultdict

args = sys.argv[1:]
out_json = None
if "--json" in args:
    i = args.index("--json")
    out_json = args[i + 1]
    del args[i : i + 2]
path, label = args
opener = gzip.open if path.endswith(".gz") else open
by_dev = defaultdict(list)
with opener(path, "rt") as f:
    for r in csv.DictReader(f):
        ns = (r.get("DEVICE KERNEL DURATION [ns]") or "").strip()
        by_dev[r["DEVICE ID"]].append((int(r["GLOBAL CALL COUNT"]), r["OP NAME"], float(ns) if ns else 0.0))
res = {"label": label, "devices": {}}
op_step = defaultdict(float)
ndev = 0
for dev in sorted(by_dev, key=int):
    L = sorted(by_dev[dev])
    ring = [i for i, x in enumerate(L) if x[1].startswith("RingJoint")]
    R = len(ring)
    if R == 0 or R % 5:
        print(f"DEVPERF {label} device={dev} unexpected ring launches={R}")
        continue
    per_step = R // 5
    nb = per_step // 2
    gaps = [ring[i + 1] - ring[i] for i in range(R - 1)]
    big = max(range(R - 1), key=lambda i: gaps[i])
    if big != 2 * per_step - 1:
        print(f"DEVPERF {label} device={dev} warm-up/timed split at ring {big + 1}, expected {2 * per_step}")
    ops_per_block = statistics.mode(gaps)

    def span(a, b):
        return sum(x[2] for x in L[a:b])

    t0 = 2 * per_step
    steps = {
        "warmup1": span(ring[0], ring[per_step]),
        "timed1": span(ring[t0], ring[t0 + per_step]),
        "timed2": span(ring[t0 + per_step], ring[t0 + 2 * per_step]),
    }
    blocks = [span(ring[i], ring[i + 1]) for i in range(t0, R - 1) if gaps[i] == ops_per_block]
    ring_ns = [L[i][2] for i in ring[t0:]]
    dev_res = {
        "ring_launches": R,
        "blocks_per_pass": nb,
        "ops_per_block": ops_per_block,
        "step_ms": {k: v / 1e6 for k, v in steps.items()},
        "block_ms_median": statistics.median(blocks) / 1e6,
        "block_ms_mean": statistics.mean(blocks) / 1e6,
        "ring_ms_median": statistics.median(ring_ns) / 1e6,
        "total_ms": sum(x[2] for x in L) / 1e6,
        "launches": len(L),
    }
    res["devices"][dev] = dev_res
    ndev += 1
    for x in L[ring[t0] : ring[t0 + 2 * per_step]]:
        op_step[x[1]] += x[2] / 2  # per step (2 timed steps)
    print(
        f"DEVPERF {label} device={dev} launches={len(L)} rings={R} ops/block={ops_per_block} "
        f"step_ms timed1={steps['timed1'] / 1e6:.2f} timed2={steps['timed2'] / 1e6:.2f} "
        f"warmup1={steps['warmup1'] / 1e6:.2f} block_ms median={dev_res['block_ms_median']:.3f} "
        f"ring_ms median={dev_res['ring_ms_median']:.3f} total_ms={dev_res['total_ms']:.1f}"
    )
if ndev:
    d = res["devices"]
    res["step_ms_max"] = max(statistics.mean([v["step_ms"]["timed1"], v["step_ms"]["timed2"]]) for v in d.values())
    res["step_ms_devmean"] = statistics.mean(
        statistics.mean([v["step_ms"]["timed1"], v["step_ms"]["timed2"]]) for v in d.values()
    )
    res["block_ms_max"] = max(v["block_ms_median"] for v in d.values())
    res["block_ms_devmean"] = statistics.mean(v["block_ms_median"] for v in d.values())
    tot = sum(op_step.values())
    res["ops_per_step_ms"] = {k: v / ndev / 1e6 for k, v in sorted(op_step.items(), key=lambda kv: -kv[1])}
    print(
        f"DEVPERF {label} summary step_ms max={res['step_ms_max']:.2f} devmean={res['step_ms_devmean']:.2f} "
        f"block_ms max={res['block_ms_max']:.3f} devmean={res['block_ms_devmean']:.3f}"
    )
    for k, v in res["ops_per_step_ms"].items():
        print(f"DEVPERF_OP {label} {k:<52} ms/step/dev={v:9.3f} share={100 * v * ndev * 1e6 / tot:5.1f}%")
if out_json:
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
