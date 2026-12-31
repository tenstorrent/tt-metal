# Device-profiler probe: why does DEVICE KERNEL DURATION come out at ~1.59e12 ns on this card?
# Runs ttnn.logical_not (bfloat16) on one sharded and one interleaved shape, 3 profiled calls each, and prints
#   1. every program analysis (start, end, duration) of the last call of each shape;
#   2. from the raw device log (read after the device closes), per program: how far apart the "-KERNEL" zone
#      starts, and the ends, of its cores and RISCs are; where they are more than 1,000,000 cycles apart, the
#      cores and RISCs away from the median.
# Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 and
# TT_METAL_PROFILER_DIR set; TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES must be unset (the raw log is needed).
#   pdiag.py <out.txt>
import csv
import glob
import os
import statistics
import sys

import torch
import ttnn

out_path = sys.argv[1]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def raw_log():
    root = os.environ.get("TT_METAL_PROFILER_DIR", "")
    hits = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f == "profile_log_device.csv"]
    return max(hits, key=os.path.getmtime) if hits else None


def kernel_marks(path):
    """Per run host ID and per "ZONE_START"/"ZONE_END": the first start / last end of the -KERNEL zone of each
    (core_x, core_y, risc), from the raw log."""
    with open(path) as f:
        header = f.readline().strip()
        rows = list(csv.reader(f, skipinitialspace=True))
    cols = [c.strip() for c in rows[0]]
    rows = rows[1:]
    ix = {c: cols.index(c) for c in ("core_x", "core_y", "RISC processor type", "time[cycles since reset]", "run host ID", "zone name", "type")}
    per_run = {}
    for r in rows:
        kind = r[ix["type"]].strip() if len(r) == len(cols) else ""
        if kind not in ("ZONE_START", "ZONE_END") or not r[ix["zone name"]].strip().endswith("-KERNEL"):
            continue
        marks = per_run.setdefault(int(r[ix["run host ID"]]), {"ZONE_START": {}, "ZONE_END": {}})[kind]
        key = (int(r[ix["core_x"]]), int(r[ix["core_y"]]), r[ix["RISC processor type"]].strip())
        t = int(r[ix["time[cycles since reset]"]])
        marks[key] = (min if kind == "ZONE_START" else max)(t, marks.get(key, t))
    return header, per_run


def raw_report():
    path = raw_log()
    say("## raw device log")
    if not path:
        say("not found under TT_METAL_PROFILER_DIR (is TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES set?)")
        return
    header, per_run = kernel_marks(path)
    say(f"file: {path}")
    say(f"header: {header}")
    say(f"programs (run host IDs) with -KERNEL zones: {len(per_run)}")
    bad = 0
    for run_id in sorted(per_run):
        for kind in ("ZONE_START", "ZONE_END"):
            marks = per_run[run_id][kind]
            if not marks:
                say(f"run {run_id} {kind}: none")
                continue
            lo, hi = min(marks.values()), max(marks.values())
            risc_count = {}
            for (_, _, risc) in marks:
                risc_count[risc] = risc_count.get(risc, 0) + 1
            say(f"run {run_id} {kind}: {len(marks)} (core, RISC) {risc_count}; first {lo}, last {hi}, spread {hi - lo} cycles")
            if hi - lo <= 1_000_000:
                continue
            bad += 1
            if bad > 4:
                continue
            med = statistics.median(marks.values())
            far = sorted((k, v) for k, v in marks.items() if abs(v - med) > 1_000_000)
            say(f"  {len(far)} more than 1,000,000 cycles from the median {med:.0f}:")
            for (x, y, risc), v in far[:40]:
                say(f"    core ({x},{y}) {risc}: {v} ({v - med:+.0f} cycles)")
    say(f"start or end sets with a spread above 1,000,000 cycles: {bad}")


def probe(device, name, tin):
    for _ in range(2):
        ttnn.logical_not(tin).deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    for _ in range(3):
        ttnn.logical_not(tin).deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    progs = [p for ps in data.values() for p in ps]
    say(f"## {name}: {len(progs)} programs read")
    if progs:
        res = progs[-1].program_analyses_results
        say(f"{'analysis':48} {'start':>22} {'end':>22} {'duration':>22}")
        for k in sorted(res):
            r = res[k]
            say(f"{k:48} {r.start_timestamp:>22} {r.end_timestamp:>22} {r.duration:>22}")
    say()


device = ttnn.open_device(device_id=0)
try:
    g = torch.Generator().manual_seed(7)
    shape = (1, 1, 512, 512)
    mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=2, x=8), ttnn.ShardStrategy.HEIGHT, ttnn.ShardOrientation.ROW_MAJOR)
    tin = ttnn.from_torch(torch.randn(shape, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    probe(device, "sharded 1x1x512x512 height 16", tin)
    tin.deallocate()
    shape = (1, 1, 320, 384)
    tin = ttnn.from_torch(torch.randn(shape, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    probe(device, "interleaved 1x1x320x384 l1", tin)
    tin.deallocate()
finally:
    ttnn.close_device(device)
raw_report()
open(out_path, "w").write("\n".join(lines) + "\n")
