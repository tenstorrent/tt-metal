# Kernel time per program from the raw device-profiler log, measured inside each core timer group.
#
# DEVICE KERNEL DURATION is the first "-KERNEL" zone start to the last zone end over every core and RISC of a
# program. That is only right when every core's timer counts from the same zero. On the Blackhole p150b used
# for these runs, one column of cores counts from another zero (about 4.3e11 cycles away, a different amount
# each time the device opens), so that span measures the gap between the timers, not the kernel.
#
# durations() groups a program's cores by timer: sorted by their first kernel start, a gap of more than
# GAP_CYCLES starts a new group. The kernel time is the longest first-start-to-last-end span of any group,
# converted with the log's CHIP_FREQ. With one group (every Wormhole run so far) it equals DEVICE KERNEL
# DURATION. Either way both sides of an A/B are measured the same way on the same card.
#
# Needs TT_METAL_PROFILER_DIR set and TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES unset. The raw log is read after
# each ReadDeviceProfiler and then deleted, so it never holds more than one read.
import atexit
import csv
import json
import os
import sys
import time

GAP_CYCLES = 1_000_000
SANE_NS = 1e9  # a kernel time above this is a broken measurement; stop instead of recording it

class KspanError(BaseException):
    """A measurement problem. Not an Exception, so a script's `except Exception` (rejected cases) can't hide it."""


def _check(cond, msg):
    if not cond:
        raise KspanError(msg)


_stats = {"programs": 0, "programs_with_more_than_one_timer_group": 0, "max_groups": 1,
          "gap_cycles_min": None, "gap_cycles_max": None, "max_abs_diff_ns_vs_analysis_one_group": 0.0}


def _log_path():
    root = os.environ.get("TT_METAL_PROFILER_DIR")
    _check(root, "kspan: TT_METAL_PROFILER_DIR is not set")
    path = os.path.join(root, ".logs", "profile_log_device.csv")
    if os.path.exists(path):
        return path
    hits = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f == "profile_log_device.csv"]
    return hits[0] if hits else path


def _read(path):
    """Returns (chip MHz, {run host ID: {(x, y, risc): [first kernel start, last kernel end]}})."""
    with open(path) as f:
        header = f.readline()
        _check(header.startswith("ARCH:"), f"kspan: unexpected first line in {path}: {header[:80]!r}")
        mhz = float(header.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        cols = [c.strip() for c in f.readline().split(",")]
        ix = {c: cols.index(c) for c in ("core_x", "core_y", "RISC processor type", "time[cycles since reset]",
                                         "run host ID", "zone name", "type")}
        per_run = {}
        for r in csv.reader(f):
            if len(r) < len(cols):
                continue
            zone, kind = r[ix["zone name"]].strip(), r[ix["type"]].strip()
            if not zone.endswith("-KERNEL") or kind not in ("ZONE_START", "ZONE_END"):
                continue
            key = (int(r[ix["core_x"]]), int(r[ix["core_y"]]), r[ix["RISC processor type"]].strip())
            t = int(r[ix["time[cycles since reset]"]])
            m = per_run.setdefault(int(r[ix["run host ID"]]), {}).setdefault(key, [None, None])
            if kind == "ZONE_START":
                m[0] = t if m[0] is None else min(m[0], t)
            else:
                m[1] = t if m[1] is None else max(m[1], t)
    return mhz, per_run


def _span_cycles(marks):
    """Longest first-start-to-last-end span over the timer groups; also the number of groups and their gaps."""
    pts = sorted((s, e if e is not None else s) for s, e in marks.values() if s is not None)
    _check(pts, "kspan: no -KERNEL zone start")
    groups, gaps = [[pts[0]]], []
    for prev, cur in zip(pts, pts[1:]):
        if cur[0] - prev[0] > GAP_CYCLES:
            gaps.append(cur[0] - prev[0])
            groups.append([])
        groups[-1].append(cur)
    span = max(max(e for _, e in g) - min(s for s, _ in g) for g in groups)
    return span, len(groups), gaps


def durations(data, key):
    """Kernel time in ns of every program in `data` (ttnn.get_latest_programs_perf_data()) that has `key`."""
    progs = [p for ps in data.values() for p in ps if key in p.program_analyses_results]
    path = _log_path()
    for _ in range(100):  # the dump is written before ReadDeviceProfiler returns; wait briefly all the same
        if os.path.exists(path):
            break
        time.sleep(0.05)
    _check(os.path.exists(path), f"kspan: no raw device log at {path} (is TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES set?)")
    mhz, per_run = _read(path)
    os.remove(path)
    out = []
    for p in progs:
        rid = p.program_execution_uid.runtime_id
        marks = per_run.get(rid)
        _check(marks, f"kspan: runtime id {rid} has no -KERNEL zones in the raw log (ids there: {sorted(per_run)[:8]})")
        cycles, ngroups, gaps = _span_cycles(marks)
        ns = cycles * 1000.0 / mhz
        _check(0 < ns < SANE_NS, f"kspan: runtime id {rid}: kernel time {ns:.0f} ns is not plausible")
        _stats["programs"] += 1
        if ngroups > 1:
            _stats["programs_with_more_than_one_timer_group"] += 1
            _stats["max_groups"] = max(_stats["max_groups"], ngroups)
            for g in gaps:
                _stats["gap_cycles_min"] = g if _stats["gap_cycles_min"] is None else min(_stats["gap_cycles_min"], g)
                _stats["gap_cycles_max"] = g if _stats["gap_cycles_max"] is None else max(_stats["gap_cycles_max"], g)
        else:
            diff = abs(ns - p.program_analyses_results[key].duration)
            _stats["max_abs_diff_ns_vs_analysis_one_group"] = max(_stats["max_abs_diff_ns_vs_analysis_one_group"], diff)
        out.append(ns)
    return out


@atexit.register
def _report():
    if not _stats["programs"]:
        return
    print(f"kspan: {json.dumps(_stats)}", flush=True)
    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        with open(sys.argv[1][:-5] + ".kspan.json", "w") as f:
            json.dump(_stats, f, indent=1)
