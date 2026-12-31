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
#
# The profiler writes the log's two header lines only when it creates the file; a dump that finds the file appends
# rows. Its writes are not checked, so a dump that fails (a full disk: ENOSPC) leaves an empty or cut file, and the
# next dump appends rows to it with no header ("unexpected first line", seen once on a WH run while the disk was
# full). _read() therefore takes the log only when it is whole: the header and column lines, no cut row, a final
# newline, and the same size before and after the read. It re-reads a log that isn't, for up to READ_RETRY_S (a log
# still being written), then raises: a log that stays malformed has lost rows, and its kernel times can't be trusted.
import atexit
import csv
import json
import os
import shutil
import sys
import time

GAP_CYCLES = 1_000_000
SANE_NS = 1e9  # a kernel time above this is a broken measurement; stop instead of recording it
READ_RETRY_S = 5.0  # how long a malformed raw log gets to become whole before kspan gives up on it
COLUMNS = ("core_x", "core_y", "RISC processor type", "time[cycles since reset]", "run host ID", "zone name", "type")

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


class _NotWhole(Exception):
    """The raw log is not whole (yet): _read() retries, then raises KspanError with this message."""


def _parse(path):
    """One read of the raw log; raises _NotWhole unless the log is whole. Same return value as _read()."""
    size = os.path.getsize(path)
    with open(path, newline="") as f:
        text = f.read()
    if not text:
        raise _NotWhole("the log is empty")
    lines = text.split("\n")
    header = lines[0]
    if not header.startswith("ARCH:") or "CHIP_FREQ[MHz]:" not in header:
        raise _NotWhole(f"unexpected first line {header[:80]!r} (no ARCH / CHIP_FREQ header)")
    try:
        mhz = float(header.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    except ValueError:
        raise _NotWhole(f"unreadable CHIP_FREQ in the first line {header[:80]!r}") from None
    if not mhz > 0:
        raise _NotWhole(f"CHIP_FREQ {mhz} MHz in the first line {header[:80]!r}")
    if not text.endswith("\n"):
        raise _NotWhole(f"the last line is cut: {lines[-1][:80]!r}")
    if len(lines) < 3:
        raise _NotWhole("no column line after the header")
    cols = [c.strip() for c in lines[1].split(",")]
    missing = [c for c in COLUMNS if c not in cols]
    if missing:
        raise _NotWhole(f"the column line lacks {missing}: {lines[1][:80]!r}")
    ix = {c: cols.index(c) for c in COLUMNS}
    per_run = {}
    for n, r in enumerate(csv.reader(lines[2:-1]), start=3):
        if not r:
            continue
        if len(r) < len(cols):  # every row has all the columns; fewer is a row a failed write cut short
            raise _NotWhole(f"line {n} has {len(r)} of {len(cols)} fields: {','.join(r)[:80]!r}")
        zone, kind = r[ix["zone name"]].strip(), r[ix["type"]].strip()
        if not zone.endswith("-KERNEL") or kind not in ("ZONE_START", "ZONE_END"):
            continue
        try:
            key = (int(r[ix["core_x"]]), int(r[ix["core_y"]]), r[ix["RISC processor type"]].strip())
            t = int(r[ix["time[cycles since reset]"]])
            rid = int(r[ix["run host ID"]])
        except ValueError:
            raise _NotWhole(f"line {n} has a field that is not a number: {','.join(r)[:80]!r}") from None
        m = per_run.setdefault(rid, {}).setdefault(key, [None, None])
        if kind == "ZONE_START":
            m[0] = t if m[0] is None else min(m[0], t)
        else:
            m[1] = t if m[1] is None else max(m[1], t)
    if os.path.getsize(path) != size:
        raise _NotWhole("the log changed size while it was read")
    return mhz, per_run


def _read(path):
    """Returns (chip MHz, {run host ID: {(x, y, risc): [first kernel start, last kernel end]}}).

    Re-reads a log that is not whole for up to READ_RETRY_S, then raises KspanError."""
    deadline = time.monotonic() + READ_RETRY_S
    tries = 0
    while True:
        tries += 1
        try:
            return _parse(path)
        except _NotWhole as e:
            if time.monotonic() >= deadline:
                free = shutil.disk_usage(os.path.dirname(path) or ".").free / 2**30
                raise KspanError(f"kspan: malformed raw device log {path}: {e}; still so after {tries} reads in "
                                 f"{READ_RETRY_S:.0f} s ({free:.1f} GB free there; a full disk makes the profiler "
                                 "lose writes)") from None
            time.sleep(0.2)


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
