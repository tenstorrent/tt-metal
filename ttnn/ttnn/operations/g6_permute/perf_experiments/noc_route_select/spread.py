"""Per-program kernel ns and per-core finish spread from a profiler report dir.
Usage: python3 spread.py <report_dir> <variant names in run order...>
Finish = end of the core's last *-KERNEL zone (BRISC writer = core finish; NCRISC reader end = reads landed),
in cycles from the program's first kernel start. Columns grouped by physical x (left x<9 / right x>9)."""
import csv
import glob
import statistics
import sys
from collections import defaultdict

d = sys.argv[1]
names = sys.argv[2:]
ops = list(csv.DictReader(open(glob.glob(f"{d}/ops_perf_results_*.csv")[0])))
ns = {
    int(r["GLOBAL CALL COUNT"]): int(r["DEVICE KERNEL DURATION [ns]"])
    for r in ops
    if "Generic" in r.get("OP CODE", "Generic")
}
start = defaultdict(lambda: float("inf"))
end = defaultdict(dict)  # (run, risc) -> {core: t}
with open(f"{d}/profile_log_device.csv") as f:
    next(f)
    for row in csv.DictReader(f, skipinitialspace=True):
        z = row["zone name"]
        if not z.endswith("-KERNEL"):
            continue
        run = int(row["run host ID"])
        t = int(row["time[cycles since reset]"])
        core = (int(row["core_x"]), int(row["core_y"]))
        if row["type"] == "ZONE_START":
            start[run] = min(start[run], t)
        else:
            end[(run, row["RISC processor type"])][core] = t
runs = sorted(ns)
for i, run in enumerate(runs):
    name = names[i] if i < len(names) else str(run)
    out = []
    for risc, tag in (("NCRISC", "rd"), ("BRISC", "wr")):
        e = end[(run, risc)]
        left = [t - start[run] for c, t in e.items() if c[0] < 9]
        right = [t - start[run] for c, t in e.items() if c[0] > 9]
        out.append(
            f"{tag}: L med {statistics.median(left)/1e3:.1f}k max {max(left)/1e3:.1f}k | "
            f"R med {statistics.median(right)/1e3:.1f}k max {max(right)/1e3:.1f}k"
        )
    print(f"{name:10s} {ns[run]:7d} ns  " + "  ".join(out))
