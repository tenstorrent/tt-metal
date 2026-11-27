"""Per-core analysis of the conv program in a device profile log.

usage: percore.py <profile_log_device.csv> [summary|detail|grid] [zone ...]
  summary: span of the conv program + per-RISC KERNEL end p50/max across cores
  detail : + slowest/fastest cores with per-zone totals (us), per-x / per-y mean end
  grid   : + a (y rows x x cols) map of the core end time (us) and of each named zone's total
The conv program = the run host ID with the longest BRISC-KERNEL span (other programs in the session:
input conversion, readback). Times are relative to the earliest kernel start of that program.
"""
import collections
import csv
import statistics
import sys

path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "summary"
extra_zones = sys.argv[3:]
f = open(path)
first = f.readline()
freq = 1350.0
if "CHIP_FREQ" in first:
    freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rd = csv.reader(f)
hdr = [h.strip() for h in next(rd)]
ix = {h: i for i, h in enumerate(hdr)}
by_run = collections.defaultdict(list)
for r in rd:
    by_run[r[ix["run host ID"]].strip()].append(r)


def span(rows):
    ts = [int(r[ix["time[cycles since reset]"]]) for r in rows if r[ix["zone name"]].strip().endswith("-KERNEL")]
    return (max(ts) - min(ts)) if ts else 0


run = max(by_run, key=lambda k: span(by_run[k]))
rows = by_run[run]
starts = collections.defaultdict(list)
tot = collections.defaultdict(lambda: collections.defaultdict(float))
first_start = {}
end = collections.defaultdict(dict)  # core -> risc -> kernel end
t0 = None
evs = []
for r in rows:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    name = r[ix["zone name"]].strip()
    typ = r[ix["type"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    evs.append((t, core, risc, name, typ))
evs.sort()
t0 = min(t for t, c, risc, n, typ in evs if n.endswith("-KERNEL"))
for t, core, risc, name, typ in evs:
    key = (core, risc, name)
    if typ == "ZONE_START":
        starts[key].append(t)
        first_start.setdefault(key, t)
    elif typ == "ZONE_END" and starts.get(key):
        s = starts[key].pop()
        tot[(risc, name)][core] += (t - s) / freq
        if name.endswith("-KERNEL"):
            end[core][risc] = (t - t0) / freq
cores = sorted(end)
core_end = {c: max(end[c].values()) for c in cores}
allend = sorted(core_end.values())
print(f"run {run} cores {len(cores)} span_us {max(allend):.1f}")
for risc in ("BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2"):
    v = sorted(end[c][risc] for c in cores if risc in end[c])
    if v:
        print(f"  {risc:8s} end p50 {statistics.median(v):7.1f} max {v[-1]:7.1f} min {v[0]:7.1f}")
print(
    f"  core_end p50 {statistics.median(allend):.1f} max {allend[-1]:.1f} ratio {allend[-1]/statistics.median(allend):.3f}"
)
if mode == "summary":
    sys.exit(0)
if mode == "timeline":  # extra args: x,y core list
    for spec in extra_zones:
        c = tuple(int(v) for v in spec.split(","))
        st = collections.defaultdict(list)
        out = collections.defaultdict(list)
        for t, core, risc, name, typ in evs:
            if core != c:
                continue
            if typ == "ZONE_START":
                st[(risc, name)].append(t)
            elif typ == "ZONE_END" and st[(risc, name)]:
                s0 = st[(risc, name)].pop()
                out[(risc, name)].append(f"@{(s0-t0)/freq:.1f}+{(t-s0)/freq:.1f}")
        print(f"core {c} end {core_end[c]:.1f}")
        for (risc, name), v in sorted(out.items()):
            if name.endswith("-FW") or risc in ("TRISC_0", "TRISC_2"):
                continue
            print(f"   {risc:7s} {name:22s} {' '.join(v)}")
    sys.exit(0)

zones = sorted(k for k in tot if not k[1].endswith("-FW"))
order = sorted(cores, key=lambda c: core_end[c])
print("zone totals per core (us): max / p50 / min")
for k in zones:
    v = sorted(tot[k].values())
    print(f"  {k[0]:8s} {k[1]:26s} n={len(v):4d} max {v[-1]:7.1f} p50 {statistics.median(v):7.1f} min {v[0]:7.1f}")
show = order[-8:] + [order[len(order) // 2], order[0]]
names = [k for k in zones if not k[1].endswith("-KERNEL")]
print("cores (slowest 8, median, fastest): end | zone totals")
for c in show:
    parts = " ".join(f"{k[1]}={tot[k].get(c, 0):.1f}" for k in names)
    print(f"  {c} end {core_end[c]:6.1f} | {parts}")
for axis, nm in ((0, "x"), (1, "y")):
    g = collections.defaultdict(list)
    for c in cores:
        g[c[axis]].append(core_end[c])
    print(f"mean end by {nm}: " + " ".join(f"{k}:{statistics.mean(v):.1f}" for k, v in sorted(g.items())))
if mode != "grid":
    sys.exit(0)
xs = sorted({c[0] for c in cores})
ys = sorted({c[1] for c in cores})


def grid(title, val):
    print(title)
    print("     " + "".join(f"{x:>6d}" for x in xs))
    for y in ys:
        print(f"  {y:2d} " + "".join(f"{val[(x, y)]:6.1f}" if (x, y) in val else "     ." for x in xs))


grid("core end (us)", core_end)
for z in extra_zones:
    for k in zones:
        if k[1] == z:
            grid(f"{k[0]} {z} total (us)", tot[k])
