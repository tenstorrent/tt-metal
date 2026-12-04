"""percore.py <device.csv> <log> <case> : per core median (launches 2..N) of kernel start / end (ns after the launch's
first FW start), as grids; plus the summary of the launch span."""
import csv, sys, re, statistics as st, collections

dev, log, case = sys.argv[1], sys.argv[2], sys.argv[3]
m = re.search(
    rf"^BENCH_LAUNCHES case={case} call=1 launches=(\d+) keep=\S+ programs_per_launch=(\d+) first_op=(\d+) last_op=(\d+)",
    open(log, errors="replace").read(),
    re.M,
)
first, last = int(m.group(3)), int(m.group(4))
want = {i << 10 for i in range(first + 1, last + 1)}
lines = open(dev).read().splitlines()
rows = list(csv.reader(lines[1:]))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
starts = {}
ev = collections.defaultdict(list)
for r in rows[1:]:
    run = int(r[ix["run host ID"]])
    if run not in want:
        continue
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    z = r[ix["zone name"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    k = (core, risc, z, run)
    if r[ix["type"]].strip() == "ZONE_START":
        starts[k] = t
    elif k in starts:
        ev[run].append((risc, z, core, starts.pop(k), t))
ks = collections.defaultdict(list)
ke = collections.defaultdict(list)
spans = []
for run, es in ev.items():
    t0 = min(e[3] for e in es if e[1].endswith("-FW"))
    kz = [e for e in es if e[1].endswith("-KERNEL") and e[0] == "NCRISC"]
    if not kz:
        continue
    spans.append((max(e[4] for e in kz) - min(e[3] for e in kz)) / 1.35)
    for risc, z, core, a, b in kz:
        ks[core].append((a - t0) / 1.35)
        ke[core].append((b - t0) / 1.35)
print(
    f"case {case} launches {len(spans)} kernel span median {st.median(spans):.0f} ns (first kernel start -> last kernel end)"
)
for name, d in (("kernel start", ks), ("kernel end", ke)):
    xs = sorted({c[0] for c in d})
    ys = sorted({c[1] for c in d})
    print(f"{name} (ns)  y\\x " + " ".join(f"{x:5d}" for x in xs))
    for y in ys:
        print(f"{y:22d} " + " ".join(f"{st.median(d[(x, y)]):5.0f}" if (x, y) in d else "    -" for x in xs))
    allv = [st.median(v) for v in d.values()]
    print(f"   min {min(allv):.0f} med {st.median(allv):.0f} max {max(allv):.0f}")
