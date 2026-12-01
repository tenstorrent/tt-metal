"""Per-instance timeline of the writer's fills and compute's untilize waits (us since the earliest kernel start).
Prints, over cores: p50/max of each fill instance's start/end/duration, and the 10 slowest cores' timelines."""
import csv, sys, collections, statistics

f = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
with open(f) as fh:
    hdr = fh.readline()
    freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.reader(fh))
ix = {c.strip(): i for i, c in enumerate(rows[0])}
op = {}
inst = collections.defaultdict(list)
t0 = None
kend = {}
for r in rows[1:]:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    z = r[ix["zone name"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    ty = r[ix["type"]].strip()
    if z == "BRISC-KERNEL" and ty == "ZONE_START":
        t0 = t if t0 is None else min(t0, t)
    k = (core, risc, z)
    if ty == "ZONE_START":
        op.setdefault(k, []).append(t)
    elif ty == "ZONE_END" and op.get(k):
        s = op[k].pop()
        inst[(core, risc, z)].append((s, t))
        if z == "TRISC-KERNEL" and risc == "TRISC_0":
            kend[core] = t
us = lambda c: (c - t0) / freq
for z, risc in (("writer_fill_reads", "BRISC"), ("compute_untilize_fill", "TRISC_0")):
    per = collections.defaultdict(list)
    for (core, rr, zz), v in inst.items():
        if zz == z and rr == risc:
            for i, (s, e) in enumerate(sorted(v)):
                per[i].append((us(s), us(e), (e - s) / freq))
    for i in sorted(per):
        st, en, du = zip(*per[i])
        print(
            f"{z:22s} #{i} n={len(st):3d} start p50 {statistics.median(st):6.1f} max {max(st):6.1f} | end p50 {statistics.median(en):6.1f} max {max(en):6.1f} | dur p50 {statistics.median(du):5.1f} max {max(du):5.1f}"
        )
slow = sorted(kend, key=lambda c: -kend[c])[:8]
for c in slow:
    w = sorted(inst[(c, "BRISC", "writer_fill_reads")])
    u = sorted(inst[(c, "TRISC_0", "compute_untilize_fill")])
    print(
        c,
        f"end {us(kend[c]):6.1f}",
        "fills",
        " ".join(f"[{us(s):.1f},{us(e):.1f}]" for s, e in w),
        "| until",
        " ".join(f"[{us(s):.1f},{us(e):.1f}]" for s, e in u),
    )
