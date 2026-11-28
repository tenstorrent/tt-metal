"""Per-chip, per-(zone, RISC) median start / end (us from the chip's earliest kernel start) of the last run."""
import collections, csv, statistics, sys

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
for dev, rs in sorted(by.items()):
    runs = sorted({r["run host ID"] for r in rs if r["zone name"] == "rd_x"}, key=int)
    if not runs:
        continue
    rr = [r for r in rs if r["run host ID"] == runs[-1]]
    ks = sorted(int(r["time[cycles since reset]"]) for r in rr if r["zone name"].endswith("-KERNEL"))
    med = ks[len(ks) // 2]
    ks = [k for k in ks if abs(k - med) < 1350 * 1000]  # drop cores whose clock / run tag is off (> 1 ms)
    t0 = min(ks)
    te = max(ks)
    st = {}
    sp = collections.defaultdict(list)
    for r in rr:
        k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            st[k] = t
        elif r["type"] == "ZONE_END" and k in st:
            s = st.pop(k)
            if s >= t0:
                sp[(r["zone name"], r["RISC processor type"])].append(((s - t0) / freq, (t - t0) / freq))
    print(f"=== chip {dev} span {(te - t0) / freq:.2f}")
    for (z, risc), v in sorted(sp.items(), key=lambda kv: statistics.median(s for s, _ in kv[1])):
        if z.endswith("-FW") or z.endswith("-KERNEL"):
            continue
        print(
            f"  {z:18s} {risc:7s} n={len(v):3d} start med {statistics.median(s for s,_ in v):6.2f} min {min(s for s,_ in v):6.2f}  end med {statistics.median(e for _,e in v):6.2f} max {max(e for _,e in v):6.2f}"
        )
