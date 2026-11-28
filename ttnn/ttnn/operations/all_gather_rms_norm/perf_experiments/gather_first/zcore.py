"""Per-core start/end (us from chip start) of selected zones in the last run (gather_first experiment helper)."""
import collections, csv, sys

path, zones = sys.argv[1], set(sys.argv[2].split(","))
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
for dev, rs in sorted(by.items()):
    runs = sorted({r["run host ID"] for r in rs if r["zone name"] == "rd_x"}, key=int)
    rr = [r for r in rs if r["run host ID"] == runs[-1]]
    ks = sorted(int(r["time[cycles since reset]"]) for r in rr if r["zone name"].endswith("-KERNEL"))
    med = ks[len(ks) // 2]
    t0 = min(k for k in ks if abs(k - med) < 1350 * 1000)
    st = {}
    out = []
    for r in rr:
        k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            st[k] = t
        elif r["type"] == "ZONE_END" and k in st and k[3] in zones:
            out.append((k[3], k[0], k[1], (st.pop(k) - t0) / freq, (t - t0) / freq))
    print(f"=== chip {dev}")
    for z, x, y, s, e in sorted(out):
        print(f"  {z:14s} ({x},{y}) {s:6.2f} -> {e:6.2f}")
