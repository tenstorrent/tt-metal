"""slowcore.py profile_log_device.csv [k]: timeline (start/end us) of the k slowest cores (by last zone end)."""
import csv, sys, collections

f = open(sys.argv[1])
f.readline()
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
ev = collections.defaultdict(list)
st = {}
t0 = None
for r in rows[1:]:
    c = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    n = r[ix["zone name"]].strip()
    ty = r[ix["type"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    if "FW" in n or risc in ("TRISC_1", "TRISC_2"):
        continue
    t0 = t if t0 is None else min(t0, t)
    if ty == "ZONE_START":
        st.setdefault((c, risc, n), []).append(t)
    elif st.get((c, risc, n)):
        ev[c].append((st[(c, risc, n)].pop(), t, risc, n))
if max(t for c in ev for (_, t, _, _) in ev[c]) - t0 > 1e9:
    pass
end = {c: max(e for (_, e, _, n) in v if not n.endswith("KERNEL") or True) for c, v in ev.items()}
for c in sorted(end, key=end.get)[-k:] + sorted(end, key=end.get)[:1]:
    print("core", c, "end", round((end[c] - t0) / 1350, 1))
    for s, e, risc, n in sorted(ev[c]):
        if (e - t0) / 1350 > 1e5 or n.endswith("KERNEL"):
            continue
        print(f"   {risc:8s} {n:24s} {(s-t0)/1350:7.1f} -> {(e-t0)/1350:7.1f}")
