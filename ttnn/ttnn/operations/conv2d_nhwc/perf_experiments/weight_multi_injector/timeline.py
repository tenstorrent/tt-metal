"""Per-zone start/end (us, relative to the earliest kernel start) for selected cores of the last profile."""
import csv, glob, sys, collections

f = sorted(glob.glob("/tmp/wmi_prof/reports/*/profile_log_device.csv"))[-1]
rows = list(csv.reader(open(f)))
hdr = [h.strip() for h in rows[1]]
ix = {h: i for i, h in enumerate(hdr)}
freq = 1350.0
st = {}
ev = collections.defaultdict(list)
for r in rows[2:]:
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    name = r[ix["zone name"]].strip()
    typ = r[ix["type"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    k = (core, risc, name)
    if typ == "ZONE_START":
        st[k] = t
    elif typ == "ZONE_END" and k in st:
        ev[core].append((st.pop(k), t, risc, name))
t0 = min(a for v in ev.values() for a, _, _, _ in v)
want = sys.argv[1].split(",") if len(sys.argv) > 1 else None
ends = {c: max(b for _, b, _, _ in v) for c, v in ev.items()}
cores = sorted(ev, key=lambda c: ends[c])
sel = cores[:2] + cores[len(cores) // 2 : len(cores) // 2 + 1] + cores[-2:]
inj = [c for c in ev if any(n == "wmi_send" for _, _, _, n in ev[c])] + [c for c in ev if c == (1, 2)]
for c in list(dict.fromkeys(inj[:4] + sel)):
    print("core", c, "end %.2f" % ((ends[c] - t0) / freq), "INJ" if c in inj else "")
    for a, b, risc, name in sorted(ev[c]):
        if want and name not in want:
            continue
        print(f"   {risc:7s} {name:24s} {(a - t0) / freq:7.2f} -> {(b - t0) / freq:7.2f}  ({(b - a) / freq:6.2f})")
