"""Per-link NoC load from tt-metal NoC event traces (TT_METAL_DEVICE_PROFILER_NOC_EVENTS).
usage: noc_links.py TRACE.json [...] [--top N] [--proc BRISC|NCRISC] [--window lo,hi (fractions of the span)]
Routes each unicast write / read response with dimension-order routing on the 17 x 12 Blackhole torus: NOC_0 +X then
+Y, NOC_1 -Y then -X (reads: the data flows dst -> src on the read's NoC). Flits = ceil(bytes / 64) + 1. Prints the
busiest directed links (flits / cycle over the events' time span), and the busiest ejections."""
import collections, json, sys

X, Y = 17, 12
files = [a for a in sys.argv[1:] if a.endswith(".json")]
opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
top, proc = int(opt("--top", 12)), opt("--proc", None)
lo, hi = map(float, opt("--window", "0,1").split(","))
ev = []
for f in files:
    ev += [e for e in json.load(open(f)) if e.get("type") and "dx" in e]
if proc:
    ev = [e for e in ev if e["proc"] == proc]
if opt("--noc", None):
    ev = [e for e in ev if e["noc"] == "NOC_" + opt("--noc", None)]
if opt("--kind", None):
    ev = [e for e in ev if e["type"] == opt("--kind", None)]
ts = sorted(e["timestamp"] for e in ev)
t0, t1 = ts[0], ts[-1]
if "--complete" in sys.argv:  # (the window every RISC still records: up to the first capped RISC's last event)
    per, last = collections.Counter(), {}
    for e in ev:
        k = (e["sx"], e["sy"], e["proc"])
        per[k] += 1
        last[k] = max(last.get(k, 0), e["timestamp"])
    cap = max(per.values())
    t1 = min(last[k] for k, v in per.items() if v == cap)
    print(f"complete window: {(t1 - t0) / 1350:.0f} us (cap {cap} events a RISC)")
w0, w1 = t0 + lo * (t1 - t0), t0 + hi * (t1 - t0)
ev = [e for e in ev if w0 <= e["timestamp"] <= w1]
span = max(1, w1 - w0)


def path(sx, sy, dx, dy, noc):
    links, x, y = [], sx, sy
    if noc == "NOC_0":
        while x != dx:
            nx = (x + 1) % X
            links.append(((x, y), (nx, y), "E"))
            x = nx
        while y != dy:
            ny = (y + 1) % Y
            links.append(((x, y), (x, ny), "S"))
            y = ny
    else:
        while y != dy:
            ny = (y - 1) % Y
            links.append(((x, y), (x, ny), "N"))
            y = ny
        while x != dx:
            nx = (x - 1) % X
            links.append(((x, y), (nx, y), "W"))
            x = nx
    return links


BIN = int(opt("--bin", 13500))  # (cycles a time bin: 10 us)
binned = collections.Counter()  # (link, noc, bin) -> flits issued in that bin
load, eject, kinds, nbytes = collections.Counter(), collections.Counter(), collections.Counter(), 0
for e in ev:
    t = e["type"]
    fl = (e.get("num_bytes", 0) + 63) // 64 + 1
    if t.startswith("READ"):
        s, d = (e["dx"], e["dy"]), (e["sx"], e["sy"])  # (data from the read's target back to the reader)
    else:
        s, d = (e["sx"], e["sy"]), (e["dx"], e["dy"])
    bn = int((e["timestamp"] - w0) // BIN)
    for l in path(*s, *d, e["noc"]):
        load[(l, e["noc"])] += fl
        binned[(l, e["noc"], bn)] += fl
    eject[(d, e["noc"])] += fl
    kinds[(t, e["noc"], e["proc"])] += 1
    nbytes += e.get("num_bytes", 0)
print(
    f"{len(ev)} events, {nbytes / 1e6:.2f} MB, span {span} cycles ({span / 1350:.1f} us); by kind: {dict(kinds.most_common(8))}"
)
print("busiest links (flits / cycle; 1.0 = a link's full rate):")
for (l, noc), f in load.most_common(top):
    print(f"  {noc} {l[0]}->{l[1]} {l[2]}: {f / span:.3f}")
print("busiest ejections:")
for (d, noc), f in eject.most_common(min(top, 8)):
    print(f"  {noc} into {d}: {f / span:.3f}")
print(f"peak {BIN}-cycle bins (flits issued in the bin / cycles; > 1.0: more offered than a link carries):")
for (l, noc, bn), f in binned.most_common(top):
    print(f"  {noc} {l[0]}->{l[1]} {l[2]} bin {bn} ({bn * BIN / 1350:.0f} us): {f / BIN:.2f}")
hot = collections.Counter()
for (l, noc, bn), f in binned.items():
    if f / BIN > 0.9:
        hot[bn] += 1
print("bins with links offered > 0.9 flits / cycle (count of such links):", sorted(hot.items())[:40])
