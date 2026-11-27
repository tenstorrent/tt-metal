"""Per-round A timeline of an R1b rotating-injector run from profile_log_device.csv (last op).
usage: rounds.py <profile_log_device.csv>
Per round r: injector core, its wr_a_barrier start, wr_a_send [start, end], the last receiver's ack (wr_a_wait start,
max over cores), the last landing (max over cores of wr_a_wait end / the injector's send end), and per-core op end."""
import collections
import csv
import statistics
import sys

path = sys.argv[1]
rows = []
with open(path) as f:
    f.readline()
    for r in csv.DictReader(f, skipinitialspace=True):
        rows.append(r)
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
rows.sort(key=lambda r: int(r["time[cycles since reset]"]))
ev = collections.defaultdict(list)  # (core, zone) -> [[start, end], ...]
kend = collections.defaultdict(float)
for r in rows:
    c = (int(r["core_x"]), int(r["core_y"]))
    t = (int(r["time[cycles since reset]"]) - t0) / 1350.0
    z = r["zone name"]
    if z.endswith("-KERNEL"):
        if r["type"] == "ZONE_END":
            kend[c] = max(kend[c], t)
        continue
    if z not in ("wr_a_send", "wr_a_recv1", "wr_a_wait", "wr_a_barrier", "wr_a_issue"):
        continue
    if r["RISC processor type"] != "BRISC":
        continue
    if r["type"] == "ZONE_START":
        ev[(c, z)].append([t, None])
    else:
        ev[(c, z)][-1][1] = t
cores = sorted({k[0] for k in ev})
# round order per core: merge send / recv1 zones by start time
per_core = {}
for c in cores:
    seq = [("S", s, e) for s, e in ev.get((c, "wr_a_send"), [])] + [
        ("R", s, e) for s, e in ev.get((c, "wr_a_recv1"), [])
    ]
    seq.sort(key=lambda x: x[1])
    per_core[c] = seq
nr = max(len(v) for v in per_core.values())
for r in range(nr):
    inj, send, bar, acks, lands = None, None, None, [], []
    for c in cores:
        seq = per_core[c]
        if r >= len(seq):
            continue
        kind, s, e = seq[r]
        if kind == "S":
            inj, send = c, (s, e)
            sends = ev[(c, "wr_a_send")]
            k = [i for i, v in enumerate(sends) if v[0] == s][0]
            bars = ev.get((c, "wr_a_barrier"), [])
            bar = bars[k] if k < len(bars) else None
            lands.append(e)
        else:
            waits = [w for w in ev.get((c, "wr_a_wait"), []) if s <= w[0] <= e]
            if waits:
                acks.append(waits[0][0])
                lands.append(waits[0][1])
    print(
        f"round {r}: inj {inj} barrier {bar[0]:.1f}-{bar[1]:.1f} send {send[0]:.1f}-{send[1]:.1f} ({send[1]-send[0]:.2f})"
        f" last-ack {max(acks):.1f} land med {statistics.median(lands):.1f} max {max(lands):.1f}"
        if send and bar
        else f"round {r}: inj {inj} send {send} land max {max(lands) if lands else None}"
    )
ends = sorted(kend.values())
print(
    f"op end per core: min {ends[0]:.1f} med {ends[len(ends)//2]:.1f} p90 {ends[int(len(ends)*0.9)]:.1f} max {ends[-1]:.1f}"
)
