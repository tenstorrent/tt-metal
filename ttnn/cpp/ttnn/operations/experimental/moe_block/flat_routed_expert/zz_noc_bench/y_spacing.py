"""Spacing of the down cores' small hand-off writes (< 1 KB): cycles between consecutive ones on a RISC, within a
burst (gap < 5000), and by write size. usage: y_spacing.py TRACE.json PROC"""
import collections, json, statistics, sys

d = [e for e in json.load(open(sys.argv[1])) if e.get("type") and "dx" in e]
per, last = collections.Counter(), {}
for e in d:
    k = (e["sx"], e["sy"], e["proc"])
    per[k] += 1
    last[k] = max(last.get(k, 0), e["timestamp"])
cap = max(per.values())
t_end = min(last[k] for k, v in per.items() if v == cap)
by = collections.defaultdict(list)
for e in d:
    if (
        e["proc"] == sys.argv[2]
        and e["timestamp"] <= t_end
        and e.get("num_bytes", 99999) < 1024
        and e["type"].startswith("WRITE")
    ):
        by[(e["sx"], e["sy"])].append(e)
sp, sz = [], collections.Counter()
for core, evs in by.items():
    evs.sort(key=lambda e: e["timestamp"])
    for a, b in zip(evs, evs[1:]):
        g = b["timestamp"] - a["timestamp"]
        if g < 5000:
            sp.append(g)
    for e in evs:
        sz[e["num_bytes"]] += 1
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]  # noqa: E731
print(
    f"{len(by)} cores, sizes {dict(sz.most_common(4))}; spacing in bursts (cycles): median {statistics.median(sp):.0f} "
    f"p10 {q(sp, .1)} p90 {q(sp, .9)} p99 {q(sp, .99)}"
)
