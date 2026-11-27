"""Down-core BRISC h-chain pieces (NOC_1 writes of >= 4 KB) and what the BRISC issues between them.
usage: h_gaps.py TRACE.json  (only the window every RISC records)"""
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
    if e["proc"] == "BRISC" and e["timestamp"] <= t_end:
        by[(e["sx"], e["sy"])].append(e)
gaps, between, h_bytes, small = [], [], 0, 0
cores = 0
for core, evs in by.items():
    evs.sort(key=lambda e: e["timestamp"])
    hs = [
        i
        for i, e in enumerate(evs)
        if e["type"].startswith("WRITE") and e["noc"] == "NOC_1" and e.get("num_bytes", 0) >= 4096
    ]
    if len(hs) < 10:
        continue
    cores += 1
    for a, b in zip(hs, hs[1:]):
        gaps.append(evs[b]["timestamp"] - evs[a]["timestamp"])
        between.append(b - a - 1)
    h_bytes += sum(evs[i]["num_bytes"] for i in hs)
    small += sum(1 for e in evs if e.get("num_bytes", 0) < 1024)
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]  # noqa: E731
print(
    f"{cores} cores with h pieces, window {(t_end - min(e['timestamp'] for e in d)) / 1350:.0f} us; h bytes {h_bytes / 1e6:.1f} MB, small writes {small}"
)
print(
    f"gap between h pieces (cycles): median {statistics.median(gaps):.0f} p90 {q(gaps, .9):.0f} p99 {q(gaps, .99):.0f} max {max(gaps)}"
)
print(
    f"other writes issued between h pieces: mean {statistics.mean(between):.1f}, p90 {q(between, .9)}, max {max(between)}"
)
big = [g for g, b in zip(gaps, between) if b >= 20]
print(
    f"gaps holding >= 20 other writes: {len(big)} of {len(gaps)}, median {statistics.median(big) if big else 0:.0f} cycles"
)
