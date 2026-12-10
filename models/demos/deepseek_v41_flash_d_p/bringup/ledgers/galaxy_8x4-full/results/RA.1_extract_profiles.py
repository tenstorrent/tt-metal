# profile JSONs (test_profile, rt per-op rows) -> rows [label, section, op, shape, calls, median ms, cores] per position
import collections
import json
import statistics
import sys

wd4 = json.load(open(sys.argv[1]))  # (cores by op + shape from WD.4)
cores = {}
for rs in wd4.values():
    for lab, sec, op, sh, n, ms, c in rs:
        cores[(op, sh)] = max(cores.get((op, sh), 0), c)
by_pos = collections.defaultdict(list)
for f in sys.argv[3:]:
    d = json.load(open(f))
    by_pos[d["chunk"][0]].append(d)
out = {}
for pos, ds in by_pos.items():
    acc = collections.defaultdict(list)
    calls = {}
    for d in ds:
        seen = collections.defaultdict(float)
        for k, rows in d["ops"].items():
            lab, sec = k.split(".", 1)
            for r in rows:
                kk = (lab, sec, r["op"], r["shape"])
                seen[kk] += r["ms"]
                calls[kk] = calls.get(kk, 0) + r["calls"]
        for kk, v in seen.items():
            acc[kk].append(v)
    rows = []
    for kk, v in acc.items():
        v = v + [0.0] * (len(ds) - len(v))
        rows.append([*kk, calls[kk] // len(ds) or 1, statistics.median(v), cores.get((kk[2], kk[3]), 110)])
    out[f"single|dec|{pos}"] = rows
    print(
        pos,
        len(ds),
        "runs; device_ms",
        [round(sum(x for x in d["sections_ms"].values() if isinstance(x, (int, float))), 1) for d in ds],
        "wall",
        [round(d["wall_ms"], 1) for d in ds],
    )
json.dump(out, open(sys.argv[2], "w"))
