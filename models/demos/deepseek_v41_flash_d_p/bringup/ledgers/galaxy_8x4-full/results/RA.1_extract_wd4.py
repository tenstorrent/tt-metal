import collections
import gzip
import json
import statistics
import sys

sys.path.insert(0, ".")
from models.demos.deepseek_v41_flash_d_p.tests.perf import wd1_tables as T

d = json.load(gzip.open(sys.argv[1]))
out = {}
for key, cell in d.items():
    if key == "meta":
        continue
    runs = []
    for prof in cell["prof"]:
        per = T._rt_chip(prof)
        slow = max(per, key=lambda c: sum(en - st for st, en, *_ in per[c]))
        by_id = {}
        for st, en, rid, cores in per[slow]:
            by_id.setdefault(rid, []).append((st, en, cores))
        allc = collections.defaultdict(int)
        for rid, dv, cores, *_ in prof["recs"]:
            allc[rid] = max(allc[rid], cores)
        labs = T.call_layers(prof)
        agg = collections.defaultdict(lambda: [0, 0.0, 0])
        for lab, (op, shape, k, layer, ids, host_us) in zip(labs, prof["calls"]):
            a, b = ids
            ms = sum(en - st for i in range(a, b) for st, en, _ in by_id.get(i, ())) / 1e6
            cores = max([allc.get(i, 0) for i in range(a, b)] or [0])
            kk = ((f"L{layer}" if layer is not None else lab), T._phase(k), op, shape)
            g = agg[kk]
            g[0] += 1
            g[1] += ms
            g[2] = max(g[2], cores)
        runs.append(agg)
    keys = set().union(*runs)
    rows = []
    for kk in keys:
        ms = [r[kk][1] if kk in r else 0 for r in runs]
        rows.append(
            [*kk, runs[0][kk][0] if kk in runs[0] else 0, statistics.median(ms), max(r[kk][2] for r in runs if kk in r)]
        )
    out[key] = rows
json.dump(out, open(sys.argv[2], "w"))
