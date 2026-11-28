"""Compact table of a bench log: python3 summarize.py runs/<log>.jsonl [more logs...]"""

import json
import sys
from collections import OrderedDict

rows = OrderedDict()
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        rows.setdefault(r["case"], []).append(r)
for case, recs in rows.items():
    print(f"{case}  {recs[0]['shape']}  {recs[0]['plan'][:80]}")
    base = recs[0]["median_ns"]
    for r in recs:
        info = r["info"] or {}
        tag = "" if "gaps" not in info else f"cb={int(info['checker'])} gaps={info['gaps']} b={info['burst']}"
        ns = sorted(r["ns"])
        print(
            f"   {r['variant']:26s} {r['median_ns']:9.0f}  x{r['median_ns'] / base:5.3f}  "
            f"[{ns[0]:.0f}..{ns[-1]:.0f}]  nc={r['ncrisc']:.0f} br={r['brisc']:.0f}  mism={r['mismatch']}  {tag}"
        )
