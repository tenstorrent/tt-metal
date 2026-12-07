#!/usr/bin/env python3
"""task 1424: the table of measure1424.py's rows and of the jobs' render records.
usage: table1424.py <rows.jsonl> [<renders.jsonl> ...]
Fur window BOX=100,330,320,240, MARGIN=16. d = fur detail against the start picture, l = fur luma against it,
fl_own = fur flicker on the window's still pixels, sign and leaves = flicker of those still windows, psnr and pcc
against the S clip of the same token (names ending ~S). Means are over the 4 s clips of seeds 44, 42, 43."""
import json
import re
import sys
from collections import defaultdict

COLS = ("n", "d8", "d24", "d96", "d120", "l8", "l24", "l96", "still_pct", "fl_own", "fl_all", "sign", "leaves", "whole", "psnr", "pcc")  # fmt: skip
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
print("%-30s %-8s " % ("name", "read") + " ".join("%8s" % c for c in COLS))
means = defaultdict(list)
for r in rows:
    print("%-30s %-8s " % (r["name"][:30], r["read"]) + " ".join("%8s" % r.get(c, "-") for c in COLS))
    m = re.fullmatch(r"(\w+)-ex4-4-\w+-s(44|42|43)(~S)?", r["name"])
    if m and r["read"] == "whole":
        means[m.group(1) + (m.group(3) or "")].append(r)
    elif r["name"].startswith("ttc-") and r["read"] == "first107":
        means["ttc first107"].append(r)
for k, rs in means.items():
    cell = lambda c: "%8.4g" % (sum(r[c] for r in rs) / len(rs)) if all(c in r for r in rs) else "%8s" % "-"
    print("%-30s %-8s " % (f"MEAN {k}", f"{len(rs)} clips") + " ".join(cell(c) for c in COLS))
for path in sys.argv[2:]:
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        step = r.get("step_s")
        if isinstance(step, list) and step and all(isinstance(v, (int, float)) for v in step):
            step = "%d steps, sum %.2f, last %.3f" % (len(step), sum(step), step[-1])
        print("RENDER %s job %s noise %s latent %s render_s %s to_denoise_s %s step_s %s sections %s crc32 %s" % (
            r.get("name"), r.get("job"), json.dumps(r.get("noise_sha256")), str(r.get("latent_sha256"))[:16],
            r.get("render_s"), r.get("to_denoise_s"), str(step)[:120], json.dumps(r.get("sections_s"))[:260], r.get("crc32")))  # fmt: skip
