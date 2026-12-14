#!/usr/bin/env python3
"""t1843: one compact table from HALF json rows. Usage: halvestab1843.py LABEL=FILE [LABEL=FILE ...] [--stream video]
Prints per block and half the rel L2 in % of each file, in the order given (missing: -)."""
import json, sys

args = [a for a in sys.argv[1:] if "=" in a]
stream = sys.argv[sys.argv.index("--stream") + 1] if "--stream" in sys.argv else "video"
tabs, labels = {}, []
for a in args:
    lab, path = a.split("=", 1)
    labels.append(lab)
    for line in open(path):
        if not line.startswith("HALF "):
            continue
        r = json.loads(line[5:])
        tabs.setdefault((r["block"], r["half"]), {})[lab] = r.get(stream, {}).get("rel_l2")
order = {"input": 0, "attn": 1, "ff": 2}
print("block half " + " ".join(labels) + f"   ({stream}, rel L2 %)")
for (b, h) in sorted(tabs, key=lambda k: (k[0], order.get(k[1], 9))):
    row = tabs[(b, h)]
    print(f"{b:>3} {h:<5} " + " ".join("-" if row.get(l) is None else f"{100 * row[l]:.2f}" for l in labels))
