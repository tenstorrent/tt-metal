#!/usr/bin/env python3
"""ratio1048.py [lr|r4]: per clip of the low-resolution row (or row 4), the fur or feather window's pixel-size band
(bandnoise b1) as flicker / amount and their ratio (flicker per unit of detail), and the whole-frame figures, from the
row's measures.jsonl. Reads only our own files. Run: python -I t1048/ratio1048.py lr"""
import json
import sys

ROW = sys.argv[1] if len(sys.argv) > 1 else "lr"
D = "/home/smarton/fasth3/private/fine-noise/" + {"lr": "lowres-upscale", "r4": "row4-forwards"}[ROW] + "/"
have = {}
for line in open(D + "measures.jsonl"):
    r = json.loads(line)
    have.setdefault(r["key"], {})[r["kind"]] = r
for key in sorted(have):
    if key.endswith("-grain"):
        continue
    h = have[key]
    out = [key.replace("ref:", "ref ")]
    for kind in ("fur", "whole"):
        if kind in h and h[kind].get("band"):
            f, a = h[kind]["band"]["b1"]
            out.append("%s %.2f / %.2f ratio %.2f" % (kind, f, a, f / a))
    print("  ".join(out))
