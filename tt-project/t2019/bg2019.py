#!/usr/bin/env python3
"""Task 2019: background stability of an arm's pairs, first stage (pic2019.bg_pair = pic1971.bg_pair: h3_bg_stability.py
--pair A arm, the arm scored in A's mask; ratio = arm swim / A swim).

python bg2019.py <arm>   -> read/<arm>/bg-<arm>.jsonl, one {"tag", "bg"} line a pair; pairs already there are kept.
pic2019.py measure takes these rows (--bg-rows) and does not read the background again."""
import json
import sys
import time

import lay2019 as lay
import pic2019

arm = sys.argv[1]
out = lay.read_dir(arm) / ("bg-%s.jsonl" % arm)
have = {json.loads(l)["tag"] for l in open(out)} if out.exists() else set()
for left, right, tag, *_ in lay.pairs(arm):
    if tag in have:
        continue
    t0 = time.time()
    bg = pic2019.bg_pair(lay.PY, left, right)
    with open(out, "a") as f:
        f.write(json.dumps({"tag": tag, "bg": bg}) + "\n")
    print(
        "bg %s %.0fs ratio %s A swim %s arm swim %s valid %s"
        % (
            tag,
            time.time() - t0,
            bg.get("ratio_mean"),
            (bg.get("left") or {}).get("swim_mean"),
            (bg.get("right") or {}).get("swim_mean"),
            bg.get("valid"),
        ),
        flush=True,
    )
