"""Task 1304: the luma steps of the lossless frames of each encoded clip, whole clip, into one JSON file.

Usage: python -I src_steps.py <enc_rows.jsonl> <out.json>
"""
import json
import sys

import numpy as np

out = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["label"] in out:
        continue
    w, h = (int(x) for x in r["size"].split("x"))
    prev, steps = None, []
    with open(r["file"], "rb") as f:
        while True:
            buf = f.read(w * h * 3 // 2)
            if len(buf) < w * h * 3 // 2:
                break
            cur = np.frombuffer(buf, np.uint8, w * h).astype(np.int16)
            if prev is not None:
                steps.append(float(np.abs(cur - prev).mean()))
            prev = cur
    out[r["label"]] = steps
json.dump(out, open(sys.argv[2], "w"))
print(len(out), "clips")
