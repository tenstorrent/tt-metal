#!/usr/bin/env python3
"""One line for RESULT5.txt: do the head's Flash 15 s first + last clips carry the frame hashes of the tested head?"""
import json, sys

EXPECT = {
    "ex4s-n362-f6-e-s44": "76a6c9fdf316e21f",
    "ex4s-n362-f6-e-s42": "9d13beba5a0b32c6",
    "ex4s-n362-f6-e-s43": "f2454415371f6f58",
}
got = {}
try:
    for l in open(f"/home/smarton/fasth3/data/t1510/out/{sys.argv[1]}/results.jsonl"):
        if l.strip():
            r = json.loads(l)
            if not r.get("warm_up_clip"):
                got[r["clip"]] = (r.get("frames_sha256") or "")[:16]
except OSError as e:
    print(f"SMOKE1510E INCOMPLETE: no results file ({e})")
    sys.exit(0)
miss = [c for c in EXPECT if c not in got]
bad = [f"{c} {got[c]} (expected {EXPECT[c]})" for c in EXPECT if c in got and got[c] != EXPECT[c]]
if bad:
    print("SMOKE1510E MISMATCH: " + "; ".join(bad) + (f"; not rendered: {' '.join(miss)}" if miss else ""))
elif miss:
    print(f"SMOKE1510E INCOMPLETE: {len(EXPECT) - len(miss)} of 3 clips equal, not rendered: {' '.join(miss)}")
else:
    print("SMOKE1510E PASS: the 3 clips (seeds 44, 42, 43) carry the frame hashes of the tested head e046caea27a7")
