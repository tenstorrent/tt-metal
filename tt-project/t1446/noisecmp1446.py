#!/usr/bin/env python3
"""task 1446: the start noise of a tracking-shot render beside task 1445's device twin's record (sha256 of the bytes).
python -I noisecmp1446.py TAG   -> one line, also kept in /home/smarton/fasth3/data/t1446/noise-s<TAG>.cmp
exit 0 equal (or nothing to compare), 3 the twin's record is not there yet, 4 DIFFERS."""
import json
import os
import sys

D = "/home/smarton/fasth3/data/t1446"
REC = "/home/smarton/fasth3/data/t1445/out/flasha4/noise/flashA-mot-n124-s44.json"


def find(o, key):
    if isinstance(o, dict):
        v = o.get(key)
        if isinstance(v, dict) and "sha256_of_bytes" in v:
            return v["sha256_of_bytes"]
        for x in o.values():
            r = find(x, key)
            if r:
                return r
    elif isinstance(o, list):
        for x in o:
            r = find(x, key)
            if r:
                return r
    return None


tag = sys.argv[1]
if tag != "44-124f-track":
    print("no device twin at this size: nothing to compare")
    sys.exit(0)
if not os.path.exists(REC):
    print("the twin's noise record is not there yet: " + REC)
    sys.exit(3)
mine = json.load(open(f"{D}/noise-s{tag}/noise.json"))["tensors"]
twin = json.load(open(REC))
pairs = [(k, mine["rows-" + k]["sha256"], find(twin, k) or "absent") for k in ("video", "audio")]
eq = all(a == b for _, a, b in pairs)
line = ("equal: " if eq else "DIFFERS: ") + "; ".join(f"{k} ours {a[:16]} twin {b[:16]}" for k, a, b in pairs) + f" (twin record {REC})"
with open(f"{D}/noise-s{tag}.cmp.tmp", "w") as f:
    f.write(line + "\n")
os.replace(f"{D}/noise-s{tag}.cmp.tmp", f"{D}/noise-s{tag}.cmp")
print(line)
sys.exit(0 if eq else 4)
