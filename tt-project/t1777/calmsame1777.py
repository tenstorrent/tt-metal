#!/usr/bin/env python3
"""calmsame1777.py: each clip of the calm-host timing job (label em-c1777) against the first job's (em-b1777) by latent
sha256. Timing only: nothing else of these clips is read. Last line CALMSAME_END rc=<0 all nine equal | 1>.
"""
import json
import sys

D = "/home/smarton/fasth3/data/stream-2p2/out"


def rows(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        if not r.get("warm_up_clip"):
            out[r["clip"]] = r  # the last row of a clip wins
    return out


a, b = rows(f"{D}/em-c1777/results.jsonl"), rows(f"{D}/em-b1777/results.jsonl")
bad = 0
for c in sorted(b):
    x, y = (a.get(c) or {}).get("latent_sha256"), b[c].get("latent_sha256")
    ok = x is not None and x == y
    print(f"{c}: latent {'equal' if ok else 'DIFFERS or missing'} ({str(x)[:12]} | first job {str(y)[:12]})")
    bad |= 0 if ok else 1
if len(b) != 9:
    print(f"the first job has {len(b)} clips, not 9"); bad = 1  # fmt: skip
print(f"CALMSAME_END rc={bad}")
sys.exit(bad)
