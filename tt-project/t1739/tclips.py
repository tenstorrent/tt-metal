"""tclips.py <results.jsonl>: the timed clips a label has rows for, in order."""
import json, sys
seen = []
try:
    for l in open(sys.argv[1]):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        c = r.get("clip") or ""
        if c and not r.get("warm_up_clip") and r.get("call_s") is not None and c not in seen:
            seen.append(c)
except OSError:
    pass
print(" ".join(seen))
