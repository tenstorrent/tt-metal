#!/usr/bin/env python3
"""Match a box sha256 list against project-host copies by content (name candidates, then sha256).
Use: match1945.py <box.sha256> <out.json> <host dir> [<host dir> ...]"""
import hashlib, json, os, sys

box, out, roots = sys.argv[1], sys.argv[2], sys.argv[3:]
want = []
for line in open(box):
    if line.startswith(("LINK ", "SHA_DONE")):
        continue
    h, p = line.rstrip("\n").split("  ", 1)
    want.append((h, p))
names = {}
for r in roots:
    for d, _, fs in os.walk(r):
        for f in fs:
            names.setdefault(f, []).append(os.path.join(d, f))
cache = {}


def sha(p):
    if p not in cache:
        m = hashlib.sha256()
        try:
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    m.update(b)
            cache[p] = m.hexdigest()
        except OSError:
            cache[p] = None
    return cache[p]


found, missing = {}, []
for h, p in want:
    hit = next((c for c in names.get(os.path.basename(p), []) if sha(c) == h), None)
    if hit:
        found[p] = hit
    else:
        missing.append({"path": p, "sha256": h, "same_name_on_host": len(names.get(os.path.basename(p), []))})
json.dump({"box_files": len(want), "found": len(found), "missing": missing, "found_at": found}, open(out, "w"), indent=1)
print(f"box_files={len(want)} found={len(found)} missing={len(missing)} hashed_host_files={len(cache)}")
for m in missing:
    print("MISSING", m["path"], m["same_name_on_host"])
