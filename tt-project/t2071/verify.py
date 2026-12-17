#!/usr/bin/env python3
"""FastH3 task 2071: check the copies under exabox-keep against exabox's manifest (size and sha256).
usage: verify.py <manifest.sizes> <manifest.sha256> <unmatched list> <keep dir> <out tsv>
Writes <out tsv> (path, size, sha256) for every file that matches and exits 1 if one is missing or differs."""
import hashlib, os, sys

man_sizes, man_sha, lst, keep, out = sys.argv[1:6]
sizes, sha = {}, {}
for ln in open(man_sizes, errors="replace"):
    if ln.startswith("F "):
        _, s, p = ln.rstrip("\n").split(" ", 2)
        sizes[p] = int(s)
for ln in open(man_sha, errors="replace"):
    h, p = ln.rstrip("\n").split("  ", 1)
    sha[p] = h
bad, n, tot = [], 0, 0
with open(out, "w") as fh:
    for p in (l.rstrip("\n") for l in open(lst)):
        q = os.path.join(keep, p)
        if not os.path.isfile(q) or os.path.islink(q) or os.path.getsize(q) != sizes[p]:
            bad.append("missing or size: " + p)
            continue
        d = hashlib.sha256()
        with open(q, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                d.update(blk)
        if d.hexdigest() != sha[p]:
            bad.append("sha256: " + p)
            continue
        fh.write("%s\t%d\t%s\n" % (p, sizes[p], sha[p]))
        n += 1
        tot += sizes[p]
print("verified %d files, %.1f MB; bad %d" % (n, tot / 1e6, len(bad)))
for b in bad[:20]:
    print(b)
sys.exit(1 if bad else 0)
