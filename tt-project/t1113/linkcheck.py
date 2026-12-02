#!/usr/bin/env python3
"""Check (b): which symlinks under the data and private folders resolve (readlink -f) or point
(raw readlink, for dangling ones) into a given path. Reads symlinks-all-resolved.tsv (link, readlink -f, readlink).
Usage: linkcheck.py <absolute path> ; prints links whose holder is outside that path."""
import sys, os
p = sys.argv[1].rstrip('/')
tsv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'symlinks-all-resolved.tsv')
n = inside = 0
hits = []
for line in open(tsv):
    l, rf, raw = (line.rstrip('\n').split('\t') + ['', ''])[:3]
    n += 1
    rawabs = raw if raw.startswith('/') else os.path.normpath(os.path.join(os.path.dirname(l), raw))
    into = any(t == p or t.startswith(p + '/') for t in (rf, rawabs) if t)
    if not into:
        continue
    if l == p or l.startswith(p + '/'):
        inside += 1
        continue
    hits.append((l, rf or '(dangling) ' + rawabs))
print(f"check (b) for {p}: {n} symlinks read; {inside} links inside the path itself; {len(hits)} links from outside resolve into it")
for l, t in hits[:40]:
    print(f"  {l} -> {t}")
if len(hits) > 40:
    print(f"  ... {len(hits)-40} more")
sys.exit(1 if hits else 0)
