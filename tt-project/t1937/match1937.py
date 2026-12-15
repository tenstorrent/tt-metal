#!/usr/bin/env python3
"""task 1937: box files of the class B candidates against files on the project host, by base name and size.
usage: match1937.py <box files.tsv> <blx04 files.tsv>  (each line: size TAB path). Prints MiB matched per folder and
writes pairs.tsv (size, box path, blx04 path, count) beside the box list: the pairs still need equal sha256."""
import collections, os, sys
box, host = sys.argv[1], sys.argv[2]
idx = collections.defaultdict(list)
for line in open(host):
    s, p = line.rstrip("\n").split("\t", 1)
    idx[(os.path.basename(p), int(s))].append(p)
tot = collections.Counter(); hit = collections.Counter(); pairs = []
for line in open(box):
    s, p = line.rstrip("\n").split("\t", 1)
    s = int(s)
    rel = p.replace("/mnt/raid/smarton/", "").split("/")
    k = "/".join(rel[1:3]) if rel[0] == "fasth3-c21u08" else "/".join(rel[:2])
    tot[k] += s
    if s < 1024 * 1000:
        continue
    m = idx.get((os.path.basename(p), s))
    if m:
        bp = p.split("/")[::-1]
        def score(q):
            n = 0
            for a, b in zip(bp, q.split("/")[::-1]):
                if a != b: break
                n += 1
            return n
        m.sort(key=score, reverse=True)
        hit[k] += s; pairs.append((s, p, m[0], len(m)))
with open(os.path.join(os.path.dirname(box), "pairs.tsv"), "w") as f:
    for s, p, q, n in pairs:
        f.write(f"{s}\t{p}\t{q}\t{n}\n")
for k, v in sorted(tot.items(), key=lambda x: -x[1])[:45]:
    if v > 150 << 20:
        print(f"{v/2**20:7.0f} MiB  name+size on blx04 {hit[k]/2**20:7.0f}  {k}")
print("pairs", len(pairs), "MiB", round(sum(p[0] for p in pairs) / 2**20))
