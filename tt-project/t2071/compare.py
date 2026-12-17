#!/usr/bin/env python3
"""FastH3 task 2071: which result files on exabox are already on the project host (same size and sha256)?
usage: compare.py <manifest.sizes> <manifest.sha256> <out prefix>
Writes <out>.matched.tsv (remote path, size, sha256, local path), <out>.unmatched.txt (paths below
/data/smarton/fasth3, for rsync --files-from) and prints one line per top folder."""
import collections, hashlib, os, re, sys

man_sizes, man_sha, out = sys.argv[1:4]
DATA = "/home/smarton/fasth3/data"
TP = "/home/smarton/fasth3/tt-metal/tt-project"
sizes, sha = {}, {}
for ln in open(man_sizes, errors="replace"):
    if ln.startswith("F "):
        _, s, p = ln.rstrip("\n").split(" ", 2)
        sizes[p] = int(s)
for ln in open(man_sha, errors="replace"):
    h, p = ln.rstrip("\n").split("  ", 1)
    sha[p] = h
cache, idx = {}, {}


def digest(path):
    rp = os.path.realpath(path)
    if rp not in cache:
        d = hashlib.sha256()
        with open(rp, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                d.update(blk)
        cache[rp] = d.hexdigest()
    return cache[rp]


def index(key, roots):
    m = collections.defaultdict(list)
    for r in roots:
        for dp, _, fn in os.walk(r):
            for f in fn:
                p = os.path.join(dp, f)
                try:
                    m[(f, os.path.getsize(p))].append(p)
                except OSError:
                    pass
    idx[key] = m


def by_name(key, roots, p):
    if key not in idx:
        index(key, roots)
    return idx[key].get((os.path.basename(p), sizes[p]), [])


def candidates(p):
    top, rel = p.split("/", 1)
    if top == "runs":
        run, _, r2 = rel.partition("/")
        c = [os.path.join(DATA, "exabox", run, r2)]
        m = re.search(r"t(\d+)", run)
        if m:
            t = "t" + m.group(1)
            c += by_name("runs:" + t, [os.path.join(DATA, t), os.path.join(TP, t)], p)
        return c
    if top == "score":
        return [os.path.join(TP, "state/fasth3-score/exabox", rel)]
    return by_name(top, [os.path.join(DATA, top), os.path.join(TP, top)], p)


stat = collections.defaultdict(lambda: [0, 0, 0, 0])
with open(out + ".matched.tsv", "w") as fm, open(out + ".unmatched.txt", "w") as fu:
    for p in sorted(sizes):
        top = p.split("/", 1)[0]
        hit = None
        if p in sha:
            for c in candidates(p):
                try:
                    if os.path.isfile(c) and os.path.getsize(c) == sizes[p] and digest(c) == sha[p]:
                        hit = c
                        break
                except OSError:
                    pass
        if hit:
            fm.write("%s\t%d\t%s\t%s\n" % (p, sizes[p], sha[p], hit))
            stat[top][0] += 1
            stat[top][1] += sizes[p]
        else:
            fu.write(p + "\n")
            stat[top][2] += 1
            stat[top][3] += sizes[p]
for top in sorted(stat):
    a = stat[top]
    print("%s: on host %d files %.1f MB; only on exabox %d files %.1f MB" % (top, a[0], a[1] / 1e6, a[2], a[3] / 1e6))
