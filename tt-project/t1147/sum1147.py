#!/usr/bin/env python3
# t1147: read-only summary of scan1147.sh's files.raw: G per (task folder, sub-folder, extension),
# with the task's status, largest first. usage: sum1147.py [min G]
import collections, os, re, sys
T = os.path.dirname(os.path.abspath(__file__))
D = "/home/smarton/fasth3/data/"
st = {l.split("\t")[0]: l.split("\t")[1] for l in open(T + "/task-status.tsv")}
agg = collections.defaultdict(lambda: [0, 0, 0, 0.0])
seen = set()
for l in open(T + "/files.raw", errors="replace"):
    s, n, m, ino, p = l.rstrip("\n").split("\t", 4)
    if ino in seen:
        continue  # a hard-linked copy counts once
    seen.add(ino)
    parts = p[len(D):].split("/")
    ext = os.path.splitext(p)[1] or "-"
    k = (parts[0], parts[1] if len(parts) > 2 else ".", ext)
    a = agg[k]
    a[0] += int(s); a[1] += 1; a[2] += int(n) > 1; a[3] = max(a[3], float(m))
mn = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
import time
for k, a in sorted(agg.items(), key=lambda x: -x[1][0]):
    if a[0] / 2**30 < mn:
        break
    m = re.match(r"t(\d+)$", k[0])
    print("%7.1f G %5d files %5d linked  newest %s  %-10s %s/%s *%s" % (
        a[0] / 2**30, a[1], a[2], time.strftime("%m-%d %H:%M", time.localtime(a[3])),
        st.get(m.group(1), "?") if m else "-", k[0], k[1], k[2]))
