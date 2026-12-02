#!/usr/bin/env python3
"""t1147: table of the 12:37 PST disk read (read1147.sh): per first-level folder its size now, its size in the
05:43 PST whole-folder count (du-after.raw), and what was written after 11:40 PST by kind. Read-only."""
import collections
import os
import re
import sys

T = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(T, "read-1202-1237")
D = "/home/smarton/fasth3/data/"
G = 2.0**30


def kind(p):
    if "/jit" in p or "/tt-metal-cache" in p or "/.cache/tt-metal" in p:
        return "JIT kernel cache"
    if "/dit_cache" in p:
        return "device weight cache"
    if re.search(r"/tree[-_][^/]*/", p) or "/worktrees/" in p:
        return "build tree"
    if p.endswith((".safetensors", ".gguf", ".ckpt", ".bin")):
        return "weight file"
    if p.endswith((".yuv", ".png", ".jpg", ".y4m", ".raw")):
        return "frames"
    if p.endswith((".mp4", ".mkv", ".webm", ".wav")):
        return "clips"
    if p.endswith((".npy", ".npz", ".pt", ".pth", ".tensorbin", ".h5")):
        return "tensor dumps"
    return "other"


old = {}
for line in open(os.path.join(T, "du-after.raw")):
    a = line.rstrip("\n").split("\t")
    if len(a) == 2 and a[0].isdigit():
        old[a[1]] = int(a[0])
now, rc = {}, {}
for line in open(os.path.join(R, "du.tsv")):
    a = line.rstrip("\n").split("\t")
    if len(a) == 2:
        rc[a[0]] = (rc.get(a[0], "") + " " + a[1]).strip()
        continue
    now[a[0]] = int(a[1]) if a[1].isdigit() else None
    if a[2] not in ("0", "-") or not a[1].isdigit():
        rc[a[0]] = (rc.get(a[0], "") + " du:" + a[1] + " rc " + a[2]).strip()
new = collections.defaultdict(lambda: collections.defaultdict(int))
sub = collections.defaultdict(lambda: collections.defaultdict(int))
for line in open(os.path.join(R, "new.raw"), errors="replace"):
    a = line.rstrip("\n").split("\t", 4)
    if len(a) != 5:
        continue
    b, p = int(a[0]) * 512, a[4]
    top = next((f for f in now if p.startswith(f + "/")), None)
    if top is None:
        continue
    new[top][kind(p)] += b
    sub[top]["/".join(p[len(top) + 1:].split("/")[:2])] += b

rows = []
for f, b in now.items():
    n = sum(new[f].values())
    o = old.get(f)
    rows.append((f, b, o, n))
tot_now = sum(b or 0 for f, b, o, n in rows if f.startswith(D))
print("folder\tG now\tG 05:43\tchange\twritten after 11:40\twhat (G by kind)\tnote")
for f, b, o, n in sorted(rows, key=lambda r: -(r[3] + abs((r[1] or 0) - (r[2] or 0)))):
    ch = None if (b is None or o is None) else b - o
    if n < 0.3 * G and (ch is None or abs(ch) < 0.5 * G) and "-a" not in sys.argv:
        continue
    kinds = ", ".join("%s %.1f" % (k, v / G) for k, v in sorted(new[f].items(), key=lambda kv: -kv[1]) if v > 0.05 * G)
    print("%s\t%s\t%s\t%s\t%.1f\t%s\t%s" % (
        f.replace("/home/smarton/fasth3/", ""), "unknown" if b is None else "%.1f" % (b / G),
        "-" if o is None else "%.1f" % (o / G), "-" if ch is None else "%+.1f" % (ch / G), n / G, kinds, rc.get(f, "")))
print()
print("data folders read: %d, their per-folder sum %.1f G (hard-linked copies count once per folder here, so this is over the check's figure)"
      % (sum(1 for f in now if f.startswith(D)), tot_now / G))
miss = [f for f in old if f.startswith(D) and f not in now and f != D.rstrip("/")]
print("in the 05:43 table but gone now: %s" % (", ".join("%s %.1f" % (f[len(D):], old[f] / G) for f in miss) or "none"))
print("05:43 total %.1f G; sum of changes over folders in both tables %+.1f G; folders new since 05:43: %.1f G"
      % (old[D.rstrip("/")] / G,
         sum((b - old[f]) for f, b in now.items() if b is not None and f in old) / G,
         sum(b for f, b in now.items() if b is not None and f.startswith(D) and f not in old) / G))
if "-s" in sys.argv:
    print()
    for f in sorted(sub, key=lambda f: -sum(sub[f].values())):
        for s, v in sorted(sub[f].items(), key=lambda kv: -kv[1]):
            if v > 0.5 * G:
                print("%.1f\t%s/%s" % (v / G, f.replace("/home/smarton/fasth3/", ""), s))
