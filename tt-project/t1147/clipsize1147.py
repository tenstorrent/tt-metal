#!/usr/bin/env python3
# t1147: for the clips row, count mp4 files of the listed folders that have a same-size file under private/
# under ANY name (plan1147.py's clips kind asks for the same name). Read-only.
import os, subprocess, sys, collections
D = "/home/smarton/fasth3/data"; PRIV = "/home/smarton/fasth3/private"
r = subprocess.run(["timeout", "60", "find", PRIV, "-maxdepth", "6", "-type", "f", "-name", "*.mp4", "-printf", "%s\t%p\n"],
                   capture_output=True, text=True)
by = collections.defaultdict(list)
for l in r.stdout.splitlines():
    s, p = l.split("\t", 1); by[int(s)].append(p)
print(f"private: {sum(len(v) for v in by.values())} mp4 at depth 6 or less, find rc {r.returncode}")
r2 = subprocess.run(["timeout", "60", "find", PRIV, "-mindepth", "7", "-type", "f", "-name", "*.mp4", "-printf", "."],
                    capture_output=True, text=True)
print(f"private: {len(r2.stdout)} mp4 deeper than 6")
def ends(p, size):
    with open(p, "rb") as f:
        a = f.read(65536); f.seek(max(0, size - 65536)); return a, f.read(65536)
for rel in sys.argv[1:]:
    r = subprocess.run(["timeout", "120", "find", f"{D}/{rel}", "-xdev", "-type", "f", "-name", "*.mp4", "-not", "-path",
                        f"{D}/t1066/frames/*", "-printf", "%s\t%p\n"], capture_output=True, text=True)
    n = same = samename = 0; b = sb = 0; ex = []
    for l in r.stdout.splitlines():
        s, p = l.split("\t", 1); s = int(s); n += 1; b += s
        c = [q for q in by.get(s, []) if ends(q, s) == ends(p, s)]
        if c:
            same += 1; sb += s
            if any(os.path.basename(q) == os.path.basename(p) for q in c): samename += 1
            elif len(ex) < 2: ex.append((p[len(D)+1:], c[0][len(PRIV)+1:]))
    print(f"{rel}: {n} mp4 {b/2**30:.1f} G; same size and ends under private: {same} ({sb/2**30:.1f} G), {samename} with the same name")
    for e in ex: print("   e.g.", e[0], "=", e[1])
