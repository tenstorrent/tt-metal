#!/usr/bin/env python3
"""table1418.py ROWS_DIR TAG... : one row a tag from the measure files base1418.sh / post1418.sh write.
Columns: sign-text and leaves flicker (first.py static windows), fur flicker and fur detail at 8/24/120 and
luma offset on still pixels at 24/120 (perframe.py, BOX 100,330,320,240), kept_min (bgkept.py), cadence pulse
and held % (cadence.py), luma fit of still pixels at 120 against frame 0 (dark.py)."""
import json, os, re, sys

def row(d, tag):
    r = {"tag": tag}
    p = os.path.join(d, tag + ".first.txt")
    if os.path.exists(p):
        s = open(p).read()
        m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", s)
        if m: r["sign"], r["leaves"] = float(m[1]), float(m[2])
        m = re.search(r"(\d+)f \|", s)
        if m: r["frames"] = int(m[1])
    p = os.path.join(d, tag + ".fur.txt")
    if os.path.exists(p):
        L = open(p).read().splitlines()
        for i, l in enumerate(L):
            m = re.search(r"flicker ([\d.]+)", l)
            if m: r["fur_flicker"] = float(m[1])
            if l.strip().startswith("frame"):
                fr = l.split(":")[1].split()
                det = L[i + 1].split(":")[1].split()
                lum = L[i + 2].split(":")[1].split()
                for k in ("8", "24", "96", "120"):
                    if k in fr:
                        r["det" + k] = float(det[fr.index(k)])
                        r["luma" + k] = float(lum[fr.index(k)])
    p = os.path.join(d, tag + ".bg.json")
    if os.path.exists(p) and os.path.getsize(p):
        j = json.loads(open(p).read().strip().splitlines()[-1])
        r["kept_min"] = j.get("kept_min"); r["kept_50"] = j.get("kept_50"); r["kept_100"] = j.get("kept_100")
    p = os.path.join(d, tag + ".cadence.txt")
    if os.path.exists(p):
        m = re.search(r"pulse ([\d.]+) held (\d+)%", open(p).read())
        if m: r["pulse"], r["held"] = float(m[1]), int(m[2])
    p = os.path.join(d, tag + ".dark.txt")
    if os.path.exists(p):
        m = re.search(r"frame 120 vs frame 0 on still pixels: Y = ([\d.]+)\*Y0 ([+-][\d.]+)", open(p).read())
        if m: r["fit120"] = "%s*Y0%s" % (m[1], m[2])
    return r

COLS = ["sign", "leaves", "fur_flicker", "det8", "det24", "det96", "det120", "luma24", "luma120", "kept_min", "pulse", "held", "fit120"]

def main():
    d = sys.argv[1]
    rows = [row(d, t) for t in sys.argv[2:]]
    print("%-18s " % "tag" + " ".join("%11s" % c for c in COLS))
    for r in rows:
        print("%-18s " % r["tag"] + " ".join("%11s" % r.get(c, "-") for c in COLS))
    # three-seed means by arm (tag = arm-sNN[-suffix])
    arms = {}
    for r in rows:
        m = re.match(r"(.*)-s(\d+)(.*)$", r["tag"])
        if m: arms.setdefault(m[1] + m[3], []).append(r)
    print()
    for a, rs in arms.items():
        out = []
        for c in COLS[:-1]:
            v = [x[c] for x in rs if isinstance(x.get(c), (int, float))]
            out.append("%11.3f" % (sum(v) / len(v)) if v else "%11s" % "-")
        print("%-18s " % ("MEAN " + a + " n=%d" % len(rs)) + " ".join(out))
    if "--json" in sys.argv: pass

if __name__ == "__main__":
    main()
