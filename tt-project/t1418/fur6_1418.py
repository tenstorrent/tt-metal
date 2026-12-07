#!/usr/bin/env python3
"""fur6_1418.py TAG=PATH.fur.txt ... : fur detail in the head window (perframe.py, BOX 100,330,320,240) at frames 6, 12
and 24 as a share of the start picture's, their mean (fur3) and the luma offset at the same frames; then the mean of
each group over its seeds (a tag is <group>-sNN). Rule: RULE-1418-ADDENDUM-FUR6.txt."""
import re, sys

FR = ("6", "12", "24")


def read(path):
    L = open(path).read().splitlines()
    for i, l in enumerate(L):
        if l.strip().startswith("frame"):
            fr = l.split(":")[1].split()
            det = L[i + 1].split(":")[1].split()
            lum = L[i + 2].split(":")[1].split()
            return {k: (float(det[fr.index(k)]), float(lum[fr.index(k)])) for k in FR if k in fr}
    return {}


def main():
    groups = {}
    print("%-26s %6s %6s %6s %6s   %6s %6s %6s" % ("clip", "det6", "det12", "det24", "fur3", "luma6", "luma12", "luma24"))
    for a in sys.argv[1:]:
        tag, path = a.split("=", 1)
        try:
            r = read(path)
        except OSError:
            r = {}
        if len(r) < 3:
            print("%-26s %s" % (tag, "no row"))
            continue
        d = [r[k][0] for k in FR]
        f3 = sum(d) / 3
        print("%-26s %6.2f %6.2f %6.2f %6.2f   %+6.1f %+6.1f %+6.1f" % (tag, d[0], d[1], d[2], f3, r["6"][1], r["12"][1], r["24"][1]))
        m = re.match(r"(.*)-s(\d+)$", tag)
        if m:
            groups.setdefault(m[1], []).append((int(m[2]), d, f3))
    print()
    print("%-26s %6s %6s %6s %6s   %s" % ("mean over seeds", "det6", "det12", "det24", "fur3", "lowest frame of any seed"))
    for g, rs in groups.items():
        n = len(rs)
        print("%-26s %6.2f %6.2f %6.2f %6.2f   %.2f (n=%d)" % (g, sum(x[1][0] for x in rs) / n, sum(x[1][1] for x in rs) / n,
                                                         sum(x[1][2] for x in rs) / n, sum(x[2] for x in rs) / n,
                                                         min(min(x[1]) for x in rs), n))


if __name__ == "__main__":
    main()
