#!/usr/bin/env python3
"""colourtable1442.py colour.jsonl -> the colour and fur-grain rows of addendum A6 (three-seed means, seeds 44 / 42 / 43).

Moving frames: frames 24..240 whose fur window moves more than the median frame of the served clip (S) of the same
seed (step, the low-pass frame step); one threshold for all arms of a seed. Matched: the moving frames whose step is
at most twice that threshold, so an arm that moves more is not charged for it.
"""
import json, statistics, sys

FR = ("2", "4", "8", "24", "48", "120")
ORDER = ("S", "50", "L", "Lo", "H")
recs = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    recs[(r["arm"], r["seed"])] = r
seeds = sorted({s for _, s in recs}, key=lambda s: (44, 42, 43).index(s) if s in (44, 42, 43) else 9)
arms = [a for a in ORDER if any((a, s) in recs for s in seeds)]


def m(v):
    v = [x for x in v if x is not None]
    return statistics.mean(v) if v else None


def row(label, per_seed, fmt="%.3f"):
    vals = [per_seed.get(s) for s in seeds]
    mean = m(vals)
    return "  %-6s %s   (%s)" % (label, " ".join(fmt % v for v in mean) if mean is not None and isinstance(mean, tuple) else fmt % mean,
                                 " / ".join(fmt % v if v is not None else "-" for v in vals))


def table(title, fn, fmt="%.3f", cols=FR):
    print(title)
    print("  arm    " + " ".join("%7s" % ("f" + c) for c in cols) + "    per seed at f8 and f120 (44 / 42 / 43)")
    for a in arms:
        cells = []
        for c in cols:
            cells.append(m([fn(recs[(a, s)], c) for s in seeds if (a, s) in recs]))
        ps = lambda c: " / ".join(fmt % fn(recs[(a, s)], c) if (a, s) in recs else "-" for s in seeds)
        print("  %-6s " % a + " ".join(("%7s" % (fmt % v)) for v in cells) + "    f8 " + ps("8") + "; f120 " + ps("120"))
    print()


table("saturation (HSV, mean over the frame minus a 16 px border) as a ratio to the clip's frame 0",
      lambda r, c: r["sat"][c] / r["sat"]["0"])
table("saturation as a ratio to the start picture (1.000 = the picture; frame 0 first)",
      lambda r, c: r["sat"][c] / r["pic_sat"], cols=("0",) + FR)
table("chroma length (mean sqrt(Cb^2 + Cr^2)) as a ratio to the clip's frame 0",
      lambda r, c: r["chroma"][c] / r["chroma"]["0"])
table("chroma length as a ratio to the start picture (frame 0 first)",
      lambda r, c: r["chroma"][c] / r["pic_chroma"], cols=("0",) + FR)


def grain(r, thr, kind):
    idx = []
    for t in range(24, min(r["frames"] - 1, 241)):
        st = max(r["step"][t], r["step"][t + 1])  # the second difference spans t-1..t+1
        if kind == "moving" and st > thr or kind == "matched" and thr < st <= 2 * thr or kind == "still" and st <= thr:
            idx.append(t)
    if not idx:
        return None
    fine = m([r["fine"][t] for t in idx])
    jump = m([r["jump"][t] for t in idx])
    return {"n": len(idx), "step": m([r["step"][t] for t in idx]), "fine": fine / r["pic_fine"], "jump": jump,
            "share": jump / fine}


print("grain in the fur window (x 100, y 330, 320 x 240), frames 24-240")
print("  fine = fine detail against the start picture's (1.00); jump = grey levels the fine detail is redrawn by per")
print("  frame; share = jump / fine (0 = texture carried along, 1 = new texture every frame); step = how much the fur moves")
for kind, text in (("moving", "moving frames (fur moves more than the served clip's median frame)"),
                   ("matched", "moving frames of matched motion (step between 1x and 2x that median)"),
                   ("still", "the other frames")):
    print(" " + text)
    print("  arm    frames   step   fine   jump  share   jump vs S  share vs S   per seed share (44 / 42 / 43)")
    base = None
    for a in arms:
        g = {}
        for s in seeds:
            if (a, s) in recs and ("S", s) in recs:
                rs = recs[("S", s)]
                thr = statistics.median(rs["step"][24:241])
                g[s] = grain(recs[(a, s)], thr, kind)
        ok = [v for v in g.values() if v]
        if not ok:
            continue
        mm = {k: m([v[k] for v in ok]) for k in ("n", "step", "fine", "jump", "share")}
        if a == "S":
            base = mm
        print("  %-6s %6.0f %6.2f %6.2f %6.2f %6.2f   %9s  %10s   %s" % (
            a, mm["n"], mm["step"], mm["fine"], mm["jump"], mm["share"],
            "%.2fx" % (mm["jump"] / base["jump"]) if base else "-", "%.2fx" % (mm["share"] / base["share"]) if base else "-",
            " / ".join("%.2f" % g[s]["share"] if g.get(s) else "-" for s in seeds)))
    print()
