#!/usr/bin/env python3
"""Task 1465: VBench table of arm S against arm O on the tracking shot, and the 4-forward stream rows.

Reads the `VB {json}` lines fasth3-score wrote to the logs of post/vb/o61.list and task 1445's logs.
Prints the table; exit 3 while a row of the list is missing. Reads only; safe to run twice.
"""
import glob, json, os, sys

V5 = "/home/smarton/fasth3/data/t1465/post/vb"
V4 = "/home/smarton/fasth3/data/t1445/post/vb"
DIMS = ["subject_consistency", "background_consistency", "imaging_quality"]
BG = {44: 0.893, 42: 1.337, 43: 1.039}  # S swim over O swim (BG-SvO.txt of task 1445 and of this task)


def rows(folder):
    out = {}
    for p in glob.glob(os.path.join(folder, "*.log")):
        for line in open(p, errors="replace"):
            if line.startswith("VB {"):
                try:
                    d = json.loads(line[3:])
                except ValueError:
                    continue
                out.setdefault(d.get("tag"), {}).update({k: v for k, v in d.items() if k != "tag"})
    return out


def get(tab, tag):
    r = tab.get(tag, {})
    return [r.get(d) for d in DIMS] if all(d in r for d in DIMS) else None


def fmt(v):
    return " / ".join("%.4f" % x for x in v) if v else "not scored"


def main():
    t5, t4 = rows(V5), rows(V4)
    missing = []
    print("dimensions: " + " / ".join(DIMS))
    print("tracking shot, port at 6 forwards, S (speed defaults on) against O (dense)")
    diffs = []
    for seed in (44, 42, 43):
        if seed == 44:
            s, o = get(t4, "flashS-mos-n243-f6-t-s44"), get(t4, "flashO-mos-n243-f6-t-s44")
        else:
            s, o = get(t5, "flashSh-mos-n243-f6-t-s%d" % seed), get(t5, "flashO-mos-n243-f6-t-s%d" % seed)
            for tag, v in (("flashSh-mos-n243-f6-t-s%d" % seed, s), ("flashO-mos-n243-f6-t-s%d" % seed, o)):
                if v is None:
                    missing.append(tag)
        d = [a - b for a, b in zip(s, o)] if s and o else None
        if d:
            diffs.append(d)
        print("seed %d: S %s | O %s | S minus O %s | swim ratio %.3f" % (
            seed, fmt(s), fmt(o), " / ".join("%+.4f" % x for x in d) if d else "not known", BG[seed]))
    if len(diffs) == 3:
        mean = [sum(c) / 3 for c in zip(*diffs)]
        ok_vb = all(m >= -0.004 for m in mean)
        ok_bg = all(v <= 1.10 for v in BG.values())
        print("3-seed mean of S minus O: " + " / ".join("%+.4f" % x for x in mean))
        print("rule: mean at least -0.004 on each dimension: %s; no swim ratio over 1.10: %s (%s)" % (
            "holds" if ok_vb else "MISS", "holds" if ok_bg else "MISS",
            ", ".join("s%d %.3f" % kv for kv in BG.items())))
        print("RULE VERDICT: S %s worse than dense" % ("is not" if ok_vb and ok_bg else "reads"))
    print("stream request, hedgehog first+last picture")
    for seed in (44, 42, 43):
        s4 = get(t5, "flashS-ex4s-n243-f4-e-s%d" % seed)
        if s4 is None:
            missing.append("flashS-ex4s-n243-f4-e-s%d" % seed)
        print("seed %d: S4 %s | S6 %s | A6 %s" % (seed, fmt(s4), fmt(get(t4, "flashS-ex4s-n243-f6-e-s%d" % seed)),
                                                  fmt(get(t4, "flashA-ex4s-n243-f6-e-s%d" % seed))))
    print("served 8-step, seed 44: " + fmt(get(t4, "hffe5-ex4s-n243-S-e-s44")))
    if missing:
        print("MISSING %d: %s" % (len(missing), " ".join(missing)))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
