#!/usr/bin/env python3
# t1422: band c rows (eyes, quill) of sharp-chili crisp.py version 2, read from its jsonl.
# usage: crispsum1422.py CRISP.jsonl [more.jsonl ...]  -> text table on stdout
# all = mean of frames 1..end, still = the stillest third of the frames (crisp.py's own definitions),
# f0 f8 f24 f120 = single frames. 1.00 = the start picture.
import json
import sys

import numpy as np

ARMS = [
    ("srv-ex4fl-10-f4-eu", "S"),
    ("srv-ex4fl-10-f3r1-2e", "F"),
    ("srv-ex4fl-10-f5-eu", "5"),
    ("srv-ex4fl-10-f8-lc", "K8"),
    ("srv-ex4fl-10-f8-eu", "E8"),
    ("srv-ex4fl-10-f12-lc", "K12"),
    ("v1n-ex4fl-10-f49-eu", "50"),
    ("off-ex4fl-10-f4-eu", "O"),
    ("bv-ex4fl-10-f4-eu", "bv"),
    ("ba-ex4fl-10-f4-eu", "ba"),
    ("bs-ex4fl-10-f4-eu", "bs"),
    ("bf-ex4fl-10-f4-eu", "bf"),
]
WINS = ("eyes", "quill")


def row(rec, win):
    d = rec["win"][win]
    v = np.array(d["c"], dtype=float)
    mo = np.array(d["motion"][1:])
    still = np.argsort(mo)[: len(mo) // 3] + 1
    f = lambda i: float(v[i]) if i < len(v) else float("nan")
    return [f(0), float(np.nanmean(v[1:])), float(np.nanmean(v[still])), f(8), f(24), f(120)]


def main():
    recs = {}
    for p in sys.argv[1:]:
        for line in open(p):
            line = line.strip()
            if line:
                r = json.loads(line)
                recs[r["label"]] = r
    seeds = sorted({l.rsplit("-s", 1)[1] for l in recs}, key=lambda s: (s != "44", s))
    print("crisp.py version %s, band c (lines 4-6 px wide); 1.00 = the start picture" % next(iter(recs.values()))["version"])
    print("arm   seed | eyes: f0   all  still    f8   f24  f120 | quill: f0   all  still    f8   f24  f120")
    means = {}
    for seed in seeds:
        for stem, arm in ARMS:
            r = recs.get("%s-s%s" % (stem, seed))
            if not r:
                continue
            vals = [row(r, w) for w in WINS]
            means.setdefault(arm, []).append(vals)
            print("%-4s  %4s | " % (arm, seed) + " | ".join("      " + " ".join("%5.2f" % x for x in v) for v in vals))
        print()
    print("mean of the seeds each arm has")
    for stem, arm in ARMS:
        if arm not in means:
            continue
        m = np.nanmean(np.array(means[arm]), axis=0)
        print("%-4s  n=%d  | " % (arm, len(means[arm])) + " | ".join("      " + " ".join("%5.2f" % x for x in v) for v in m))
    if "S" in means:
        print()
        print("'all' against S from the same noise, per seed (eyes / quill), in percent")
        for stem, arm in ARMS:
            if arm == "S" or arm not in means:
                continue
            out = []
            for seed in seeds:
                a, s = recs.get("%s-s%s" % (stem, seed)), recs.get("%s-s%s" % (ARMS[0][0], seed))
                if a and s:
                    out.append("s%s %+5.1f / %+5.1f" % (seed, 100 * (row(a, "eyes")[1] / row(s, "eyes")[1] - 1), 100 * (row(a, "quill")[1] / row(s, "quill")[1] - 1)))
            print("%-4s  " % arm + "   ".join(out))


main()
