#!/usr/bin/env python3
"""t874: set replay874.py's per-core counts beside #840's profile (percore874.py's JSON): match each chip to a
ring device by its one-head cores' step counts, and print how exact the match is.

  check874.py <percore.json> <case> <replay.pkl> [<replay.pkl> ...]
"""
import json
import pickle
import sys

import numpy as np


def measured(path, case):
    cases = json.load(open(path))["cases"]
    out = {}
    for chip, rows in cases[case].items():
        comp = sorted((r for r in rows if r["kind"] == "compute"), key=lambda r: (r["y"], r["x"]))
        cnt = lambda r, s: r["slots"].get(str(s), [0, 0])[1]
        out[int(chip)] = dict(
            calls=np.array([cnt(r, 18) for r in comp]), steps=np.array([cnt(r, 19) for r in comp]),
            pops=np.array([cnt(r, 17) for r in comp]), rows=comp)  # fmt: skip
    return out


def counts(res):
    out = []
    for cores in res["dev"]:
        out.append(dict(
            calls=np.array([c["tot"]["calls"] for c in cores]),
            steps=np.array([c["tot"]["groups"] + c["tot"]["pool_steps"] for c in cores]),
            pops=np.array([c["tot"]["pops"] for c in cores]),
            chain=np.array([c["chain"] for c in cores])))  # fmt: skip
    return out


def match(meas, rep):
    """-> {chip: (device, sum |steps diff|, exact cores, calls diff, pops diff)}"""
    out = {}
    for chip, m in sorted(meas.items()):
        best = None
        for s, r in enumerate(rep):
            d = np.abs(m["steps"] - r["steps"])
            key = (int(d.sum()), s, int((d == 0).sum()), int(np.abs(m["calls"] - r["calls"]).sum()), int(np.abs(m["pops"] - r["pops"]).sum()))  # fmt: skip
            if best is None or key < best:
                best = key
        out[chip] = (best[1], best[0], best[2], best[3], best[4])
    return out


if __name__ == "__main__":
    meas = measured(sys.argv[1], sys.argv[2])
    for p in sys.argv[3:]:
        mt = match(meas, counts(pickle.load(open(p, "rb"))))
        print(p.split("/")[-1], "sum|steps diff|", sum(v[1] for v in mt.values()), "exact cores", sum(v[2] for v in mt.values()), "of", 110 * len(mt))
        print("  chip>dev:diff/exact/calls/pops", " ".join("%d>%d:%d/%d/%d/%d" % (c, *v) for c, v in mt.items()))
