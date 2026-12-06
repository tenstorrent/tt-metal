#!/usr/bin/env python3
"""Task 1377: the VBench line of RULE-FILTER.txt (esrv export, 3-seed mean, arm against U).

  list [--dd ARM,ARM] ARM...   print the rows of a harness/bin/fasth3-score --list file: U and each ARM, quick
                               dimensions and motion_smoothness as rows of their own; dynamic_degree for U and --dd arms
  table ARM...                 read the logs: per seed, 3-seed mean, arm / U, and the line (none more than 1 % below U)
Scoring itself runs only through harness/bin/fasth3-score.
"""
import json
import os
import sys

D = "/home/smarton/fasth3/data/t1377"
SEEDS = (42, 43, 44)
QUICK = ("subject_consistency", "background_consistency", "imaging_quality")
SETS = {"q": QUICK, "ms": ("motion_smoothness",), "dd": ("dynamic_degree",)}


def clip(arm, seed):
    return f"{D}/v1t-ex4fl-10-f8-2p-s{seed}.{arm}.esrv.mp4"


def log(arm, seed, kind):
    return f"{D}/vb/{arm}-s{seed}.{kind}.log"


def rows(args):
    dd = set()
    if args and args[0] == "--dd":
        dd, args = set(args[1].split(",")), args[2:]
    os.makedirs(f"{D}/vb", exist_ok=True)
    arms = ["U"] + args
    for kind in ("q", "ms", "dd"):
        for arm in arms:
            if kind == "dd" and arm != "U" and arm not in dd:
                continue
            for seed in SEEDS:
                assert os.path.exists(clip(arm, seed)), clip(arm, seed)
                print(clip(arm, seed), f"t1377-{arm}-s{seed}-{kind}", ",".join(SETS[kind]), log(arm, seed, kind))


def scores(arm, seed):
    out = {}
    for kind in SETS:
        if os.path.exists(log(arm, seed, kind)):
            for line in open(log(arm, seed, kind)):
                if line.startswith("VB "):
                    out.update({k: v for k, v in json.loads(line[3:]).items() if k in SETS[kind]})
    return out


def table(arms):
    dims = [d for kind in SETS.values() for d in kind]
    S = {(a, s): scores(a, s) for a in ["U"] + arms for s in SEEDS}
    print("VBench on serving's export (esrv), ErosMax stream ex4 10 s, two passes 8+3; U = unfiltered")
    print(f"{'arm':5} {'seed':4} " + " ".join(f"{d[:18]:>18}" for d in dims))
    mean = {}
    for a in ["U"] + arms:
        for s in SEEDS:
            print(f"{a:5} {s:4} " + " ".join(f"{S[(a, s)][d]:18.4f}" if d in S[(a, s)] else f"{'-':>18}" for d in dims))
        mean[a] = {d: sum(S[(a, s)][d] for s in SEEDS) / 3 for d in dims if all(d in S[(a, s)] for s in SEEDS)}
        print(f"{a:5} mean " + " ".join(f"{mean[a][d]:18.4f}" if d in mean[a] else f"{'-':>18}" for d in dims))
    print("\narm / U of the 3-seed means; the line: none of the first four more than 1 % below U")
    for a in arms:
        rel = {d: mean[a][d] / mean["U"][d] for d in dims if d in mean[a] and d in mean["U"] and mean["U"][d]}
        four = [d for d in dims if d != "dynamic_degree"]
        have = all(d in rel for d in four)
        ok = have and all(rel[d] >= 0.99 for d in four)
        dd = ("" if "dynamic_degree" not in mean[a] else
              f"; dynamic_degree {mean[a]['dynamic_degree']:.2f} against {mean['U'].get('dynamic_degree', float('nan')):.2f}")
        print(f"{a:5} " + " ".join(f"{rel[d]:18.4f}" if d in rel else f"{'-':>18}" for d in dims)
              + f"  -> {'not worse' if ok else ('WORSE' if have else 'rows missing')}{dd}")


if __name__ == "__main__":
    {"list": rows, "table": table}[sys.argv[1]](sys.argv[2:])
