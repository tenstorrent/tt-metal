#!/usr/bin/env python3
"""Task 2063: the VBench rows of task 2062's single clips as text, per recipe and seed beside the served
8 + 3 clip of the same seed. Rows only, no verdict. Reads the `VB {json}` line of each score log.
usage: rows.py [--pattern '<path with {arm} and {seed}>']   (default: task 2062's score folder)"""
import json
import sys

PATTERN = "/home/smarton/fasth3/data/t2062/score/j1-{arm}-s{seed}.log"
ARMS = [("srv", "8 + 3 served"), ("fast31a", "fast 3 + 1"), ("e41", "4 + 1"), ("e51", "5 + 1")]
SEEDS = (42, 43, 44)
DIMS = [("subject_consistency", "subject", 4), ("background_consistency", "background", 4),
        ("motion_smoothness", "motion", 4), ("dynamic_degree", "dynamic", 2), ("imaging_quality", "imaging", 4)]


def vb(path):
    row = None
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("VB {"):
                    row = json.loads(line[3:])
    except OSError:
        return None
    return row


def cell(value, base, digits):
    if value is None:
        return "not read"
    text = f"{value:.{digits}f}"
    if base is not None:
        text += f" ({value - base:+.{digits}f})"
    return text


def main(argv):
    pattern = argv[argv.index("--pattern") + 1] if "--pattern" in argv else PATTERN
    rows = {(a, s): vb(pattern.format(arm=a, seed=s)) for a, _ in ARMS for s in SEEDS}
    missing = [f"{a} s{s}" for (a, s), r in rows.items() if r is None]
    backends = sorted({(r.get("backend") or "cpu") for r in rows.values() if r})
    print("VBench, " + ("CPU scoring" if backends == ["cpu"] else f"backends {backends}")
          + "; in brackets the difference to 8 + 3 of the same seed")
    for s in SEEDS:
        base = rows[("srv", s)] or {}
        for a, name in ARMS:
            r = rows[(a, s)]
            if r is None:
                print(f"seed {s}, {name}: not read")
                continue
            cells = [f"{short} {cell(r.get(d), None if a == 'srv' else base.get(d), n)}" for d, short, n in DIMS]
            print(f"seed {s}, {name}: " + ", ".join(cells))
    for a, name in ARMS:
        got = [rows[(a, s)] for s in SEEDS if rows[(a, s)]]
        if len(got) < len(SEEDS):
            continue
        cells = []
        for d, short, n in DIMS:
            vals = [r[d] for r in got if d in r]
            if len(vals) == len(SEEDS):
                cells.append(f"{short} {sum(vals) / len(vals):.{n}f}")
        print(f"mean of 3 seeds, {name}: " + ", ".join(cells))
    if missing:
        print("not read: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
