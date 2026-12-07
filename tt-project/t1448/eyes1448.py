#!/usr/bin/env python3
"""eyes1448.py SERIES.txt [SEEDS]: the eye window of the face scene from series.py's per-frame rows (band c against
the start picture; labels "<arm> s<seed>"). Per arm, the mean over the seeds given (default: all) of band c at frames
8, 24, 48 and 120 (each a mean of 4 frames) and over frames 8-242, then each as a ratio to S on the same seeds.
Listed beside 3x crops; no pass line (RULE-headturn.txt, FACE WINDOWS). Run with python -I."""
import sys

seeds = sys.argv[2].split(",") if len(sys.argv) > 2 else None
arms, lab = {}, None
for ln in open(sys.argv[1]):
    if ln.startswith("  c "):
        arm, seed = lab.rsplit(" ", 1)
        arms.setdefault(arm, {})[seed.lstrip("s")] = [float(v) for v in ln.split()[1:]]
    elif not ln.startswith("  ") and ln.strip() and "=" not in ln and "DONE" not in ln:
        lab = ln.strip()
FR = (8, 24, 48, 120)


def row(c):
    return [sum(c[f:f + 4]) / 4 for f in FR] + [sum(c[8:]) / len(c[8:])]


def mean(arm):
    rows = [row(c) for s, c in arms[arm].items() if seeds is None or s in seeds]
    return [sum(r[i] for r in rows) / len(rows) for i in range(5)] if rows else None


base = mean("S")
print(f"eye window, band c / start picture at frames 8, 24, 48, 120 and the mean of 8-242; seeds {seeds or 'all'}")
for arm in ("S", "F", "X", "A", "B", "L", "R"):
    m = mean(arm) if arm in arms else None
    if m:
        print(f"{arm:3} " + " ".join(f"{v:5.2f}" for v in m) + "   /S " + " ".join(f"{v / b:5.3f}" for v, b in zip(m, base)))
