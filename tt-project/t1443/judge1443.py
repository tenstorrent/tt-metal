#!/usr/bin/env python3
"""task 1443: the lines T1-T5 of RULE.txt from the measured rows, each arm against S on the three-seed mean of the 4 s
clips. T6 is the look (diff videos, 2x fur crops, head crops) and T7 the seconds: neither is judged here.
usage: judge1443.py <result folder> <arm>...
Reads rows.jsonl (measure1424.py), tools/luma.jsonl (luma1424.py), tools/bgkept.txt (bgkept.py), head.jsonl
(looks1443.py head), tools/first.txt (first.py: static text and leaves, the measure of task 1417's rows) and
tools/swim.jsonl (swim.py). Same seed, not the same noise: the two-pass recipe draws its start noise at the small size."""
import json
import re
import sys
from pathlib import Path

X, arms = Path(sys.argv[1]), sys.argv[2:]
SEEDS = (44, 42, 43)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip().startswith("{")] if Path(p).exists() else []


rows = {r["name"]: r for r in jl(X / "rows.jsonl") if r["read"] == "whole"}
luma = {r["name"]: r for r in jl(X / "tools/luma.jsonl")}
kept = {r["clip"]: r for r in jl(X / "tools/bgkept.txt")}
headr = {r["name"]: r for r in jl(X / "head.jsonl")}
swim = {r["clip"]: r for r in jl(X / "tools/swim.jsonl")}
first = {}
if (X / "tools/first.txt").exists():
    for l in open(X / "tools/first.txt"):
        g = re.match(r"(\S+)\s.*static text ([\d.]+) leaves ([\d.]+)", l)
        if g:
            first[g.group(1)] = (float(g.group(2)), float(g.group(3)))


def names(arm, s):  # rows name, luma/head name, export file name
    if arm == "S":
        return f"S-ex4-4-srv-s{s}", f"S-s{s}", f"S-ex4-4-srv-s{s}.mp4"
    return f"{arm}-ex4-4-dev-s{s}", f"{arm}-s{s}", f"P-ex4-4-{arm}-s{s}.mp4"


def vals(arm, get):
    out = []
    for s in SEEDS:
        try:
            out.append(float(get(*names(arm, s))))
        except (KeyError, TypeError):
            out.append(None)
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(v):
    return " / ".join("-" if x is None else "%.4g" % x for x in v)


MEAS = [
    ("d8", lambda a, b, c: rows[a]["d8"]), ("d24", lambda a, b, c: rows[a]["d24"]), ("d96", lambda a, b, c: rows[a]["d96"]),
    ("sign", lambda a, b, c: rows[a]["sign"]), ("leaves", lambda a, b, c: rows[a]["leaves"]),
    ("y0", lambda a, b, c: luma[b]["y0"]), ("y8", lambda a, b, c: luma[b]["y8"]),
    ("y24", lambda a, b, c: luma[b]["y24"]), ("y96", lambda a, b, c: luma[b]["y96"]),
    ("kept_min", lambda a, b, c: kept[c]["kept_min"]), ("D", lambda a, b, c: headr[b]["D"]),
    ("D48", lambda a, b, c: headr[b]["D48"]),
    ("text(first.py)", lambda a, b, c: first[c][0]), ("leaves(first.py)", lambda a, b, c: first[c][1]),
    ("cam_px_s", lambda a, b, c: swim[c]["cam_px_s"]), ("zoom_pct_s", lambda a, b, c: swim[c]["zoom_pct_s"]),
    ("psnr~S", lambda a, b, c: rows[a + "~S"]["psnr"]), ("pcc~S", lambda a, b, c: rows[a + "~S"]["pcc"]),
]
print("Same seed, not the same noise (the two-pass recipe draws its start noise at the small size). Seeds 44 / 42 / 43.")
tab = {}
for arm in ["S"] + arms:
    for k, get in MEAS:
        v = vals(arm, get)
        tab[arm, k] = (v, mean(v) if None not in v else None)
        print("%-6s %-17s %-32s mean %s" % (arm, k, fmt(v), "-" if tab[arm, k][1] is None else "%.4g" % tab[arm, k][1]))
for arm in arms:
    S = lambda k: tab["S", k][1]
    A = lambda k: tab[arm, k][1]
    if any(A(k) is None or S(k) is None for k in ("d8", "d24", "d96", "sign", "leaves", "y0", "y8", "y24", "y96", "kept_min", "D", "D48")):
        print(f"{arm}: a measure is missing on a seed: no line is judged")
        continue
    dd = {k: A(k) - S(k) for k in ("d8", "d24", "d96")}
    t1 = all(v > -0.10 for v in dd.values()) and dd["d24"] > 0
    fl = {k: 100 * (A(k) / S(k) - 1) for k in ("sign", "leaves")}
    t2 = all(v <= -3 for v in fl.values())
    lu = {k: A(k) - S(k) for k in ("y0", "y8", "y24", "y96")}
    t3 = all(abs(v) <= 1 for v in lu.values())
    t4 = A("kept_min") >= S("kept_min") - 0.02
    t5 = A("D") <= S("D") and A("D48") <= S("D48")  # the 24 px search stops at its edge on old Eros: both searches
    w = lambda ok: "HOLDS" if ok else "MISSES"
    print(f"{arm} T1 {w(t1)}: fur detail arm - S at frames 8 / 24 / 96 = " + " / ".join("%+.3f" % dd[k] for k in dd))
    print(f"{arm} T2 {w(t2)}: still-window flicker arm against S, sign %+.1f %%, leaves %+.1f %%" % (fl["sign"], fl["leaves"]))
    print(f"{arm} T3 {w(t3)}: luma arm - S at frames 0 / 8 / 24 / 96 = " + " / ".join("%+.2f" % lu[k] for k in lu))
    print(f"{arm} T4 {w(t4)}: kept_min %.3f against S %.3f" % (A("kept_min"), S("kept_min")))
    print(f"{arm} T5 {w(t5)}: head dip D %.2f px against S %.2f px (per seed {fmt(tab[arm, 'D'][0])} against {fmt(tab['S', 'D'][0])}); searched 48 px: %.2f against %.2f" % (A("D"), S("D"), A("D48"), S("D48")))
    print(f"{arm} T1-T5: {'all hold; T6 is the look' if all((t1, t2, t3, t4, t5)) else 'a line misses'}")
