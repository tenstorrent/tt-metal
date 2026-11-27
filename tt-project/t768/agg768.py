#!/usr/bin/env python
"""t768: tables from rows.jsonl (order768.py). Usage: agg768.py [rows.jsonl]"""
import json
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t768/rows.jsonl"
rows = [json.loads(line) for line in open(path)]
ORDERS = ["raster", "c444", "c248", "c188", "c842", "hilbert", "sem", "sem0"]
LABEL = {"f243": "10 s", "f158": "6 s"}
by = defaultdict(dict)  # (clip, dump) -> order -> row
for r in rows:
    by[(r["clip"], r["dump"])][r["order"]] = r


def mean(xs):
    return sum(xs) / len(xs)


for clip in ("f243", "f158"):
    dumps = sorted(d for c, d in by if c == clip)
    if not dumps:
        continue
    print(f"\n### {LABEL[clip]} ({clip}), mean of {len(dumps)} dumps: " + ", ".join(d[14:] for d in dumps))
    print(
        "| order | density tau 1.0 | error tau 1.0 | lost mass tau 1.0 | density at raster's error | change | range over dumps"
        " | kept run | (Q block, K piece) pairs skipped | K pieces no Q block of a shard keeps (per head / all 14 heads)"
        " | kept blocks per used piece |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for o in ORDERS:
        rs = [(by[(clip, d)][o], by[(clip, d)]["raster"]) for d in dumps if o in by[(clip, d)]]
        if not rs:
            continue
        ch = [r["dens_eq"] / b["dens_eq"] - 1 for r, b in rs]
        m = lambda key: mean([r[key] for r, _ in rs])
        print(
            f"| {o} | {m('dens_tau1'):.3f} | {m('err_tau1'):.3f} | {m('lost_tau1'):.3f} | {m('dens_eq'):.3f} |"
            f" {mean(ch):+.1%} | {min(ch):+.1%} .. {max(ch):+.1%} | {m('run_eq'):.2f} | {m('pair_skip_eq'):.1%} |"
            f" {m('unused_head_eq'):.1%} / {m('unused_all_eq'):.1%} | {m('kept_per_used_eq'):.2f} |"
        )
    print(f"\nPer dump, density at raster's error (raster value, then each order's change):")
    for d in dumps:
        b = by[(clip, d)]["raster"]
        print(
            f"- {d[14:]}: raster {b['dens_eq']:.3f}; "
            + ", ".join(f"{o} {by[(clip, d)][o]['dens_eq'] / b['dens_eq'] - 1:+.1%}" for o in ORDERS[1:] if o in by[(clip, d)])
        )
