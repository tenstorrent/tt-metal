#!/usr/bin/env python3
"""digest1448.py R: one short line per arm of the face read (postface1448.sh), for the note: the rule's lines on the
two-seed means (rows-s44-42.json, grain.json = seeds 44, 42), then the all-seed means. Ratios are arm / S.
F1 cheek and F2 mouth hold at >= 0.95 at each of frames 8/24/48/120; FG <= 1.10; FC 0.99-1.01. Run with python -I."""
import json
import os
import sys

R = sys.argv[1]
FR = (8, 24, 48, 120)
ORDER = ("S", "F", "X", "A", "B", "L", "R")


def f(x, fmt="{:.3f}"):
    return "-" if x is None else fmt.format(x)


def div(a, b):
    return None if a is None or not b else a / b


def block(rows_file, grain_file, title):
    rows = json.load(open(os.path.join(R, rows_file)))
    grain = json.load(open(os.path.join(R, grain_file)))["arms"]
    S, gs = rows["S"], grain["S"]["mean"]
    print(title)
    for a in ORDER:
        if a not in rows:
            continue
        r, g = rows[a], grain.get(a, {}).get("mean", {})
        out = [f"{a} n{r['n']}"]
        for w in ("cheek", "mouth"):
            q = [div(r.get(f"{w}_d{x}"), S.get(f"{w}_d{x}")) for x in FR]
            ok = "-" if None in q else ("hold" if min(q) >= 0.95 else "MISS")
            mean = None if None in q else sum(q) / 4
            out.append(f"{w} " + " ".join(f(x) for x in q) + f" mean {f(mean)} {ok} flk {f(r.get(f'{w}_flicker'))}"
                       + (f" (S detail {' '.join(f(S.get(f'{w}_d{x}'), '{:.2f}') for x in FR)})" if a == "S" else ""))
        G, c = r.get("G"), r.get("C") or [None]
        out.append(f"G {f(G)} {'-' if G is None else ('hold' if G <= 1.10 else 'MISS')} sd {f(r.get('e_sd'))}")
        out.append("C " + " ".join(f(x) for x in c)
                   + f" {'-' if None in c else ('hold' if all(0.99 <= x <= 1.01 for x in c) else 'MISS')}")
        if g:
            out.append(f"wall grain/S {f(div(g.get('e_leaves'), gs.get('e_leaves')))} "
                       f"mouth grain/S {f(div(g.get('e_sign'), gs.get('e_sign')))} "
                       f"cheek grain/pic mov {f(g.get('e_mov_pic'))} still {f(g.get('e_still_pic'))} "
                       f"still/S {f(g.get('e_still_vs_base'))} residue mov {f(g.get('r_mov'))} "
                       f"eye overshoot/pic {f(g.get('ov_eyes'))} sat/pic f8 {f(g.get('sat8_pic'))} f120 {f(g.get('sat120_pic'))}")
        print(" | ".join(out))


block("rows-s44-42.json", "grain.json", "RULE ROWS, two-seed means (44, 42)")
block("rows-all-seeds.json", "grain-all-seeds.json", "ALL SEEDS (44, 42, 43; R has 44, 42)")
