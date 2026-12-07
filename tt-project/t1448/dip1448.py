#!/usr/bin/env python3
"""dip1448.py SERIES.txt [SERIES.txt ...]: the head-turn row of RULE-headturn.txt on series.py's per-frame band c
(sharp-chili/series.py with QUILL=<window> FRS=0-242; labels "<arm> s<seed>"). For each clip
d[f] = mean(c[f:f+4]) / mean(c[f+4:f+12]) - 1; the head-move dip is the lowest d[f] with f in 48..64, the blink dip
the lowest with f in 116..132. Prints one line per arm with each seed's dips and the mean over its seeds, then a
JSON line. Only between arms of one request from the same noise, always beside 2x eye crops. Run with python -I."""
import json
import sys

arms = {}
for path in sys.argv[1:]:
    lab = None
    for ln in open(path):
        if ln.startswith("  c "):
            arm, seed = lab.rsplit(" ", 1)
            arms.setdefault(arm, {})[seed] = [float(v) for v in ln.split()[1:]]
        elif not ln.startswith("  ") and ln.strip() and "=" not in ln and "DONE" not in ln:
            lab = ln.strip()
out = {}
for arm, seeds in arms.items():
    parts, mv, bl = [], [], []
    for seed, c in seeds.items():
        d = {f: (sum(c[f:f + 4]) / 4) / (sum(c[f + 4:f + 12]) / 8) - 1 for f in range(8, len(c) - 12)}
        fm = min(range(48, 65), key=d.get)
        fb = min(range(116, 133), key=d.get)
        mv.append(100 * d[fm])
        bl.append(100 * d[fb])
        parts.append(f"{seed} move {100 * d[fm]:+5.1f} % at {fm}, blink {100 * d[fb]:+5.1f} % at {fb}")
        out.setdefault(arm, {})[seed] = {"move": round(100 * d[fm], 2), "move_at": fm, "blink": round(100 * d[fb], 2), "blink_at": fb}
    out[arm]["mean_move"] = round(sum(mv) / len(mv), 2)
    out[arm]["mean_blink"] = round(sum(bl) / len(bl), 2)
    print(f"{arm:6s} " + " | ".join(parts) + f" | mean move {sum(mv) / len(mv):+.1f} %, blink {sum(bl) / len(bl):+.1f} % (n={len(mv)})")
print("JSON " + json.dumps(out))
