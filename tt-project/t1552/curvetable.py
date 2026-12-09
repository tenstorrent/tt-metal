"""Prints curve1552.py's rows per shape: per frame, the three seeds' values (still-showing blocks) and their max/min.
Usage: curvetable.py curves.json [on|off|whole_on|whole_off] [frames,comma]"""
import json
import sys

rows = json.load(open(sys.argv[1]))
key = sys.argv[2] if len(sys.argv) > 2 else "on"
pick = {int(k) for k in sys.argv[3].split(",")} if len(sys.argv) > 3 else None
shapes = {}
for row in rows:
    shapes.setdefault((row["seconds"], row["width"], row["height"]), []).append(row)
for (seconds, w, h), group in shapes.items():
    print(f"{seconds} s {w}x{h} [{key}] frame: s42 s43 s44 (share) max/min")
    for i, k in enumerate(group[0]["at"]):
        if pick and k not in pick and k != group[0]["at"][-1]:
            continue
        values = [g[key][i] for g in group]
        shares = "/".join(f"{g['share'][i]:.2f}" for g in group)
        spread = max(values) / min(values) if all(values) else float("nan")
        print(
            f"  {k:4d}: "
            + " ".join("  nan " if v is None else f"{v:.4f}" for v in values)
            + f" ({shares}) {spread:.4f}"
        )
