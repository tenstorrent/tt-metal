#!/usr/bin/env python3
"""bgx1971.py CELL [CELL...]: the background swim ratio (on / off a seed) of read/<cell>/rows-<cell>.jsonl of task 1971,
one line a cell, and which seeds are past the bar 1.25 (a seed past it is a swim-line miss: message id 6938)."""
import json, re, sys

D = "/home/smarton/fasth3/data/t1971/read"
BAR = 1.25
rc = 0
for cell in sys.argv[1:]:
    rows = []
    try:
        for line in open(f"{D}/{cell}/rows-{cell}.jsonl"):
            r = json.loads(line)
            m = re.search(r"s(\d+)", str(r.get("tag", "")) + " " + str(r.get("pair", "")))
            bg = r.get("bg") or {}
            rows.append((int(m.group(1)) if m else -1, bg.get("ratio_mean"), bg.get("valid")))
    except OSError as e:
        print(f"{cell}: no rows ({e})")
        rc = 1
        continue
    rows.sort()
    past = [s for s, v, _ in rows if v is not None and v > BAR]
    bad = [s for s, v, ok in rows if v is None or ok is False]
    print(f"{cell}: seeds {' '.join(str(s) for s, _, _ in rows)}: ratio "
          + " ".join("none" if v is None else f"{v:.3f}" for _, v, _ in rows)
          + f"; past {BAR}: {past if past else 'none'}" + (f"; not valid: {bad}" if bad else ""))
sys.exit(rc)
