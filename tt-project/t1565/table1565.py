#!/usr/bin/env python
"""t1565: tables over the JSONs of recompute1565.py. `table1565.py DIR [arms...]` prints per cell and seed the
rows of the named arms (default: the summary per cell: changed or not, and the ranges of each arm)."""
import glob
import json
import sys

CELLS = [(s, "1344x768") for s in (10, 5, 4, 6, 8, 15)] + [(s, "768x768") for s in (4, 8, 10, 15)]
SEEDS = (42, 43, 44)


def load(folder):
    return {(r["name"]): r for r in (json.load(open(p)) for p in sorted(glob.glob(f"{folder}/*.json")))}


def fmt(values):
    return " ".join(f"{v:.3f}" for v in values)


def main(folder, *arms):
    records = load(folder)
    unchanged = changed = 0
    for sec, size in CELLS:
        rows = [records.get(f"ex4s-{sec}-{size}-s{seed}") for seed in SEEDS]
        if None in rows:
            print(f"{sec} s {size}: missing")
            continue
        at = rows[0]["at"]
        # changed = the tip's trim gives other values at the read frames (3 decimals) than 7a06b31c's
        moved = [max(abs(a - b) for a, b in zip(r["rows"]["old"], r["rows"]["new"])) for r in rows]
        cell_changed = any(m >= 0.0015 for m in moved)
        changed += cell_changed
        unchanged += not cell_changed
        stored = [r.get("stored_on_equals_old_replay") for r in rows]
        fired = [bool(r["logs"]["new"]) for r in rows]
        print(f"{sec} s {size}: {'CHANGED' if cell_changed else 'unchanged'}  frames {at}  max |new-old| at read frames "
              f"{max(moved):.4f}  whole-clip max {max(max(abs(a - b) for a, b in zip(r['curves']['old'], r['curves']['new'])) for r in rows):.4f}"
              f"  bytes equal {[r['new_equals_old'] for r in rows]}  stored on == old replay {stored}  new trim log {fired}")
        if arms:
            for seed, r in zip(SEEDS, rows):
                for arm in arms:
                    print(f"    s{seed} {arm:9s} {fmt(r['rows'][arm])}")
        else:
            for arm in ("off", "old", "new", "off+hold", "off+exp", "new+hold", "new+exp", "old+exp"):
                per_frame = list(zip(*(r["rows"][arm] for r in rows)))
                print(f"    {arm:9s} " + "  ".join(f"{min(v):.3f}-{max(v):.3f}" for v in per_frame))
    print(f"cells unchanged {unchanged}, changed {changed}")


if __name__ == "__main__":
    main(*sys.argv[1:])
