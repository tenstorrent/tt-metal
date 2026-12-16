#!/usr/bin/env python3
"""Task 1973: the table over cut1973.py's rows (the cut a server could run).

  python3 cuttable1973.py CUT.jsonl
"""
import os, json, statistics, sys

FULL = len(os.environ.get("LINE1973", "the quick delivery arrives on tuesday morning before the market opens").split()) - 1  # a full line: all its words but one at most
from collections import defaultdict
from pathlib import Path


def med(v):
    return f"{statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})" if v else "-"


def main():
    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: (r["kind"], r["prompt"], r["fwd"], r["seed"]))
    by = defaultdict(lambda: [0, 0])
    bad = []
    print("clip: kept s | line words kept, other words kept | removed s | recipe s | on the cut track: medium line, "
          "medium other, small other, detector s outside | verdict")
    for r in rows:
        c = r.get("check", {})
        ok = (r.get("line_found") and r["kept_hit"] >= FULL and r["kept_other_words"] == 0
              and c.get("medium_line_hit", 0) >= FULL and c.get("medium_other_words", 9) == 0
              and c.get("small_other_words", 9) == 0 and c.get("detector_outside_keep_s", 9) <= 0.15)
        by[r["kind"]][0] += 1
        by[r["kind"]][1] += bool(ok)
        if not ok:
            bad.append(r["tag"])
        keep = " + ".join(f"{a:.2f}-{b:.2f}" for a, b in r.get("keep", []))
        print(f"{r['tag']}: {keep or 'no cut'} | {r.get('kept_hit')}, {r.get('kept_other_words')} | "
              f"{r.get('removed_s')} | {r['seconds'].get('recipe')} | {c.get('medium_line_hit')}, "
              f"{c.get('medium_other_words')}, {c.get('small_other_words')}, {c.get('detector_outside_keep_s')} | "
              f"{'pass' if ok else 'MISS'}" + ("" if ok else f" | medium: '{c.get('medium_text')}' | small: '{c.get('small_text')}'"))
    print("\nclean cut (full line, 0 other words by both models, no detector speech outside), by kind:",
          {k: f"{v[1]} of {v[0]}" for k, v in by.items()}, "| misses:", bad)
    print("seconds a clip, median (min-max):",
          {k: med([r["seconds"][k] for r in rows if k in r["seconds"]]) for k in ("split", "stretch_reads", "pick_and_fade", "recipe")},
          "| stretch reads a clip:", med([float(r["seconds"].get("reads", 0)) for r in rows]),
          "| removed s:", med([float(r.get("removed_s") or 0) for r in rows]))


if __name__ == "__main__":
    main()
