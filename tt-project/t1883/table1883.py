#!/usr/bin/env python3
"""task 1883: the rows of flickfair1883.py's JSON files as one table.  table1883.py DIR  (prints the table rows)"""
import json
import os
import sys

d = sys.argv[1]
ENC = [("lossless", "no codec loss"), ("crf20", "crf 20 (ours)"), ("crf23", "crf 23"), ("crf23-24threads", "crf 23, 24 thr.")]
SETS = [("both", "still in both"), ("strict", "strict both [blocks]"), ("all", "still in all three"), ("own", "own stillest"),
        ("ref", "fp32's stillest"), ("turned", "the clip's stillest")]
print("a cell: fp32 / clip (clip : fp32) in grey levels of 255 on the same blocks; own stillest: each clip on its own blocks")
print(f"{'encode':<16}{'clip':<6}" + "".join(f"{name:>25}" for _, name in SETS[:4]) + "  | not comparable:"
      + "".join(f"{name:>23}" for _, name in SETS[4:]))
others = {}
for tag, label in ENC:
    path = os.path.join(d, tag + ".json")
    if not os.path.exists(path):
        continue
    j = json.load(open(path))
    for name, row in j["clips"].items():
        if name == j["reference"]:
            continue
        out = f"{label:<16}{name:<6}"
        for i, (key, _) in enumerate(SETS):
            c = row[key]
            if key == "all" and len(j["clips"]) == 2:
                text = "-"
            elif c is None:
                text = "no blocks"
            else:
                text = f"{c['ref']:.3f} / {c['clip']:.3f} ({c['ratio']:.2f})"
                if key == "strict":
                    text += f" [{c['blocks']}]"
            out += ("  |               " if i == 4 else "") + f"{text:>{25 if i < 4 else 23}}"
        print(out)
    for name, r in j.get("others", {}).items():
        others[name] = (label, r, j["clips"])
for name, (label, r, clips) in others.items():
    print(f"{name}, {label}, own stillest (other content, read on its own blocks, frames 24-106 of {r['frames']}): {r['own']:.3f}; "
          + "; ".join(f"{n} {c['own']['clip']:.3f} ({'at or under' if c['own']['clip'] <= r['own'] else 'over'})" for n, c in clips.items()))
