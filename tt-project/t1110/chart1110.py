#!/usr/bin/env python3
"""t1110: the table of clips (the length chart, then the reference beside its device clip).

    chart1110.py ROWS.tsv BGKEPT.jsonl > table

ROWS.tsv, one clip a line, tab separated (written by hand after the stills were read by RULE.txt):
    clip.mp4  where it ran  attention  length  size  seed  forwards  export  stills 50%  stills 100%  strip
The stills columns hold kept, repainted or unclear. This script adds the bgkept numbers of the clip (looked up by file
name), their band (RULE.txt: kept_min >= 0.60 kept, < 0.40 repainted, between says nothing) and the clip's line by the
rule (repaints when 50% or 100% reads repainted, keeps when both read kept, else unclear).
"""
import json
import sys

READS = ("kept", "repainted", "unclear")


def band(kept_min):
    return "kept" if kept_min >= 0.60 else "repainted" if kept_min < 0.40 else "says nothing"


def by_rule(r50, r100):
    if "repainted" in (r50, r100):
        return "repaints"
    return "keeps" if (r50, r100) == ("kept", "kept") else "unclear"


def main():
    rows_file, bg_file = sys.argv[1:3]
    bg = {}
    for line in open(bg_file):
        if line.strip():
            d = json.loads(line)
            bg[d["clip"]] = d  # the last line of a clip wins
    head = ["clip", "ran on", "attention", "length", "size", "seed", "forwards", "export", "kept_25", "kept_50", "kept_75",
            "kept_100", "kept_min", "bgkept band", "stills 50%", "stills 100%", "by the rule", "strip"]
    table = [head]
    for line in open(rows_file):
        if not line.strip() or line.startswith("#"):
            continue
        clip, where, attention, length, size, seed, forwards, export, r50, r100, strip = line.rstrip("\n").split("\t")
        assert r50 in READS and r100 in READS, line
        d = bg[clip.split("/")[-1]]
        table.append([clip.split("/")[-1], where, attention, length, size, seed, forwards, export]
                     + [f"{d[k]:.3f}" for k in ("kept_25", "kept_50", "kept_75", "kept_100", "kept_min")]
                     + [band(d["kept_min"]), r50, r100, by_rule(r50, r100), strip])
    widths = [max(len(r[i]) for r in table) for i in range(len(head))]
    for r in table:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


if __name__ == "__main__":
    main()
