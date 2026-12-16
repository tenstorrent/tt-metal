#!/usr/bin/env python3
"""Task 1973: the per-clip lines of the 'ROWS extra words' notes, from rows1973.jsonl and seg1973.jsonl.

  python3 notes1973.py voice|plain
"""
import json, sys
from pathlib import Path

here = Path(__file__).resolve().parent
words = {json.loads(l)["tag"]: json.loads(l) for l in (here / "rows1973.jsonl").read_text().splitlines() if l.strip()}
seg = {json.loads(l)["tag"]: json.loads(l) for l in (here / "seg1973.jsonl").read_text().splitlines() if l.strip()}
kind = sys.argv[1]
last = None
for tag, s in seg.items():
    if s["kind"] != kind:
        continue
    w = words[tag]
    g = f"{s['prompt']} prompt, {s['fwd']} forwards"
    if g != last:
        print(f"{g}:")
        last = g
    ls = s["line_stretches"]
    out = f"- seed {s['seed']}: line {ls[0][0]:.1f}-{ls[-1][1]:.1f} s"
    n = w["n_before"] + w["n_after"]
    txt = (w["extra_before"] + " " + w["extra_after"]).strip()
    oth = [o for o in s["other_stretches"] if o["kind"] == "voice"]
    if oth:
        where = "before" if oth[0]["b"] <= ls[0][0] + 0.01 else "after"
        out += f"; {where}, {oth[0]['a']:.1f}-{oth[-1]['b']:.1f} s: "
        if n:
            out += f"'{txt}' ({n})"
        else:
            out += "0 words in the full read; read alone: '" + " ".join(o["text"] for o in oth) + "'"
    elif n:
        sp = w["before_span_s"] or w["after_span_s"]
        out += f"; no pause, {'before' if w['n_before'] else 'after'} at {sp[0]:.1f}-{sp[1]:.1f} s: '{txt}' ({n})"
    else:
        out += "; 0 words in the full read; the line's first words are said twice (stretches " + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in ls) + ")"
    print(out)
