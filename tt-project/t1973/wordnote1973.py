#!/usr/bin/env python3
"""Task 1973: per-word start times of the extra words (Whisper medium), one line a clip, for a note.

  python3 wordnote1973.py ROWS.jsonl   (the full rows of words1973.py)
"""
import json, sys
from pathlib import Path

rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
rows.sort(key=lambda r: (r["prompt"], r["fwd"], r["seed"]))
n = 0
for r in rows:
    if "line_span" not in r:
        print(f"{r['prompt']} f{r['fwd']} s{r['seed']}: no line found")
        continue
    t0, t1 = r["line_span"]
    parts = []
    for name, ws in (("before", r["extra_before"]), ("after", r["extra_after"])):
        if ws:
            n += len(ws)
            parts.append(name + ": " + " ".join(f"{w[0]} {w[1]:.1f}" for w in ws) + f" (ends {ws[-1][2]:.1f})")
    print(f"{r['prompt']} f{r['fwd']} s{r['seed']}: line {t0:.1f}-{t1:.1f}; " + ("; ".join(parts) if parts else "no extra word written"))
print(f"# {n} extra words in {len(rows)} clips", file=sys.stderr)
