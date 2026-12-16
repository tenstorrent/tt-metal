#!/usr/bin/env python3
"""Task 1973: the table over refwords1973.py's rows.

  python3 reftable1973.py REF.jsonl [--words]
"""
import json, sys
from collections import defaultdict
from pathlib import Path


def main():
    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    models = list(dict.fromkeys(r["model"] for r in rows))
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["fwd"], r["file"], r["kind"], r["prompt"])][r["model"]].append(r)
    print("group (forwards, file, kind, prompt) | per model: reference-sample words per clip as content+small by seed; "
          "clips with any; content / small sum; extra words; reference words per 100 extra words")
    tot = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # clips, clips with any, content, small, extra content, extra small
    for g in sorted(groups):
        print(f"{g[0]} fwd {g[1]} {g[2]} {g[3]}:")
        for m in models:
            rs = sorted(groups[g][m], key=lambda r: r["seed"])
            c, s = sum(len(r["ref_content"]) for r in rs), sum(len(r["ref_small"]) for r in rs)
            ex = sum(r["n_extra"] for r in rs)
            anyc = sum(1 for r in rs if r["ref_content"] or r["ref_small"])
            per = " ".join(f"s{r['seed']}:{len(r['ref_content'])}+{len(r['ref_small'])}" for r in rs)
            print(f"  {m}: {per} | {anyc} of {len(rs)} | {c} / {s} | {ex} | {100 * (c + s) / ex:.1f}" if ex else f"  {m}: {per} | 0 of {len(rs)} | 0 / 0 | 0 | -")
            t = tot[(g[0], g[1], g[2], m)]
            for i, v in enumerate((len(rs), anyc, c, s, sum(r["extra_content"] for r in rs), sum(r["extra_small"] for r in rs))):
                t[i] += v
    print("\ntotals (forwards, file, kind) per model: clips with any of clips | content words (per 100 extra content words) | "
          "small words (per 100 extra small words)")
    for k in sorted(tot):
        n, a, c, s, ec, es = tot[k]
        print(f"{k[0]} fwd {k[1]} {k[2]} {k[3]}: {a} of {n} | {c} ({100 * c / ec:.1f}) of {ec} | {s} ({100 * s / es:.1f}) of {es}"
              if ec and es else f"{k[0]} fwd {k[1]} {k[2]} {k[3]}: {a} of {n} | {c} of {ec} | {s} of {es}")
    if "--words" in sys.argv:
        print("\ncontent words of the reference sample, with their start s:")
        for r in rows:
            if r["ref_content"]:
                print(f"  {r['model']} {r['tag']}: {r['ref_content']} | '{r['text']}'")


if __name__ == "__main__":
    main()
