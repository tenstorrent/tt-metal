#!/usr/bin/env python3
"""Task 1973: Whisper base and tiny against medium as the line finder (small1973.py's rows).

  python3 smalltable1973.py SMALL.jsonl
"""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path


def main():
    by = defaultdict(list)
    for l in Path(sys.argv[1]).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            by[r["model"]].append(r)
    print("model: clips | seconds a clip median (min-max) | line found (7+ of 11) | full line (11 of 11) | start edge within "
          "0.3 s of medium | end edge within 0.3 s | clips where a cut at its edges keeps a medium extra word | clips where it clips the line (0.2 s or more)")
    for m, rs in by.items():
        sec = [r["seconds"] for r in rs]
        found = [r for r in rs if r.get("line_span")]
        ds = [abs(r["d_start"]) for r in found if r.get("d_start") is not None]
        de = [abs(r["d_end"]) for r in found if r.get("d_end") is not None]
        kept = [r["tag"] for r in found if r.get("extra_kept")]
        clip = [r["tag"] for r in found if (r.get("line_clipped_s") or 0) >= 0.2]
        print(f"{m}: {len(rs)} | {statistics.median(sec):.2f} ({min(sec)}-{max(sec)}) | {len(found)} | "
              f"{sum(1 for r in found if r.get('line_hit') == 11)} | {sum(1 for d in ds if d <= 0.3)} of {len(ds)} | "
              f"{sum(1 for d in de if d <= 0.3)} of {len(de)} | {len(kept)} {kept[:6]} | {len(clip)} {clip[:6]}")
        miss = [r["tag"] for r in rs if not r.get("line_span")]
        if miss:
            print(f"  no line: {miss}")


if __name__ == "__main__":
    main()
