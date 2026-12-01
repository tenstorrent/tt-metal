#!/usr/bin/env python3
"""t1086: the speed lines of the job folder, for the chain's note (no quality here).

  python3 -I note1086.py <job out folder>

One part a cell: the clips kept, the seconds of the full request (mean, min-max), the seconds of each forward (mean
over the cell's clips) and the attention mode every forward ran in, read from each clip's own record.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main(out):
    p = Path(out) / "results.jsonl"
    last = {}
    for line in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(line)
        if r.get("kept") and "error" not in r:
            last[r["name"]] = r
    cells = defaultdict(list)
    for r in last.values():
        cells[r["cell"]].append(r)
    parts = []
    for cell, rs in cells.items():
        t = [r["render_s"] for r in rs]
        n = min(len(r["step_s"]) for r in rs)
        steps = [sum(r["step_s"][i] for r in rs) / len(rs) for i in range(n)]
        ran = sorted({r.get("pattern_ran", "?") for r in rs})
        parts.append(
            f"{cell}: {len(rs)} of 3 clips, request {sum(t) / len(t):.2f} s ({min(t):.2f}-{max(t):.2f}), forwards "
            + " / ".join(f"{s:.2f}" for s in steps)
            + f" s, ran {','.join(ran)}"
        )
    print("; ".join(parts) if parts else "no clip kept yet")


if __name__ == "__main__":
    main(sys.argv[1])
