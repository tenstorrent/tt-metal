# Task 1991: python3 rows1991.py <out/<job> folder>: the timed clip of each block, the three-way byte check per cell.
import json, sys, filecmp
from pathlib import Path

d = Path(sys.argv[1])
rows = [json.loads(l) for l in open(d / "rows.jsonl")]
for r in rows:
    if r["row"] in ("failed", "cut"):
        print("PROBLEM", json.dumps(r)[:400])
clips = [r for r in rows if r["row"] == "clip"]
for cell in sorted({r["cell"] for r in clips}):
    t = {r["side"]: r for r in clips if r["cell"] == cell and r["kind"] == "timed"}
    for s in ("off", "on", "zero"):
        r = t.get(s)
        if r:
            print(
                cell,
                s,
                "wall_s",
                r["wall_s"],
                "sha",
                r["sha"],
                "audio",
                r["audio_sha"],
                "misses",
                r["misses"],
                "aiclk",
                r.get("aiclk"),
                "load1",
                r.get("load1", r.get("load")),
                "env",
                r["env"].get("MINIMAX_H3_LCM_DEVICE_STEP"),
            )
    f = {s: d / f"clip-{cell}-{s}-s42.mp4" for s in ("off", "on", "zero")}
    if all(p.exists() for p in f.values()):
        print(
            cell,
            "cmp unset==on:",
            filecmp.cmp(f["off"], f["on"], shallow=False),
            " unset==zero:",
            filecmp.cmp(f["off"], f["zero"], shallow=False),
        )
