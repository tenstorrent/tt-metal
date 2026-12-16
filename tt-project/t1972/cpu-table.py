"""Task 1972: the CPU read's table from cpu-read/*.jsonl (task 1965's clips, switch off and on, seeds 42-44).
Rule (NOTES.md, written before a clip was opened): per measure, on is not worse than off by more than off's own
seed-to-seed spread (max - min over the seeds). Worse: more flicker, a luma offset further from the picture, less detail.
"""

import json
import sys
from pathlib import Path

D = Path(__file__).parent / "cpu-read"
rows = {}
for name in ("still_flicker", "first_frames", "picture_offsets"):
    for line in (D / f"{name}.jsonl").read_text().splitlines():
        r = json.loads(line)
        arm, seed = Path(r["clip"]).stem.split("-s")
        rows[name, arm, int(seed)] = r
SEEDS = (42, 43, 44)
FRAMES = (0, 8, 24, 120)


def value(measure, arm, seed):
    kind, _, frame = measure.partition("@")
    if kind == "flicker":
        return rows["still_flicker", arm, seed]["flicker"]
    r = rows["picture_offsets", arm, seed]
    return r[kind][r["frames"].index(int(frame))]


WORSE = {"flicker": lambda v: v, "luma": abs, "detail": lambda v: -v}
print("luma lines are read on raw clips; the serving host corrects them for users")
print("| measure | off 42 / 43 / 44 | on 42 / 43 / 44 | off's spread | on worse by (max) | verdict |")
print("|---|---|---|---|---|---|")
miss = []
for measure in ["flicker"] + [f"{k}@{f}" for k in ("luma", "detail") for f in FRAMES]:
    off = [value(measure, "off", s) for s in SEEDS]
    on = [value(measure, "on", s) for s in SEEDS]
    worse = WORSE[measure.partition("@")[0]]
    spread = max(off) - min(off)
    by = max(worse(b) - worse(a) for a, b in zip(off, on))
    ok = by <= spread
    if not ok:
        miss.append(measure)
    fmt = lambda vs: " / ".join(f"{v:.3f}" for v in vs)
    print(f"| {measure} | {fmt(off)} | {fmt(on)} | {spread:.3f} | {by:+.3f} | {'holds' if ok else 'MISS'} |")
print("first-frames luma step from frame 0 (grey levels), off then on per seed:")
for f in ("8", "24", "120"):
    print(
        f"  frame {f}: "
        + ", ".join(
            f"{rows['first_frames', 'off', s]['luma_delta'][f]:+.2f} / {rows['first_frames', 'on', s]['luma_delta'][f]:+.2f}"
            for s in SEEDS
        )
    )
print("MISS: " + ", ".join(miss) if miss else "all lines hold")
sys.exit(1 if miss else 0)
