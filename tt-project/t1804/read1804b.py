# t1804 added read (CPU, on the box, nice 19), written 17:23 PST 12-13 AFTER the first look (the three grids and two full-size frames), so it is no part of the rule
# (RULE-noanchor.txt) and has no line: where the luma of a frame sits, not only its mean. A clip that is dimmed keeps
# its scene and loses its bright end (p99 falls); a clip of a darker scene at normal exposure keeps its bright end.
# Luma percentiles (full range levels, 16-pixel border left out) at the look frames and over frames 60-180 (every 8th).
# Usage: read1804b.py <t1804 out dir> <t1789 out/lx-st dir>      Writes <out>/read/spread.json and spread.md.
import json
import sys
from pathlib import Path

import numpy as np

OUT, P1789 = Path(sys.argv[1]), Path(sys.argv[2])
W, H, M = 1344, 768, 16
SEEDS = (42, 43, 44)
LOOK = (0, 8, 24, 60, 120, 180, 235)
ARMS = {"tw": P1789 / "fl", "st4": P1789 / "ref", "noanc": OUT / "noanc"}
NAMES = {"tw": "twin", "st4": "sheet + start", "noanc": "sheet only"}
PCT = (1, 50, 99)


def clip(arm, seed):
    p = ARMS[arm] / f"s{seed}"
    a = np.memmap(p / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def pct(y):
    v = (np.percentile(y[M:H - M, M:W - M], PCT) - 16.0) * (255.0 / 219.0)
    return [round(float(x), 1) for x in v]


def main():
    res = {}
    for seed in SEEDS:
        for arm in ARMS:
            fr = clip(arm, seed)
            at = {f: pct(fr[f]) for f in LOOK}
            mid = np.array([pct(fr[f]) for f in range(60, 181, 8)]).mean(axis=0)
            res[f"{arm}-s{seed}"] = {"at": at, "mid": [round(float(x), 1) for x in mid]}
            print(f"SPREAD {arm} s{seed}: mid p1/p50/p99 {' / '.join(f'{x:.1f}' for x in mid)} | f0 {at[0]} | f120 {at[120]}")
    rd = OUT / "read"
    (rd / "spread.json").write_text(json.dumps(res, indent=1))
    md = ["added read, written after the look, no line: luma p1 / p50 / p99 (levels, full range), mean over frames 60-180 (every 8th)", "",
          "| seed | twin p1 / p50 / p99 | sheet + start p1 / p50 / p99 | sheet only p1 / p50 / p99 | p99 at frame 0: twin / sheet + start / sheet only | p99 at frame 120: twin / sheet + start / sheet only |",
          "|---|---|---|---|---|---|"]
    for s in SEEDS:
        g = lambda a: res[f"{a}-s{s}"]  # noqa: E731
        md.append(f"| {s} | " + " | ".join(" / ".join(f"{x:.1f}" for x in g(a)["mid"]) for a in ARMS)
                  + f" | {' / '.join(str(g(a)['at'][0][2]) for a in ARMS)} | {' / '.join(str(g(a)['at'][120][2]) for a in ARMS)} |")
    (rd / "spread.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("SPREAD t1804 done")


main()
