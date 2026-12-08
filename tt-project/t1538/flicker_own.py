"""Task 1538: the still-region flicker of each clip on its own still pixels, beside the rule's reading.

RULE.txt line 5 reads every arm on the 10% of pixels that move least in the as-served clip (rows.json,
still_flicker). An arm whose framing differs from as served has moving content under that mask, so this adds, as
context only, the same measure on the 10% of pixels that move least in the arm's own clip. Line 5 is not re-judged.
Usage: flicker_own.py OUT_DIR ARMS   Writes OUT_DIR/flicker-own.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

import measure1534 as m


def main():
    out, arms = Path(sys.argv[1]), sys.argv[2].split(",")
    rows = {}
    for clip, (start_name, end_name) in m.CLIPS.items():
        start, end = m.picture(start_name, True), m.picture(end_name, False)
        served_still = None
        for arm in arms:
            _, body_change = m.clip_rows(m.luma(m.video(out / f"{arm}-{clip}.mp4")), start, end)
            mean_change = body_change.mean(0)
            own_still = mean_change <= np.percentile(mean_change, 10)
            if served_still is None:
                served_still = own_still
            rows[f"{arm}-{clip}"] = {
                "on_served_mask": round(float(body_change[:, served_still].mean()), 4),
                "on_own_mask": round(float(body_change[:, own_still].mean()), 4),
                "served_mask_p50_p99_max": [
                    round(float(v), 4) for v in np.percentile(mean_change[served_still], [50, 99, 100])
                ],
            }
            print(f"{arm}-{clip}", json.dumps(rows[f"{arm}-{clip}"]))
    (out / "flicker-own.json").write_text(json.dumps(rows, indent=1))


main()
