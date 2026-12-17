#!/usr/bin/env python3
"""t2019 (flkframes1971.py, unchanged but for the tools folder): per-frame terms of the still-pixel flicker line ('flicker h3 (own mask)') of a same-noise pair.

h3_clip_measures.still_flicker(y, 16) is the mean, over every 4th frame n from 24, of mean |frame n+1 - frame n| on
the clip's own still mask. This prints those terms for both clips (and every frame step from 24, not only each 4th),
their difference right minus left, and the frame where the difference is largest.

usage: flkframes2019.py LEFT.mp4 RIGHT.mp4 OUT.json [--tools DIR with h3_clip_measures.py]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
tools = sys.argv[sys.argv.index("--tools") + 1] if "--tools" in sys.argv else str(HERE / "h3tools")
sys.path.insert(0, tools)
import h3_clip_measures as m  # noqa: E402


def terms(clip):
    w, h, _ = m.probe(clip)
    y = m.trim(m.read_luma(clip, None, (w, h)), 16, None)[0]
    still = m.still_mask(y)
    every = {i: float(np.abs(y[i + 1] - y[i])[still].mean()) for i in range(24, len(y) - 1)}
    line = float(np.mean([every[i] for i in range(24, len(y) - 1, 4)]))
    return {"clip": str(clip), "frames": len(y), "still_share": float(still.mean()), "line": line, "every": every}


left, right, out = sys.argv[1], sys.argv[2], sys.argv[3]
a, b = terms(left), terms(right)
n = min(a["frames"], b["frames"])
diff = {i: b["every"][i] - a["every"][i] for i in range(24, n - 1)}
used = {i: diff[i] for i in range(24, n - 1, 4)}
worst = max(diff, key=diff.get)
worst_used = max(used, key=used.get)
rec = {
    "left": a,
    "right": b,
    "diff_right_minus_left": diff,
    "line_left": round(a["line"], 4),
    "line_right": round(b["line"], 4),
    "line_diff": round(b["line"] - a["line"], 4),
    "worst_step_any": {"frame": worst, "left": a["every"][worst], "right": b["every"][worst], "diff": diff[worst]},
    "worst_step_of_the_line": {
        "frame": worst_used,
        "left": a["every"][worst_used],
        "right": b["every"][worst_used],
        "diff": used[worst_used],
    },
    "note": "frame n means the step from frame n to n+1 (0-based); the line uses every 4th n from 24",
}
Path(out).write_text(json.dumps(rec, indent=1))
print(
    json.dumps(
        {k: rec[k] for k in ("line_left", "line_right", "line_diff", "worst_step_any", "worst_step_of_the_line")}
    )
)
