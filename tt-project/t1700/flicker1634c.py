"""Task 1633, CPU only: the still-area flicker of a tx10 pair (RULE-add-1633.txt), base B and arm.

The measure of tt-project/t1538/flicker_own.py for clips that have no start or end picture (that file loads both for
rows this rule does not read). As there: frames at 672x384 rgb24 and BT.601 luma (measure1534.py's reading), the
absolute luma change frame to frame without the last 8 steps, its mean over the 10% of pixels that move least.
B stands where that file has the as-served clip:
  on_own_mask   a clip on its own stillest 10% (the rule's value: arm at most 1.03 x B)
  on_base_mask  the same clip on B's stillest 10% (posted beside it)
Values are not rounded (flicker_own.py rounds to 4 places; the 1.03 line is read on the full value).
Usage: flicker1634c.py T1538_DIR OUT.json BASE.mp4 ARM.mp4      (python -I, under fasth3-cpu)
"""
import json
import subprocess
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import measure1534 as m  # noqa: E402


def body_change(path):
    """measure1534.video's frames (ffmpeg's decoder kept to the 4 threads of fasth3-cpu), then clip_rows' body"""
    cmd = ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-vf", f"scale={m.W}:{m.H}"]
    raw = subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    y = m.luma(np.frombuffer(raw, np.uint8).reshape(-1, m.H, m.W, 3))
    return np.abs(np.diff(y, axis=0))[:-8]


def main():
    out, base, arm = sys.argv[2:5]
    rows, base_still = {}, None
    for side, path in (("base", base), ("arm", arm)):
        change = body_change(path)
        mean_change = change.mean(0)
        own_still = mean_change <= np.percentile(mean_change, 10)
        if base_still is None:
            base_still = own_still
        rows[side] = {
            "on_own_mask": float(change[:, own_still].mean()),
            "on_base_mask": float(change[:, base_still].mean()),
            "frames": int(change.shape[0]) + 9,
            "own_mask_pixels": int(own_still.sum()),
        }
        print(side, json.dumps(rows[side]))
        del change
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)


main()
