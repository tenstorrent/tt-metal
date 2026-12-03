"""luma1227.py <out.jsonl> <clip> [<clip> ...]: per-frame mean luma and luma spread of 1344x768 clips, CPU only.
A clip is a .yuv file of yuv420p frames (the driver's lossless frames) or an .mp4 (decoded by ffmpeg to yuv420p: its
Y plane as stored). Per clip one JSON line: frame 0's mean Y, the lowest mean and its frame, the last frame's, the
count and runs of frames under 0.85 x and 0.6 x frame 0's (RULE.txt: dark = more than 10 frames under 0.85 x), the
spread (standard deviation of Y inside the frame) at the same frames, and both whole series.
Run: tt-project/harness/bin/fasth3-cpu python luma1227.py out.jsonl clips..."""
import json
import os
import subprocess
import sys

import numpy as np

W, H = (int(x) for x in os.environ.get("T1227_SIZE", "1344x768").split("x"))  # the clip's size
FRAME = W * H * 3 // 2


def frames(path):
    if path.endswith(".yuv"):
        data = np.memmap(path, dtype=np.uint8, mode="r")
    else:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                             check=True, capture_output=True).stdout
        data = np.frombuffer(raw, dtype=np.uint8)
    assert data.size % FRAME == 0, (path, data.size)
    return data.reshape(-1, H * 3 // 2, W)[:, :H]


def runs(mask):  # [first, last] of each run of True
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append([start, i - 1])
            start = None
    return out


def measure(path):
    y = frames(path)
    mean = np.array([f.mean(dtype=np.float64) for f in y])
    std = np.array([f.std(dtype=np.float64) for f in y])
    lo = int(mean.argmin())
    return {
        "clip": path, "frames": int(len(mean)), "y0": round(float(mean[0]), 2), "y_min": round(float(mean[lo]), 2), "at": lo,
        "y_last": round(float(mean[-1]), 2), "min_over_y0": round(float(mean[lo] / mean[0]), 3),
        "under_0.85": int((mean < 0.85 * mean[0]).sum()), "runs_0.85": runs(mean < 0.85 * mean[0]),
        "under_0.6": int((mean < 0.6 * mean[0]).sum()), "runs_0.6": runs(mean < 0.6 * mean[0]),
        "dark": bool((mean < 0.85 * mean[0]).sum() > 10),
        "spread0": round(float(std[0]), 2), "spread_at_min": round(float(std[lo]), 2), "spread_last": round(float(std[-1]), 2),
        "y": [round(float(v), 2) for v in mean], "spread": [round(float(v), 2) for v in std],
    }


if __name__ == "__main__":
    with open(sys.argv[1], "a") as out:
        for path in sys.argv[2:]:
            rec = measure(path)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(" ".join(f"{k}={rec[k]}" for k in ("clip", "frames", "y0", "y_min", "at", "y_last", "min_over_y0", "under_0.85",
                                                     "runs_0.85", "under_0.6", "dark", "spread0", "spread_at_min", "spread_last")))
