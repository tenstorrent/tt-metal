# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Task 1271, a diagnostic beside RULE-DIP (not one of its verdicts): is the sink of frames 2-6 the head alone or
the whole picture? For a grid of windows of frame 0, where each sits in frame t (whole pixels, each within -24..24,
rule h3's search), on the saved exports. Writes rows-shiftmap.json and prints one grid of dy per clip and frame."""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1260"))
import measure1260 as m  # noqa: E402

OUT = "/home/smarton/fasth3/private/stream-split/dip"
CH = "/home/smarton/fasth3/private/stream-split/chain/clips"
SP = "/home/smarton/fasth3/private/stream-split/clips"
TP = "/home/smarton/fasth3/private/two-pass-erosmax/clips"
CLIPS = [
    ("chain 4+2 c1", f"{CH}/v1tc-ex4fl-10-f4r2-2p-s44-c1.mp4"),
    ("chain 4+2 c2", f"{CH}/v1tc-ex4fl-10-f4r2-2p-s44-c2.mp4"),
    ("chain 4+2 c3", f"{CH}/v1tc-ex4fl-10-f4r2-2p-s44-c3.mp4"),
    ("chain 1p4 c1", f"{CH}/v1tc-ex4fl-10-f4-eu-s44-c1.mp4"),
    ("chain 1p4 c2", f"{CH}/v1tc-ex4fl-10-f4-eu-s44-c2.mp4"),
    ("split 3+3 fl", f"{SP}/v1ts-ex4fl-10-f3r3-2p-s44.mp4"),
    ("split 6+2 fl", f"{SP}/v1ts-ex4fl-10-f6r2-2p-s44.mp4"),
    ("eros 8+3 s44", f"{TP}/v1t-ex4s-10-f8-2p-s44.mp4"),
    ("eros 1p8 s44", f"{TP}/v1t-ex4s-10-f8-eu-s44.mp4"),
]
FRAMES = (2, 4, 6, 8, 12)
SIDE = 192
XS = [48 + i * 212 for i in range(6)]  # 6 columns, 4 rows of 192 px windows, 24 px clear of every edge
YS = [48, 208, 368, 528]
R = 24


def shift(a0, yt, x0, y0):
    best = None
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            d = yt[y0 + dy : y0 + dy + SIDE, x0 + dx : x0 + dx + SIDE] - a0
            key = (float(np.mean(d * d)), dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return best[1], best[2], best[0][0]


def main():
    rows = {}
    for name, path in CLIPS:
        if not os.path.exists(path):
            print(f"{name}: not on disk")
            continue
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-frames:v", "13", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        y = m.luma(np.frombuffer(raw, np.uint8).reshape(-1, m.H * 3 // 2, m.W)[:, : m.H])
        rows[name] = {}
        for t in FRAMES:
            grid = []
            for y0 in YS:
                line = []
                for x0 in XS:
                    a0 = y[0, y0 : y0 + SIDE, x0 : x0 + SIDE]
                    dx, dy, err = shift(a0, y[t], x0, y0)
                    still = float(np.mean((y[t, y0 : y0 + SIDE, x0 : x0 + SIDE] - a0) ** 2))
                    line.append({"dx": dx, "dy": dy, "mse": round(err, 2), "mse0": round(still, 2),
                                 "texture": round(float(a0.std()), 1)})
                grid.append(line)
            rows[name][t] = grid
            print(f"{name} frame {t}: dy (dx) per window, rows top to bottom")
            for line in grid:
                print("   " + "  ".join(f"{c['dy']:+3d}({c['dx']:+3d})" for c in line))
        sys.stdout.flush()
    with open(os.path.join(OUT, "rows-shiftmap.json"), "w") as f:
        json.dump({"frames": FRAMES, "xs": XS, "ys": YS, "side": SIDE, "rows": rows}, f)


if __name__ == "__main__":
    main()
