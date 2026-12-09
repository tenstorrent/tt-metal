#!/usr/bin/env python3
"""Is a longer step spread over the picture (a time skip) or local (an event in the scene)?

region1553.py <clip> <strip.jpg> <frame> ...

Per named frame t: the frame-difference ratio r (as fold1553.py) in each cell of a 3x4 grid, beside the
cell's own mean difference, and a strip of frames t-2 .. t+1 of the first named frame.
"""
import subprocess
import sys

import numpy as np

W, H = 336, 192


def main():
    clip, strip, at = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
    cmd = ["ffmpeg", "-v", "error", "-i", clip, "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    y = np.frombuffer(subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout, np.uint8)
    y = y.reshape(-1, H, W).astype(np.float32)
    d = np.abs(y[1:] - y[:-1]).reshape(len(y) - 1, 3, H // 3, 4, W // 4).mean(axis=(2, 4))  # d[i]: into frame i+1
    for t in at:
        i = t - 1
        lo, hi = max(0, i - 12), min(len(d), i + 13)
        m = np.median(np.concatenate([d[lo:i], d[i + 1 : hi]]), axis=0)
        print(t, "r by cell", np.round(d[i] / np.maximum(m, 1e-6), 2).tolist(), "cell median diff", np.round(m, 1).tolist())
    t = at[0]
    sel = "+".join(f"eq(n\\,{k})" for k in range(t - 2, t + 2))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", f"select='{sel}',scale=480:-2,tile=4x1",
                    "-frames:v", "1", strip], check=True)


if __name__ == "__main__":
    main()
