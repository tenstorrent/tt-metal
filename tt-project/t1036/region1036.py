#!/usr/bin/env python3
"""t1036: where the finest moving detail is in a study clip (to pick the look region of seeds 15 and 7 before any
new render is looked at). Per pixel: the mean frame-to-frame change of the fine detail (luma minus its 9x9 box
mean) over frames 144-161; summed over every 320x280 window; prints the best windows that do not overlap and writes
frame 152 with them drawn. CPU only: fasth3-cpu python region1036.py <clip.mp4> <out.jpg>
"""
import subprocess, sys
import numpy as np

W, H, A, Z, BW, BH = 1344, 768, 144, 161, 320, 280


def box(a, k):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, k), (k, k)), mode="edge"), 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    n = 2 * k + 1
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)


clip, out = sys.argv[1:3]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", rf"select=between(n\,{A}\,{Z}),format=gray", "-vsync", "0",
                      "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
hp = np.stack([f - box(f, 4) for f in fr])
moving = np.abs(np.diff(hp, axis=0)).mean(0)  # fine detail that changes from frame to frame
detail = np.abs(hp).mean(0)
motion = np.abs(np.diff(fr, axis=0)).mean(0)
c = np.pad(np.cumsum(np.cumsum(moving, 0), 1), ((1, 0), (1, 0)))
win = (c[BH:, BW:] - c[:-BH, BW:] - c[BH:, :-BW] + c[:-BH, :-BW]) / (BW * BH)
print(f"{clip}: frames {A}-{Z}, whole-frame mean moving detail {moving.mean():.3f}, detail {detail.mean():.2f}, motion {motion.mean():.2f}")
picks, w = [], win.copy()
for _ in range(4):
    y, x = np.unravel_index(np.argmax(w), w.shape)
    y, x = int(y) // 2 * 2, int(x) // 2 * 2
    picks.append((x, y))
    print(f"  window {BW}:{BH}:{x}:{y}  moving detail {win[y, x]:.3f}  detail {detail[y:y+BH, x:x+BW].mean():.2f}  motion {motion[y:y+BH, x:x+BW].mean():.2f}")
    w[max(0, y - BH // 2):y + BH // 2, max(0, x - BW // 2):x + BW // 2] = -1
colors = ["red", "yellow", "cyan", "white"]
draw = ",".join(f"drawbox=x={x}:y={y}:w={BW}:h={BH}:color={c}:t=3,drawtext=text='{i + 1}':x={x + 8}:y={y + 6}:fontsize=28:fontcolor={c}"
                for i, ((x, y), c) in enumerate(zip(picks, colors)))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", rf"select=eq(n\,152)," + draw, "-frames:v", "1", "-q:v", "3", out], check=True)
