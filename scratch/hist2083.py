"""Block histograms: in-group activity (frames b-3,b-2 and b+2,b+3) against the step across the boundary."""
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768
path, out = sys.argv[1], sys.argv[2]
clip = np.memmap(path, np.uint8, "r").reshape(-1, H * 3 // 2, W)
Y = lambda t: clip[t, :H].astype(np.int16)
blk = lambda a, n=16: a.reshape(H // n, n, W // n, n).mean(axis=(1, 3), dtype=np.float32)
bins = [0, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 999]
acts, steps = [], []
for b in range(17, 239, 17):
    act = blk((np.abs(Y(b - 2) - Y(b - 3)) + np.abs(Y(b + 3) - Y(b + 2))) / 2)
    step = blk(np.abs(Y(b + 2) - Y(b - 2)))
    acts.append(act)
    steps.append(step)
acts, steps = np.stack(acts), np.stack(steps)
print("bins     ", bins[1:])
print("activity ", np.histogram(acts, bins)[0])
print("step b±2 ", np.histogram(steps, bins)[0])
for lo, hi in ((0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 6), (6, 999)):
    m = (acts >= lo) & (acts < hi)
    print(f"activity {lo}-{hi}: blocks {m.sum()} step mean {steps[m].mean():.2f} p90 {np.percentile(steps[m], 90):.2f}")
for name, (x0, x1, y0, y1) in {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}.items():
    a = acts[:, y0 // 16 : y1 // 16 + 1, x0 // 16 : x1 // 16 + 1]
    print(name, "activity min/mean/max", a.min().round(2), a.mean().round(2), a.max().round(2))
m = acts[0]
Image.fromarray(np.clip(m * 60, 0, 255).astype(np.uint8)).resize((W // 2, H // 2), Image.NEAREST).save(
    f"{out}/act17.png"
)
