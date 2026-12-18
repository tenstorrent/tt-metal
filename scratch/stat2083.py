"""Shape of the 17-frame step: drift inside a group, the step's size per pixel, chroma, and where the clip moves."""
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768
REG = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}
path, out = sys.argv[1], sys.argv[2]
clip = np.memmap(path, np.uint8, "r").reshape(-1, H * 3 // 2, W)
n = len(clip)
Y = lambda t: clip[t, :H].astype(np.int16)
U = lambda t: clip[t, H : H + H // 4].reshape(H // 2, W // 2).astype(np.int16)
for name, (x0, x1, y0, y1) in REG.items():
    r = lambda t: Y(t)[y0:y1, x0:x1]
    line = [f"{name}: lag in group"]
    for s in (1, 2, 4, 8, 15):
        line.append(f"s{s} {np.mean([np.abs(r(b + 1 + s) - r(b + 1)).mean() for b in (17, 34, 51, 119)]):.2f}")
    d = np.concatenate([(r(b + 1) - r(b - 1)).ravel() for b in (17, 34, 51, 119, 238)])
    a = np.concatenate([(2 * r(b) - r(b + 1) - r(b - 1)).ravel() for b in (17, 34, 51, 119, 238)])
    line.append("| |B-A| pct 50/90/99/max " + "/".join(f"{np.percentile(np.abs(d), p):.0f}" for p in (50, 90, 99, 100)))
    line.append("| |2*anchor-A-B| pct " + "/".join(f"{np.percentile(np.abs(a), p):.0f}" for p in (50, 90, 99, 100)))
    u = lambda t: U(t)[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    ud = [np.abs(u(t - 1) - 2 * u(t) + u(t + 1)).mean() for t in range(1, n - 1)]
    at = np.mean([v for t, v in enumerate(ud, 1) if t % 17 == 0])
    el = np.mean([v for t, v in enumerate(ud, 1) if t % 17])
    line.append(f"| U d2 {at:.3f}/{el:.3f}")
    print(" ".join(line))
# whole frame: where is the step, where is motion (block means, 16x16)
blk = lambda a: a[: H // 16 * 16, : W // 16 * 16].reshape(H // 16, 16, W // 16, 16).mean(axis=(1, 3))
step = np.mean([blk(np.abs(Y(b + 1) - Y(b - 1)).astype(np.float32)) for b in (17, 34, 51, 119, 136, 238)], axis=0)
move = np.mean([blk(np.abs(Y(b + 5) - Y(b + 3)).astype(np.float32)) for b in (17, 34, 51, 119, 136, 221)], axis=0)
print("step block mean pct 10/50/90/99", np.percentile(step, (10, 50, 90, 99)).round(2))
print("in-group 2-frame block mean pct 10/50/90/99", np.percentile(move, (10, 50, 90, 99)).round(2))
Image.fromarray(clip[17, :H]).resize((W // 2, H // 2)).save(f"{out}/f17.png")
Image.fromarray(clip[120, :H]).resize((W // 2, H // 2)).save(f"{out}/f120.png")
Image.fromarray(np.clip(move * 12, 0, 255).astype(np.uint8)).resize((W // 2, H // 2), Image.NEAREST).save(
    f"{out}/move.png"
)
Image.fromarray(np.clip(step * 12, 0, 255).astype(np.uint8)).resize((W // 2, H // 2), Image.NEAREST).save(
    f"{out}/step.png"
)
