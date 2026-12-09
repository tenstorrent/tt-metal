"""t1633 arm O, for the by-eye read: where the overlap-32 decode differs from the overlap-64 decode of the same latent.

Usage: python -I look1633.py <base.yuv> <arm.yuv> <out dir> <tag>   (lossless yuv420p planar, 1344x768)
Writes <tag>-meanabs.png (mean |d| over all frames, x64, the tile structure shows as bands), <tag>-f120-absdiff.png
(|d| x8 of frame 120), <tag>-max.png (base | arm, 4x, 96 px around the largest |d| of the clip) and prints the
largest |d| with its frame and place, and the mean and largest |d| in the 8 columns each side of every column peak.
"""
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768
FRAME = W * H * 3 // 2


def luma(M, i):
    return M[i * FRAME : i * FRAME + W * H].reshape(H, W)


def main(a, b, out, tag):
    A, B = np.memmap(a, np.uint8, "r"), np.memmap(b, np.uint8, "r")
    n = min(len(A), len(B)) // FRAME
    acc, best = np.zeros((H, W)), (0, 0, 0, 0)
    over = {8: 0, 16: 0, 32: 0}
    for i in range(n):
        d = np.abs(luma(A, i).astype(np.int16) - luma(B, i).astype(np.int16))
        acc += d
        for k in over:
            over[k] += int((d > k).sum())
        m = int(d.max())
        if m > best[0]:
            y, x = np.unravel_index(int(d.argmax()), d.shape)
            best = (m, i, int(x), int(y))
        if i == 120:
            Image.fromarray(np.clip(d * 8, 0, 255).astype(np.uint8)).save(f"{out}/{tag}-f120-absdiff.png")
    acc /= n
    Image.fromarray(np.clip(acc * 64, 0, 255).astype(np.uint8)).save(f"{out}/{tag}-meanabs.png")
    m, i, x, y = best
    x0, y0 = min(max(x - 48, 0), W - 96), min(max(y - 48, 0), H - 96)
    pa, pb = luma(A, i)[y0 : y0 + 96, x0 : x0 + 96], luma(B, i)[y0 : y0 + 96, x0 : x0 + 96]
    both = np.concatenate([pa, np.full((96, 4), 255, np.uint8), pb], 1)
    Image.fromarray(both).resize((both.shape[1] * 4, 96 * 4), Image.NEAREST).save(f"{out}/{tag}-max.png")
    tot = n * W * H
    print(
        f"LOOK {tag}: largest |d| {m} at frame {i} x {x} y {y}; pixels over 8 / 16 / 32 grey levels: "
        + " / ".join(f"{over[k] / tot * 100:.4f}%" for k in (8, 16, 32))
    )
    col = acc.mean(0)
    row = acc.mean(1)
    print("LOOK columns 0-1343 mean |d| per 16 px: " + " ".join(f"{v:.2f}" for v in col.reshape(-1, 16).mean(1)))
    print("LOOK rows 0-767 mean |d| per 16 px: " + " ".join(f"{v:.2f}" for v in row.reshape(-1, 16).mean(1)))
    # step test at each column: |mean over 4 columns left - mean over 4 right| of the arm's own picture minus the base's
    sa = np.zeros(W - 8)
    sb = np.zeros(W - 8)
    for i in range(0, n, 6):
        ya, yb = luma(A, i).astype(np.float64), luma(B, i).astype(np.float64)
        ca, cb = ya.mean(0), yb.mean(0)
        sa += np.abs(ca[8:] - ca[:-8])
        sb += np.abs(cb[8:] - cb[:-8])
    k = len(range(0, n, 6))
    dif = (sb - sa) / k
    top = np.argsort(dif)[::-1][:6]
    print(
        "LOOK column step (|mean col x+8 - col x| of the arm minus the base's, time mean): largest "
        + ", ".join(f"x={int(t) + 4}: {dif[t]:+.3f}" for t in top)
        + f"; median {np.median(dif):+.4f}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])
