"""Task 1462, Read Z of RULE.txt Addendum 11: inside each run, the head window PCC of latent frames 1 and 2 against
the run's own latent frame 0 (the start picture's frame), at pass 1 and at the final latents; and the CPU run's same
row after each of its 8 small forwards (x0). Numbers only.

  selfcmp1462.py <the CPU run's folder> <the device clips' folder (out/)>
"""
import sys
from pathlib import Path

import numpy as np

ref, out = Path(sys.argv[1]), Path(sys.argv[2])
HEAD = (240, 328, 224, 208)


def unrows(rows, C, F, H, W):
    return rows.reshape(F, H // 2, W // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, F, H, W)


def pcc(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def head(W):
    x, y, w, h = (v * (W * 16 / 1344) / 16 for v in HEAD)
    return slice(int(y), int(np.ceil(y + h))), slice(int(x), int(np.ceil(x + w)))


def row(name, a):
    ys, xs = head(a.shape[-1])
    w = a[:, :, ys, xs]
    print(f"  {name}: latent frame 1 against 0 {pcc(w[:, 1], w[:, 0]):.4f}, 2 against 0 {pcc(w[:, 2], w[:, 0]):.4f}, "
          f"2 against 1 {pcc(w[:, 2], w[:, 1]):.4f}")


for stage, cpu_name, dev_ext in (("pass-1 latents", "p1-latent-video.npy", "p1"),
                                 ("final latents", "p2-latent-video.npy", "lat")):
    cpu = np.load(ref / cpu_name, allow_pickle=False).astype(np.float64)[0]
    C, F, H, W = cpu.shape
    print(f"{stage} ({W * 16}x{H * 16}), head window, inside each run")
    row("CPU", cpu)
    for label in ("full", "srv"):
        rows = np.load(out / label / f"{label}-card.{dev_ext}.npy", allow_pickle=False).astype(np.float64)
        rows = rows.reshape(-1, rows.shape[-1])
        n = F * (H // 2) * (W // 2)
        row(f"device {label}", unrows(rows[-n:], C, F, H, W))
print("the CPU run's small forwards (x0 after each), head window, inside the run")
for i in range(8):
    x0 = np.load(ref / f"p1-x0-{i}-video.npy", allow_pickle=False).astype(np.float64)
    x0 = x0.reshape((-1,) + x0.shape[-4:])[0]
    row(f"x0 {i} shape {x0.shape}", x0)
