"""Task 1462: the start picture's keyframe latents and the pass-1 latents of task 1342's CPU card run beside its
device twins, read only. Numbers only; nothing is rendered and no frame is opened.

  kfcmp1462.py <the CPU run's folder> <the device clips' folder (out/)>

Device rows (one row a 2x2 patch, t, h, w order, C x 2 x 2 values) are put in ComfyUI's layout (C, T, H, W) as in
tt-project/t1342/p1cmp1342.py. Head window of task 1431's measure (x 240, y 328, w 224, h 208 at 1344x768) in latent
cells of 16 px at full size; at the small size (896x512) the same window scaled by 2/3.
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


def head(H, W, scale):
    x, y, w, h = (v * scale / 16 for v in HEAD)
    return slice(int(y), int(np.ceil(y + h))), slice(int(x), int(np.ceil(x + w)))


def show(name, a, b, scale):
    C, F, H, W = a.shape
    d = np.abs(a - b)
    ys, xs = head(H, W, scale)
    chan = float(np.mean([pcc(a[c], b[c]) for c in range(C)]))
    fit = [np.polyfit(a[c].ravel(), b[c].ravel(), 1) for c in range(C)]
    slopes = [f[0] for f in fit]
    print(f"{name}: PCC {pcc(a, b):.5f}, per-channel PCC {chan:.5f}, mean abs diff {d.mean():.4f} (std {a.std():.3f} "
          f"and {b.std():.3f}), slope of b on a by channel min {min(slopes):.3f} max {max(slopes):.3f}, "
          f"head window mean abs diff {d[:, :, ys, xs].mean():.4f}, PCC {pcc(a[:, :, ys, xs], b[:, :, ys, xs]):.5f}")
    if F > 1:
        print("  by latent frame: PCC " + " ".join(f"{pcc(a[:, f], b[:, f]):.4f}" for f in range(F)))
        print("  by latent frame, head window: PCC " + " ".join(f"{pcc(a[:, f, ys, xs], b[:, f, ys, xs]):.4f}" for f in range(F)))
    else:
        rows, cols = d.mean(axis=(0, 1, 3)), d.mean(axis=(0, 1, 2))
        print("  mean abs diff by latent row x1000: " + " ".join(f"{v * 1000:.0f}" for v in rows))
        print("  mean abs diff by latent column x1000: " + " ".join(f"{v * 1000:.0f}" for v in cols))


kf = np.load(ref / "p2-keyframe0-latent.npy", allow_pickle=False).astype(np.float64)[0]
C, F, H, W = kf.shape
dev = {}
for label in ("full", "srv"):
    p = out / label / f"{label}-card.kf.npy"
    if p.exists():
        rows = np.load(p, allow_pickle=False).astype(np.float64)
        if rows.size == kf.size:
            dev[label] = unrows(rows, C, F, H, W)
        else:
            print(f"not compared: {p.name} has shape {rows.shape}, the CPU keyframe latent {kf.shape}")
print(f"full-size keyframe latent ({W * 16}x{H * 16}), the CPU card run's (fp32, whole picture) against the device's")
for label, d in dev.items():
    show(f"CPU against device {label}", kf, d, 1.0)
if len(dev) == 2:
    show("device full against device srv", dev["full"], dev["srv"], 1.0)

p1 = np.load(ref / "p1-latent-video.npy", allow_pickle=False).astype(np.float64)[0]
C, F, H, W = p1.shape
tw = {}
for label in ("full", "srv"):
    p = out / label / f"{label}-card.p1.npy"
    if p.exists():
        rows = np.load(p, allow_pickle=False).astype(np.float64)
        if rows.size == p1.size:
            tw[label] = unrows(rows, C, F, H, W)
print(f"pass-1 latents ({W * 16}x{H * 16}, {F} latent frames; frames 1-4 are latent frame 1, frames 5-8 latent frame 2)")
for label, d in tw.items():
    show(f"CPU against device {label}", p1, d, W * 16 / 1344)
if len(tw) == 2:
    show("device full against device srv", tw["full"], tw["srv"], W * 16 / 1344)
