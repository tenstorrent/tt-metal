"""Task 1342: the pass-1 latents of the CPU card clip beside the device twins' pass-1 latents.

  p1cmp1342.py <the CPU run's folder> <the device clips' folder (out/)>

The device rows (one row a 2x2 spatial patch, in t, h, w order, C x 2 x 2 values) are put in ComfyUI's layout
(C, T, H, W), the inverse of the tree's patchify as in xdec1342.py. Numbers only: PCC over all values, the mean of the
per-channel PCCs (unmoved by a per-channel scale and offset), the mean absolute difference and the PCC of each latent
frame. The yardstick line is the two device twins against each other.
"""
import sys
from pathlib import Path

import numpy as np

ref, out = Path(sys.argv[1]), Path(sys.argv[2])
cpu = np.load(ref / "p1-latent-video.npy", allow_pickle=False).astype(np.float64)
if cpu.ndim != 5 or cpu.shape[0] != 1 or cpu.shape[3] % 2 or cpu.shape[4] % 2:
    print(f"not compared: the CPU pass-1 latents have shape {cpu.shape}")
    sys.exit(0)
cpu = cpu[0]
C, F, H, W = cpu.shape


def video(path):
    rows = np.load(path, allow_pickle=False).astype(np.float64)
    if rows.size != cpu.size or rows.shape[-1] != C * 4:
        return None, rows.shape
    return rows.reshape(F, H // 2, W // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, F, H, W), rows.shape


def pcc(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def line(name, a, b):
    chan = float(np.mean([pcc(a[c], b[c]) for c in range(C)]))
    frames = " ".join(f"{pcc(a[:, f], b[:, f]):.3f}" for f in range(F))
    return (f"{name}: PCC {pcc(a, b):.4f}, per-channel PCC {chan:.4f}, mean abs difference {np.abs(a - b).mean():.3f} "
            f"(std {a.std():.2f} and {b.std():.2f}), PCC by latent frame {frames}")


twins = {}
for label, path in (("all off", out / "full" / "full-card.p1.npy"), ("as served", out / "srv" / "srv-card.p1.npy")):
    if path.exists():
        twins[label], shape = video(path)
        if twins[label] is None:
            print(f"not compared: device {label} rows have shape {shape}, the CPU latents {cpu.shape}")
            del twins[label]
print(f"pass-1 latents (8 small forwards, {W * 16}x{H * 16}, {F} latent frames), seed 44")
for label, dev in twins.items():
    print(line(f"CPU card run against device {label}", cpu, dev))
if len(twins) == 2:
    print(line("yardstick, device all off against device as served", twins["all off"], twins["as served"]))
