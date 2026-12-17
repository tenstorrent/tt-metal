"""Temporal measure on saved picture latents (before decode): per latent frame, RMS of the difference to the next
latent frame, folded by the VAE's 5-latent clip period (latent 5i codes output frame 17i alone, latents 5i+1..5i+4
code 4 frames each). Each channel is standardised first, so a per-channel scale or offset (normalised or
de-normalised latents) changes nothing.  Use: latent17.py <latents .npy|.pt [1,24,T,H,W]> [x0,x1,y0,y1 name]..."""
import json
import sys

import numpy as np

p = sys.argv[1]
if p.endswith(".pt"):
    import torch

    z = torch.load(p, map_location="cpu", weights_only=False).float().numpy()
else:
    z = np.load(p)
z = z.astype(np.float64)[0]  # (C, T, H, W)
z = (z - z.mean(axis=(1, 2, 3), keepdims=True)) / (z.std(axis=(1, 2, 3), keepdims=True) + 1e-9)
C, T, H, W = z.shape
REG = {"frame": (0, W, 0, H)}
for a in sys.argv[2:]:
    box, name = a.split()
    REG[name] = tuple(int(v) for v in box.split(","))
for name, (x0, x1, y0, y1) in REG.items():
    r = z[:, :, y0:y1, x0:x1]
    d1 = np.sqrt(((r[:, 1:] - r[:, :-1]) ** 2).mean(axis=(0, 2, 3)))  # T-1, step t -> t+1
    d2 = np.sqrt(((r[:, 2:] - 2 * r[:, 1:-1] + r[:, :-2]) ** 2).mean(axis=(0, 2, 3)))  # at t=1..T-2
    f1 = [float(np.mean(d1[q::5])) for q in range(5)]  # step from latent 5i+q to 5i+q+1
    f2 = [float(np.mean(d2[(q - 1) % 5 :: 5])) for q in range(5)]  # second diff at latent 5i+q
    a = d2 - d2.mean()
    lag = {k: round(float((a[:-k] * a[k:]).sum() / (a * a).sum()), 3) for k in (1, 4, 5, 6, 10)}
    inner = float(np.mean(f1[1:4]))
    print(
        json.dumps(
            {
                "file": p.split("/")[-3] + "/" + p.split("/")[-1],
                "region": name,
                "T": T,
                "step_fold5": [round(v, 3) for v in f1],
                "into_lone_over_inner": round(f1[4] / inner, 2),
                "out_of_lone_over_inner": round(f1[0] / inner, 2),
                "d2_fold5": [round(v, 3) for v in f2],
                "d2_lag": lag,
            }
        )
    )
