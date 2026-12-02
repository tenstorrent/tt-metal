#!/usr/bin/env python3
"""enc_bias.py: the device-encoded start picture against the CPU-encoded one, per latent channel (numpy only).
For each channel: mean of device minus CPU, the slope of device on CPU (1.000 = no gain change) and the rms left
after that line. Then the same over all channels, and the mean difference by the picture's own luma on the latent grid.
  enc_bias.py OUTDIR ROOT NAME   (OUTDIR/NAME.cpu_enc.npz from stage_e.py, ROOT/NAME.enc.npy and .json from the job)
"""
import json
import os
import sys

import numpy as np
from PIL import Image

OUT, ROOT, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
VAE = "/home/smarton/models/minimax-h3/vae"
rec = json.load(open(os.path.join(ROOT, NAME + ".json")))
T, LH, LW, NCOND = [int(x) for x in rec["decode_geometry"]]
cfg = json.load(open(os.path.join(VAE, "config.json")))
lm = np.asarray(cfg["latents_mean"], np.float64).reshape(-1, 1, 1)
ls = np.asarray(cfg["latents_std"], np.float64).reshape(-1, 1, 1)
per = (LH // 2) * (LW // 2)
rows = np.load(os.path.join(ROOT, NAME + ".enc.npy")).astype(np.float64)[:per]
c = rows.shape[1] // 4
dev = rows.reshape(LH // 2, LW // 2, c, 2, 2).transpose(2, 0, 3, 1, 4).reshape(c, LH, LW)  # stage_e.py's unpatch, t = 1
cpu = (np.load(os.path.join(OUT, NAME + ".cpu_enc.npz"))["mean"][0].astype(np.float64)[:, 0] - lm) / ls
assert dev.shape == cpu.shape, (dev.shape, cpu.shape)


def line(d, x):
    s = float(np.cov(x.ravel(), d.ravel())[0, 1] / x.var())
    r = d - (d.mean() + s * (x - x.mean()))
    return s, float(np.sqrt((r**2).mean()))


print("== %s: device encode against CPU encode, latent units (normalised), %d channels of %dx%d" % (NAME, c, LH, LW))
worst = []
for k in range(c):
    s, r = line(dev[k], cpu[k])
    worst.append((abs(s - 1.0), k))
    print("channel %2d: CPU mean %+.3f std %.3f | device minus CPU mean %+.4f | slope %.4f | rms after the line %.4f" % (
        k, cpu[k].mean(), cpu[k].std(), (dev[k] - cpu[k]).mean(), s, r))
s, r = line(dev, cpu)
print("all channels: device minus CPU mean %+.4f rms %.4f | slope %.4f | rms after the line %.4f" % (
    (dev - cpu).mean(), np.sqrt(((dev - cpu) ** 2).mean()), s, r))
sl = [line(dev[k], cpu[k])[0] for k in range(c)]
print("slopes: min %.4f median %.4f max %.4f | channels furthest from 1: %s" % (
    min(sl), float(np.median(sl)), max(sl), " ".join(str(k) for _, k in sorted(worst, reverse=True)[:4])))
start = np.asarray(Image.open(os.path.join(ROOT, NAME + ".start.png")).convert("RGB")).astype(np.float64)
y = 0.299 * start[..., 0] + 0.587 * start[..., 1] + 0.114 * start[..., 2]
fy, fx = y.shape[0] // LH, y.shape[1] // LW
yl = y[: LH * fy, : LW * fx].reshape(LH, fy, LW, fx).mean((1, 3))
for lo, hi in ((0, 64), (64, 128), (128, 192), (192, 256)):
    m = (yl >= lo) & (yl < hi)
    if m.sum() < 16:
        continue
    d = (dev - cpu)[:, m]
    print("picture luma %3d-%3d (%4.1f%% of the grid): device minus CPU, mean over channels %+.4f | per channel: %s" % (
        lo, hi, 100.0 * m.mean(), d.mean(), " ".join("%+.3f" % v for v in d.mean(1))))
