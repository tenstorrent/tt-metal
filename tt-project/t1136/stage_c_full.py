#!/usr/bin/env python3
"""Stage (c), device part, sampled over the frame: the authors' VAE decode (CPU, fp32) of the picture as the device
encoded it against the same decode of the picture as the authors' VAE encoded it on the CPU. Each decode is one
16x16-latent tile (256 px) of latents 0-6 with latent 0 swapped, as in stage_e.py (a lone latent cannot go through
decode()); frame 0 is read on the tile's inner 192 px. Six tiles: stage_e.py's two (from its cache) and four more.

stage_c_full.py OUTDIR LABELDIR NAME   (t1124's venv-ref python -I -B through fasth3-cpu; reads stage_e.py's
OUTDIR/NAME.cpu_enc.npz, so stage_e.py runs first)
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fit1136", os.path.join(HERE, "fit1136.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
OUT, ROOT, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
VAE = "/home/smarton/models/minimax-h3/vae"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# (latent row, latent column) of each tile's top-left corner
TILES = ((32, 0), (0, 68), (0, 22), (10, 55), (21, 11), (32, 44))
BANDS = ((16, 70), (70, 125), (125, 180), (180, 236))
torch.set_num_threads(4)
torch.set_grad_enabled(False)
rec = json.load(open(os.path.join(ROOT, NAME + ".json")))
T, LH, LW, NCOND = [int(x) for x in rec["decode_geometry"]]
cfg = json.load(open(os.path.join(VAE, "config.json")))
lm = torch.tensor(cfg["latents_mean"]).view(-1, 1, 1, 1)
ls = torch.tensor(cfg["latents_std"]).view(-1, 1, 1, 1)
per = (LH // 2) * (LW // 2)


def unpatch(rows, t):  # as in stage_e.py
    c = rows.shape[1] // 4
    return rows.reshape(t, LH // 2, LW // 2, c, 1, 2, 2).permute(3, 0, 4, 1, 5, 2, 6).reshape(c, t, LH, LW)


rows = torch.from_numpy(np.load(os.path.join(ROOT, NAME + ".rows.npy"))).float()
video = unpatch(rows[NCOND : NCOND + 7 * per], 7)
e0 = unpatch(torch.from_numpy(np.load(os.path.join(ROOT, NAME + ".enc.npy"))).float()[:per], 1)
c0 = (torch.from_numpy(np.load(os.path.join(OUT, NAME + ".cpu_enc.npz"))["mean"])[0] - lm) / ls
mean, std = torch.tensor(MEAN).view(1, 3, 1, 1, 1), torch.tensor(STD).view(1, 3, 1, 1, 1)
start = np.asarray(Image.open(os.path.join(ROOT, NAME + ".start.png")).convert("RGB"))
pic = 16.0 + 219.0 / 255.0 * F.luma601(start)  # a faithful copy, stored scale
Y = lambda rgb: 16.0 + 219.0 / 255.0 * F.luma601(np.clip(rgb, 0, 255))
vae = None
print("== %s, stage c sampled on %d tiles (frame 0, the tile's inner 192 px; stored levels)" % (NAME, len(TILES)), flush=True)
P, D, C = [], [], []
for r0, q0 in TILES:
    y = {}
    for arm, first in (("x", e0), ("y", c0)):
        path = os.path.join(OUT, "%s.r%dc%d.%s.npz" % (NAME, r0, q0, arm))
        if not os.path.exists(path):
            if vae is None:
                vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32).eval()
            lat = (torch.cat([first, video[:, 1:]], dim=1) * ls + lm)[None, :, :, r0 : r0 + 16, q0 : q0 + 16]
            px = ((vae.decode(lat).sample.float() * std + mean) * 255.0)[0].permute(1, 2, 3, 0)
            np.savez(path + ".tmp.npz", rgb=px[:17].numpy().astype(np.float32))
            os.replace(path + ".tmp.npz", path)
        y[arm] = Y(np.load(path)["rgb"][0].astype(np.float64))[32:224, 32:224]
    p = pic[r0 * 16 + 32 : r0 * 16 + 224, q0 * 16 + 32 : q0 * 16 + 224]
    print("tile rows %3d-%3d cols %4d-%4d (picture %5.1f): CPU encode %+.2f | device encode %+.2f | device minus CPU %+.2f (mean abs %.2f)" % (
        r0 * 16 + 32, r0 * 16 + 224, q0 * 16 + 32, q0 * 16 + 224, p.mean(), (y["y"] - p).mean(), (y["x"] - p).mean(),
        (y["x"] - y["y"]).mean(), np.abs(y["x"] - y["y"]).mean()), flush=True)
    P.append(p.ravel()), D.append(y["x"].ravel()), C.append(y["y"].ravel())
P, D, C = np.concatenate(P), np.concatenate(D), np.concatenate(C)
by = lambda v: "  ".join("%d-%d %+.2f" % (a, b, v[(P >= a) & (P < b)].mean()) for a, b in BANDS if ((P >= a) & (P < b)).any())
print("all tiles, against a faithful copy: picture -> CPU encode -> CPU decode: mean %+.2f | by picture Y: %s" % ((C - P).mean(), by(C - P)))
print("all tiles, against a faithful copy: picture -> device encode -> CPU decode: mean %+.2f | by picture Y: %s" % ((D - P).mean(), by(D - P)))
print("all tiles, device encode minus CPU encode: mean %+.2f, mean abs %.2f | by picture Y: %s" % ((D - C).mean(), np.abs(D - C).mean(), by(D - C)))
