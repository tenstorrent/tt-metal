#!/usr/bin/env python3
"""Stage (c), device part, on the whole frame: the authors' VAE decode (CPU, fp32) of the picture as the device
encoded it against the same decode of the picture as the authors' VAE encoded it on the CPU. One latent each, so
frame 0 alone; the model's other latents play no part.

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
torch.set_num_threads(4)
torch.set_grad_enabled(False)
rec = json.load(open(os.path.join(ROOT, NAME + ".json")))
T, LH, LW, NCOND = [int(x) for x in rec["decode_geometry"]]
cfg = json.load(open(os.path.join(VAE, "config.json")))
lm = torch.tensor(cfg["latents_mean"]).view(-1, 1, 1, 1)
ls = torch.tensor(cfg["latents_std"]).view(-1, 1, 1, 1)
per = (LH // 2) * (LW // 2)
rows = torch.from_numpy(np.load(os.path.join(ROOT, NAME + ".enc.npy"))).float()[:per]
c = rows.shape[1] // 4
e0 = rows.reshape(1, LH // 2, LW // 2, c, 1, 2, 2).permute(3, 0, 4, 1, 5, 2, 6).reshape(c, 1, LH, LW) * ls + lm
c0 = torch.from_numpy(np.load(os.path.join(OUT, NAME + ".cpu_enc.npz"))["mean"])[0]
mean, std = torch.tensor(MEAN).view(1, 3, 1, 1, 1), torch.tensor(STD).view(1, 3, 1, 1, 1)
vae = None
dec = {}
for arm, lat in (("device", e0), ("cpu", c0)):
    path = os.path.join(OUT, "%s.full0.%s.npy" % (NAME, arm))
    if not os.path.exists(path):
        if vae is None:
            vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32).eval()
        px = ((vae.decode(lat[None]).sample.float() * std + mean) * 255.0)[0, :, 0].permute(1, 2, 0)
        np.save(path + ".tmp.npy", px.numpy().astype(np.float32))
        os.replace(path + ".tmp.npy", path)
        print("decoded the whole frame from the %s encode" % arm, flush=True)
    dec[arm] = np.load(path).astype(np.float64)
start = np.asarray(Image.open(os.path.join(ROOT, NAME + ".start.png")).convert("RGB"))
pic = 16.0 + 219.0 / 255.0 * F.luma601(start)  # a faithful copy, stored scale
Y = lambda rgb: 16.0 + 219.0 / 255.0 * F.luma601(np.clip(rgb, 0, 255))
yd, yc = Y(dec["device"]), Y(dec["cpu"])
print("== %s, stage c on the whole frame (frame 0 from one latent; stored levels)" % NAME)
for what, y in (("picture -> CPU encode -> CPU decode", yc), ("picture -> device encode -> CPU decode", yd)):
    print("%-38s minus a faithful copy: mean %+.2f" % (what, (y - pic).mean()), "| by picture Y:", "  ".join(
        "%d-%d %+.2f" % (a, b, (y - pic)[(pic >= a) & (pic < b)].mean()) for a, b in ((16, 70), (70, 125), (125, 180), (180, 236))
        if ((pic >= a) & (pic < b)).any()))
d = yd - yc
print("device encode minus CPU encode, after the same decode: mean %+.2f, mean abs %.2f | by picture Y:" % (d.mean(), np.abs(d).mean()),
      "  ".join("%d-%d %+.2f" % (a, b, d[(pic >= a) & (pic < b)].mean()) for a, b in ((16, 70), (70, 125), (125, 180), (180, 236))
               if ((pic >= a) & (pic < b)).any()))
rgb = (np.clip(dec["device"], 0, 255) - np.clip(dec["cpu"], 0, 255)).reshape(-1, 3).mean(0)
print("the same as RGB (full range): %+.2f %+.2f %+.2f" % tuple(rgb))
print("mean by region (4 rows of 192 px x 8 columns of 168 px; the device encodes in tiles):")
for r in range(4):
    print("  " + " ".join("%+5.2f" % d[r * 192:(r + 1) * 192, q * 168:(q + 1) * 168].mean() for q in range(8)))
