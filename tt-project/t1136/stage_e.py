#!/usr/bin/env python3
"""Stages (c, device part), (d) and (e) of task 1136 on the CPU, fp32, from a device clip's saved tensors.

stage_e.py OUTDIR LABELDIR NAME   (the authors' VAE class; run with t1124's venv-ref python -I -B through fasth3-cpu)
- (c) the device's encode of the start picture (NAME.enc.npy, normalized rows) against the authors' VAE encode of
  the same PNG on the CPU: difference in normalized units beside the posterior's own std.
- (d) latent frame 0 of the final video rows (the model's own copy of the picture) against the encoded picture.
- (e) the authors' VAE decode of latents 0-6 (the decoder's first time chunk) of two whole device tiles, one dark and
  one bright, read where no neighbour tile is blended in, against the device's RGB (canvas) and the clip's Y.
  The same decode with latent 0 swapped for the encoded picture says how much of the frame-0 loss is the VAE's own
  round trip at this size and how much is the transformer's copy.
Each tensor is kept as it is made, so a stopped run goes on where it was.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F = load("fit1136")
OUT, ROOT, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
VAE = "/home/smarton/models/minimax-h3/vae"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
W, H = 1344, 768
# device tiles (256 px, starts 0,176,...,1088 across and 0,160,336,512 down); (name, latent row, latent column,
# pixel rows and columns of the tile that no neighbour tile reaches)
TILES = (("dark bottom-left", 32, 0, (592, 768), (0, 176)), ("bright top-right", 0, 68, (0, 160), (1152, 1344)))
FRAMES = (0, 1, 4, 8)
torch.set_num_threads(4)
torch.set_grad_enabled(False)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "stage_e.txt"), "a")


def say(*a):
    line = " ".join(str(t) for t in a)
    print("[%5.0f s]" % (time.time() - T0), line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def keep(path, **arrays):
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)


vae = None


def model():
    global vae
    if vae is None:
        vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32).eval()
    return vae


def unpatch(rows, t, h, w):  # frame-major rows [t*h/2*w/2, C*4] -> (C, t, h, w), the inverse of patchify_video_latents
    c = rows.shape[1] // 4
    return rows.reshape(t, h // 2, w // 2, c, 1, 2, 2).permute(3, 0, 4, 1, 5, 2, 6).reshape(c, t, h, w)


rec = json.load(open(os.path.join(ROOT, NAME + ".json")))
T, LH, LW, NCOND = [int(x) for x in rec["decode_geometry"]]
rows = torch.from_numpy(np.load(os.path.join(ROOT, NAME + ".rows.npy"))).float()
enc = torch.from_numpy(np.load(os.path.join(ROOT, NAME + ".enc.npy"))).float()
say("== %s: rows %s, encoded picture rows %s, geometry %s" % (NAME, list(rows.shape), list(enc.shape), [T, LH, LW, NCOND]))
per = (LH // 2) * (LW // 2)
video = unpatch(rows[NCOND : NCOND + 7 * per], 7, LH, LW)  # normalized, latents 0-6
e0 = unpatch(enc[:per], 1, LH, LW)
cfg = json.load(open(os.path.join(VAE, "config.json")))
lm = torch.tensor(cfg["latents_mean"]).view(-1, 1, 1, 1)
ls = torch.tensor(cfg["latents_std"]).view(-1, 1, 1, 1)


def versus(a, b):
    d = a - b
    cos = float((a * b).sum() / (a.norm() * b.norm()))
    return "mean %+.4f, rms %.4f (rms of the picture's latent %.3f), cosine %.4f, largest channel mean %+.3f" % (
        d.mean(), d.pow(2).mean().sqrt(), b.pow(2).mean().sqrt(), cos, max(d.mean((1, 2, 3)).tolist(), key=abs))


# (d) what the rows hold
say("(d) latent 0 of the final video rows minus the encoded picture (normalized units): " + versus(video[:, :1], e0))
for k in (1, 2, 6):
    say("(d) latent %d of the final video rows minus the encoded picture: %s" % (k, versus(video[:, k : k + 1], e0)))
if NCOND:
    say("(d) final condition rows minus the encoded picture: " + versus(unpatch(rows[:per], 1, LH, LW), e0))
else:
    say("(d) the rows handed to the decoder hold no condition rows (they were dropped before): frame 0 is decoded from the model's own latent 0")

# (c) device encode against the CPU encode of the same PNG
start = np.asarray(Image.open(os.path.join(ROOT, NAME + ".start.png")).convert("RGB"))
mean = torch.tensor(MEAN).view(1, 3, 1, 1, 1)
std = torch.tensor(STD).view(1, 3, 1, 1, 1)
path = os.path.join(OUT, NAME + ".cpu_enc.npz")
if not os.path.exists(path):
    x1 = (torch.from_numpy(start.copy()).permute(2, 0, 1)[None, :, None].float() / 255.0 - mean) / std
    p = DiagonalGaussianDistribution(model()._encode(x1))
    keep(path, mean=p.mode().numpy(), std=p.std.numpy())
    say("CPU encode of the start picture done")
cpu = np.load(path)
c0 = (torch.from_numpy(cpu["mean"])[0] - lm) / ls  # (C, 1, LH, LW) normalized
say("(c) device-encoded picture minus the CPU encode's mean (normalized units): %s; the posterior's own std %.4f"
    % (versus(e0, c0), float((torch.from_numpy(cpu["std"])[0] / ls).mean())))

# (e) decodes of whole device tiles
pic = F.luma601(start)
n = int(rec["raw"]["shape"][0])
raw = np.memmap(os.path.join(ROOT, NAME + ".yuv"), dtype=np.uint8, mode="r").reshape(n, H * 3 // 2, W)
canvas, how = load("stage_f").canvas(ROOT, NAME)
say("device RGB before the YUV step: %s" % (how if canvas is not None else "none (%s): only the clip's Y is compared" % how))
# the canvas starts with the decoder's lead-in frames; stage_f.py found which canvas frame is clip frame 0
sf = os.path.join(ROOT, NAME + ".stage_f.json")
SHIFT = int(json.load(open(sf)).get("canvas_frame_of_clip_frame_0", 0)) if os.path.exists(sf) else 0
say("clip frame 0 is canvas frame %d" % SHIFT)
ARMS = (("m", "the model's own latents", lambda z: z),
        ("x", "latent 0 = the device-encoded picture", lambda z: torch.cat([e0, z[:, 1:]], dim=1)),
        ("y", "latent 0 = the CPU-encoded picture", lambda z: torch.cat([c0, z[:, 1:]], dim=1)))
ONLY = [t for t in os.environ.get("T1136_ARMS", "").split(",") if t]
res = []
for tile, r0, q0, (ra, rb), (ca, cb) in TILES:
    dec = {}
    for arm, what, z in ARMS:
        if ONLY and arm not in ONLY:
            continue
        path = os.path.join(OUT, "%s.r%dc%d.%s.npz" % (NAME, r0, q0, arm))
        if not os.path.exists(path):
            lat = (z(video) * ls + lm)[None, :, :, r0 : r0 + 16, q0 : q0 + 16]
            px = ((model().decode(lat).sample.float() * std + mean) * 255.0)[0].permute(1, 2, 3, 0)  # (22, 256, 256, 3)
            keep(path, rgb=px[:17].numpy().astype(np.float32))
            say("decoded %s tile, %s" % (tile, what))
        dec[arm] = np.load(path)["rgb"].astype(np.float64)
    ys, xs = slice(ra - r0 * 16, rb - r0 * 16), slice(ca - q0 * 16, cb - q0 * 16)  # inside the tile
    Y = lambda rgb: 16.0 + 219.0 / 255.0 * F.luma601(np.clip(rgb, 0, 255))
    for f in FRAMES:
        dy = raw[f, ra:rb, ca:cb].astype(np.float64)
        m = dec["m"][f][ys, xs]
        line = "(e) %s f%d, rows %d-%d cols %d-%d: clip Y minus CPU decode's Y: mean %+.2f, mean abs %.2f" % (
            tile, f, ra, rb, ca, cb, (dy - Y(m)).mean(), np.abs(dy - Y(m)).mean())
        row = {"tile": tile, "frame": f, "clip_minus_cpu_y": round(float((dy - Y(m)).mean()), 3)}
        if canvas is not None and f + SHIFT < canvas.shape[1]:
            dev = np.moveaxis((np.clip(canvas[:, f + SHIFT, ra:rb, ca:cb], -1, 1) + 1.0) * 127.5, 0, -1)
            d = dev - np.clip(m, 0, 255)
            row.update(dev_minus_cpu_rgb=[round(float(t), 3) for t in d.reshape(-1, 3).mean(0)], dev_minus_cpu_y=round(float((Y(dev) - Y(m)).mean()), 3))
            line += " | device RGB minus CPU decode's RGB: %+.2f %+.2f %+.2f (mean abs %.2f), as stored Y %+.2f" % (
                *row["dev_minus_cpu_rgb"], np.abs(d).mean(), row["dev_minus_cpu_y"])
        res.append(row)
        say(line)
    p = 16.0 + 219.0 / 255.0 * pic[ra:rb, ca:cb]  # a faithful copy of the picture, stored scale
    line = "(d) %s f0 against a faithful copy of the picture (stored levels, mean over the region; picture %.1f):" % (tile, p.mean())
    row = {"tile": tile, "picture_y": round(float(p.mean()), 2), "clip": round(float((raw[0, ra:rb, ca:cb] - p).mean()), 3)}
    line += " clip %+.2f" % row["clip"]
    for arm, what, _ in ARMS:
        if arm in dec:
            row[arm] = round(float((Y(dec[arm][0][ys, xs]) - p).mean()), 3)
            line += " | CPU decode, %s %+.2f" % (what, row[arm])
    res.append(row)
    say(line)
json.dump({"name": NAME, "rows": res}, open(os.path.join(OUT, NAME + ".stage_e.json"), "w"), indent=1)
say("done")
