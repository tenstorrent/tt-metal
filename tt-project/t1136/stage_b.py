#!/usr/bin/env python
"""stage_b.py OUTDIR W H [PICTURE]: stages (b) and (c) of task #1136 on the CPU, in fp32, with the authors' VAE class
(diffusers AutoencoderKLMiniMaxH3, weights /home/smarton/models/minimax-h3/vae; our tree has no torch VAE of its own).
The start picture (the 1344x768 file earlier jobs sent, LANCZOS-resized to W x H when asked) goes in as
  video   a 22-frame still, encoded as a video (7 latents), posterior mean (b1m) and sample (b1s)
  single  one frame, encoded the way the start frame is (the spatial encoder alone, 1 latent): posterior mean, and the
          authors' conditioning recipe (sample with seed 42, float16 round trip) = stage (c)
and comes back through decode() (one 7-latent chunk, 22 frames):
  b1m, b1s          the video latents
  b2m, c            the video's mean latents with latent 0 replaced by the single-frame latent (mean; recipe)
Each decode is kept in OUTDIR as uint8 RGB (npz), so a rerun only fits. Prints one fit row per (decode, frame).
Run from another directory with the reference venv: python -I -B stage_b.py ..."""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

spec = importlib.util.spec_from_file_location("fit1136", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit1136.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

OUT, W, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
PIC = sys.argv[4] if len(sys.argv) > 4 else "/home/smarton/fasth3/data/t1109/frames/ex4-first.png"
VAE = "/home/smarton/models/minimax-h3/vae"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FRAMES = (0, 1, 4, 8, 21)
torch.set_num_threads(4)
torch.set_grad_enabled(False)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def say(*a):
    print("[%5.0f s]" % (time.time() - T0), *a, flush=True)


def keep(path, **arrays):
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)


img = Image.open(PIC).convert("RGB")
if img.size != (W, H):
    img = img.resize((W, H), Image.Resampling.LANCZOS)
rgb = np.asarray(img)
pic = F.luma601(rgb)
mean = torch.tensor(MEAN).view(1, 3, 1, 1, 1)
std = torch.tensor(STD).view(1, 3, 1, 1, 1)
x1 = (torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None, :, None].float() / 255.0 - mean) / std  # (1, 3, 1, H, W)

vae = None


def model():
    global vae
    if vae is None:
        vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32).eval()
        say("VAE loaded", "tiling", vae.use_tiling, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    return vae


lat = os.path.join(OUT, "latents.npz")
if not os.path.exists(lat):
    v = model()
    single = v._encode(x1)
    say("single-frame moments", tuple(single.shape))
    video = v._encode(x1.repeat(1, 1, 22, 1, 1))
    say("video moments", tuple(video.shape))
    ps, pv = DiagonalGaussianDistribution(single), DiagonalGaussianDistribution(video)
    keep(lat,
         single_mean=ps.mode().numpy(), single_std=ps.std.numpy(),
         single_recipe=ps.sample(generator=torch.Generator().manual_seed(42)).to(torch.float16).float().numpy(),
         video_mean=pv.mode().numpy(), video_std=pv.std.numpy(),
         video_sample=pv.sample(generator=torch.Generator().manual_seed(42)).numpy())
L = {k: torch.from_numpy(v) for k, v in np.load(lat).items()}
cfg = json.load(open(os.path.join(VAE, "config.json")))
lm = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
ls = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)
d = (L["single_mean"] - L["video_mean"][:, :, :1]) / ls
say("latent 0, single-frame mean minus video mean, in normalized units: mean %+.4f rms %.4f; posterior std (normalized) single %.4f video[0] %.4f"
    % (d.mean(), d.pow(2).mean().sqrt(), (L["single_std"] / ls).mean(), (L["video_std"][:, :, :1] / ls).mean()))
say("per-channel mean of that difference:", " ".join("%+.3f" % t for t in d.mean((0, 2, 3, 4)).tolist()))

swap = lambda z0: torch.cat([z0, L["video_mean"][:, :, 1:]], dim=2)
ARMS = (("b1m video, posterior mean", "b1m", lambda: L["video_mean"]),
        ("b1s video, posterior sample", "b1s", lambda: L["video_sample"]),
        ("b2m latent 0 = single-frame mean", "b2m", lambda: swap(L["single_mean"])),
        ("c   latent 0 = authors' recipe", "c", lambda: swap(L["single_recipe"])))
rows = []
ONLY = [t for t in os.environ.get("T1136_ARMS", "").split(",") if t]  # e.g. T1136_ARMS=b1m: the video round trip alone
for label, name, z in ARMS:
    if ONLY and name not in ONLY:
        continue
    path = os.path.join(OUT, name + ".npz")
    if not os.path.exists(path):
        dec = model().decode(z()).sample  # (1, 3, 22, H, W), ImageNet-normalized
        px = (dec.float() * std + mean).clamp(0, 1)
        keep(path, rgb=(px[0].permute(1, 2, 3, 0) * 255).round().to(torch.uint8).numpy(),
             raw_mean=dec[0].mean((2, 3)).numpy())
        say("decoded", name, tuple(dec.shape))
    out = np.load(path)["rgb"]
    for f in FRAMES:
        y = 16.0 + 219.0 / 255.0 * F.luma601(out[f])
        r = F.fits(pic, y)
        r.update(arm=name, frame=f, rgb_mean_minus_picture=[round(float(t), 2) for t in (out[f].reshape(-1, 3).mean(0) - rgb.reshape(-1, 3).mean(0))])
        rows.append(r)
        print(F.row("%s f%d" % (label, f), r), "| RGB mean - picture %+.1f %+.1f %+.1f" % tuple(r["rgb_mean_minus_picture"]), flush=True)
json.dump({"picture": PIC, "size": [W, H], "rows": rows}, open(os.path.join(OUT, "fits.json"), "w"), indent=1)
say("done")
