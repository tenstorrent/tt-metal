#!/usr/bin/env python3
"""t924: per-layer CPU reference of the official Sol-H3-VAE decoder on a latent crop.

Runs the reviewed copy of NVIDIA's decoder that #915 pinned (solref915.load_model checks its sha256) on the first
T,H,W latents of a saved pipeline latent, and saves what the device driver compares against:
  layerNN.pt  {"x": tokens after layer NN in clip order (t, h, w), [T*H*W, 2048]; "g": the blocks' globals,
              [blocks*5, 2048]} float32
  pixels.pt   the decoded crop (3, frames, H*16, W*16) as pixels in [0, 1] before the clamp, float32
  meta.json, done
Run with `python -I` (the decoder code and weights are a download): paths are arguments.
"""
import argparse
import importlib.util
import json
import os
import time

import torch

ap = argparse.ArgumentParser()
for name in ("solref", "code", "weights", "config", "latent", "out"):
    ap.add_argument(f"--{name}", required=True)
ap.add_argument("--crop", default="42,32,16")
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)

spec = importlib.util.spec_from_file_location("solref915", args.solref)
solref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solref)

cfg = json.load(open(args.config))
frames, height, width = (int(v) for v in args.crop.split(","))
z = torch.load(args.latent, map_location="cpu").float()[:, :, :frames, :height, :width]
mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)
z = ((z - mean) / std).transpose(1, 2).contiguous()

os.makedirs(args.out, exist_ok=True)
dec = solref.load_model(args.code, args.weights, cfg, 6)
layer = dec._layer
started = time.time()


def save(obj, name):
    path = os.path.join(args.out, name)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def stepped(li, blk, x, g):
    x, g = layer(li, blk, x, g)
    save({"x": x[0].reshape(-1, x.shape[-1]).float().clone(), "g": g[0].reshape(-1, g.shape[-1]).float().clone()},
         f"layer{li:02d}.pt")
    print(f"[t924] layer {li}: x {tuple(x.shape)} g {tuple(g.shape)} at {time.time() - started:.0f} s", flush=True)
    return x, g


dec._layer = stepped
with torch.inference_mode():
    out = dec(z)[0].float()
img_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
img_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
save((out * img_std + img_mean).clone(), "pixels.pt")
json.dump({"crop": [frames, height, width], "pixels": list(out.shape), "latent": args.latent,
           "seconds": round(time.time() - started, 1)}, open(os.path.join(args.out, "meta.json"), "w"))
open(os.path.join(args.out, "done"), "w").close()
print(f"[t924] reference done: pixels {tuple(out.shape)} in {time.time() - started:.0f} s", flush=True)
