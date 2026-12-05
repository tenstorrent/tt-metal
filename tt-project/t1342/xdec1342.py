#!/usr/bin/env python3
"""Task 1342: decode a device twin's final latents with the reference VAE on CPU (ComfyUI's VAE code, fp32).

The tree's rows (the rows its own decode took, saved by drive_t1342.py as NAME.lat.npy, in the model's normalized
latent space, one row per spatial patch in t, h, w order) are put back into ComfyUI's layout (1, C, T, H, W); ComfyUI's
latent format for this model has scale 1 and no shift, so the rows go to `vae.decode` as they are, as the sampler's
output does in the card's workflow. Frames are written as PNG, the way ref1342.py's decode stage writes them.

  xdec1342.py --comfy DIR --vae FILE --lat NAME.lat.npy --json NAME.json --out DIR [--threads 4]
"""
import argparse
import json
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--comfy", required=True)
p.add_argument("--vae", required=True)
p.add_argument("--lat", required=True)
p.add_argument("--json", required=True)
p.add_argument("--out", required=True)
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()

sys.argv = [sys.argv[0], "--cpu", "--fp32-unet", "--fp32-vae", "--fp32-text-enc", "--disable-dynamic-vram"]
sys.path.insert(0, a.comfy)
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from PIL import Image  # noqa: E402

rec = json.load(open(a.json))
frames, height, width, cond = (int(v) for v in rec["decode_geometry"])
rows = torch.from_numpy(np.load(a.lat, allow_pickle=False)).float()
rows = rows.reshape(-1, rows.shape[-1])[cond:]
area = frames * height * width // rows.shape[0]  # latent pixels a row holds: the tree's spatial patch, 1 or 2x2
side = int(round(area ** 0.5))
channels = rows.shape[-1] // area
assert side * side == area and rows.shape[0] * area == frames * height * width and channels * area == rows.shape[-1], (
    tuple(rows.shape), frames, height, width, cond)
# the inverse of the tree's patchify_video_latents (packing.py: unpatchify_video_tokens), temporal patch 1
video = rows.reshape(1, frames, height // side, width // side, channels, 1, side, side).permute(0, 4, 1, 5, 2, 6, 3, 7)
video = video.reshape(1, channels, frames, height, width).contiguous()
sd, metadata = comfy.utils.load_torch_file(a.vae, return_metadata=True)
vae = comfy.sd.VAE(sd=sd, metadata=metadata)
t = time.time()
with torch.no_grad():
    images = vae.decode(video)
if len(images.shape) == 5:
    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
for i, frame in enumerate(images):
    Image.fromarray((frame.clamp(0, 1) * 255.0).round().byte().cpu().numpy()).save(os.path.join(a.out, "frames", f"{i:04d}.png"))
out = {"latents": a.lat, "latent_shape": list(video.shape), "condition_rows_dropped": cond, "frames": int(images.shape[0]),
       "size": [int(images.shape[2]), int(images.shape[1])], "decode_seconds": round(time.time() - t, 1), "vae": a.vae}
with open(os.path.join(a.out, "xdec.json.tmp"), "w") as f:
    json.dump(out, f)
os.replace(os.path.join(a.out, "xdec.json.tmp"), os.path.join(a.out, "xdec.json"))
print("xdec1342", json.dumps(out), flush=True)
