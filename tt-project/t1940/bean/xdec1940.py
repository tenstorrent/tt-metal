#!/usr/bin/env python3
"""Task 1940: decode the device's final video rows with the reference VAE on CPU (ComfyUI's VAE code, fp32).

Task 1342's xdec1342.py with two changes: `--tail K` decodes only the last K latent frames (the short first read; the
full decode says whether it is faithful), and the frames are written as one frames.npy in the device's own output
layout (yuv420 planar, BT.601 limited range, chroma as the 2x2 mean: the maths of the tree's rgb_to_yuv op and of its
host twin `to_yuv420` in test_temporal_stream_minimax_h3.py), so the same export chain runs on both.

The tree's rows (the rows its own decode took, in the model's normalized latent space, one row per spatial patch in
t, h, w order) are put back into ComfyUI's layout (1, C, T, H, W); ComfyUI's latent format for this model has scale 1
and no shift, so the rows go to `vae.decode` as they are, as the sampler's output does in the card's workflow.

  xdec1940.py --comfy DIR --vae FILE --lat NAME.lat.npy --json NAME.json --out DIR [--threads 13] [--tail K]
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
p.add_argument("--threads", type=int, default=13)
p.add_argument("--tail", type=int, default=0)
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


def to_yuv420(rgb):  # (N, H, W, 3) float in [0, 1] -> (N, H*3//2, W) uint8, I420 (Y, Cb, Cr)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16.0 + 219.0 * (0.299 * r + 0.587 * g + 0.114 * b)
    cb = 128.0 + 224.0 * (-0.168736 * r - 0.331264 * g + 0.5 * b)
    cr = 128.0 + 224.0 * (0.5 * r - 0.418688 * g - 0.081312 * b)
    n, h, w = y.shape
    sub = lambda c: c.reshape(n, h // 2, 2, w // 2, 2).mean(dim=(2, 4))  # noqa: E731
    q = lambda c: c.round().clamp(0, 255).to(torch.uint8)  # noqa: E731
    out = torch.empty((n, h * 3 // 2, w), dtype=torch.uint8)
    out[:, :h] = q(y)
    out[:, h:h + h // 4] = q(sub(cb)).reshape(n, h // 4, w)
    out[:, h + h // 4:] = q(sub(cr)).reshape(n, h // 4, w)
    return out.numpy()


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
if a.tail:
    assert 0 < a.tail <= frames, (a.tail, frames)
    video = video[:, :, frames - a.tail:].contiguous()
print("xdec1940 start", json.dumps({"latent_shape": list(video.shape), "tail": a.tail, "threads": a.threads}), flush=True)
sd, metadata = comfy.utils.load_torch_file(a.vae, return_metadata=True)
vae = comfy.sd.VAE(sd=sd, metadata=metadata)
t = time.time()
with torch.no_grad():
    images = vae.decode(video)
if len(images.shape) == 5:
    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
seconds = round(time.time() - t, 1)
images = images.float().clamp(0, 1)
os.makedirs(a.out, exist_ok=True)
yuv = to_yuv420(images)
np.save(os.path.join(a.out, "frames.tmp.npy"), yuv)
os.replace(os.path.join(a.out, "frames.tmp.npy"), os.path.join(a.out, "frames.npy"))
out = {"latents": a.lat, "latent_shape": list(video.shape), "latent_frames_all": frames, "tail": a.tail,
       "condition_rows_dropped": cond, "frames": int(images.shape[0]), "size": [int(images.shape[2]), int(images.shape[1])],
       "decode_seconds": seconds, "threads": a.threads, "vae": a.vae, "dtype": str(next(iter(sd.values())).dtype),
       "rgb_mean": round(float(images.mean()), 5), "load": open("/proc/loadavg").read().split()[:3]}
with open(os.path.join(a.out, "xdec.json.tmp"), "w") as f:
    json.dump(out, f)
os.replace(os.path.join(a.out, "xdec.json.tmp"), os.path.join(a.out, "xdec.json"))
print("xdec1940", json.dumps(out), flush=True)
