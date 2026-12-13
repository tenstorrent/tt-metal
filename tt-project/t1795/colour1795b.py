#!/usr/bin/env python
"""t1795 supplement to colour1795.py.

1. The whole pixel tensor each path hands to the VAE (colour1795.py hooks the encoder, which sees 256x256 tiles):
   an encoder stand-in records the argument of each path's encode call.  No VAE runs for this part.
   (The device's rows of record against CPU rows are in colour1795.py.)

usage: colour1795b.py <tree at origin/ltx-rt>      (CPU only; run it through fasth3-cpu, after colour1795.py)
"""
import glob
import importlib
import json
import os
import sys
import time
import types

import numpy as np
import torch
from PIL import Image, ImageOps

TREE = sys.argv[1]
OUT = "/home/smarton/fasth3/data/ref-colour"
VAE_DIR = "/home/smarton/models/minimax-h3/vae"
ARM = "/home/smarton/fasth3/data/t1524/lxr-fl"
PIC, PIC_LAST = ARM + "/anchor-first.png", ARM + "/anchor-last.png"
JPG = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
SHEET = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/sheet.jpg"
W, H = 1344, 768
torch.set_num_threads(4)
torch.set_grad_enabled(False)

for name in ("models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3"):
    mod = types.ModuleType(name)
    mod.__path__ = [os.path.join(TREE, *name.split("."))]
    sys.modules[name] = mod
P = "models.tt_dit.pipelines.minimax_h3."
cond = importlib.import_module(P + "conditioning")
packing = importlib.import_module(P + "packing")
pref = importlib.import_module(P + "packing_ref2va")
refs = importlib.import_module(P + "references")
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition  # noqa: E402
from diffusers.utils import load_image  # noqa: E402

A_MEAN, A_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
res, t0 = {}, time.time()


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


def save():
    tmp = OUT + "/colour1795b.json.tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, OUT + "/colour1795b.json")


def stats(t):
    c = t.float().reshape(-1, 3, t.shape[-2] * t.shape[-1] * t.shape[-3])
    return {
        "shape": list(t.shape),
        "min": [round(float(v), 6) for v in c.amin(dim=(0, 2))],
        "max": [round(float(v), 6) for v in c.amax(dim=(0, 2))],
        "mean": [round(float(v), 6) for v in c.mean(dim=(0, 2))],
    }


def rows_cmp(a, b):
    a, b = a.reshape(-1, a.shape[-1]).float(), b.reshape(-1, b.shape[-1]).float()
    d = a - b
    return {
        "pcc": round(float(np.corrcoef(a.flatten().double().numpy(), b.flatten().double().numpy())[0, 1]), 6),
        "max_abs_diff": round(float(d.abs().max()), 6),
        "mean_offset": round(float(d.mean()), 6),
        "max_abs_mean_offset_per_row_channel": round(float(d.mean(dim=0).abs().max()), 6),
        "rows": list(a.shape),
    }


# ------------------------------------------------------------- 1. whole pixel tensors, an encoder stand-in records them
seen = []


def fake_clip(px):  # stands in for the spatial VAE encode: (1, 3, 1, H, W) pixels -> [mean, logvar] moments
    seen.append(px.detach().clone())
    return torch.zeros(px.shape[0], 48, 1, px.shape[-2] // 16, px.shape[-1] // 16)


class _Posterior:
    def __init__(self, px):
        self.px = px

    def sample(self, generator=None):
        return torch.zeros(self.px.shape[0], 24, 1, self.px.shape[-2] // 16, self.px.shape[-1] // 16)


def _fake_encode(px, return_dict=False):
    seen.append(px.detach().clone())
    return (_Posterior(px),)


fake_vae = types.SimpleNamespace(
    config=types.SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24), encode=_fake_encode
)
ZERO, ONE = [0.0] * 24, [1.0] * 24


def px_keyframe(img, stretch):
    seen.clear()
    key = packing.prepare_keyframe_image(ImageOps.exif_transpose(img).convert("RGB"), H, W, stretch=stretch)
    cond.encode_keyframes([key], fake_clip, ZERO, ONE, (1, 2, 2))
    return seen[-1]


def px_reference(img, anchor):
    seen.clear()
    prepared, _ = refs.prepare_references(
        [pref.MiniMaxH3Reference(image=img, anchor=anchor)], 243, 16000, target_height=H, target_width=W
    )
    refs.encode_references(
        prepared, encode_clip=fake_clip, encode_video=None, encode_audio=None, latents_mean=ZERO, latents_std=ONE,
        audio_latents_mean=[0.0] * 32, audio_latents_std=[1.0] * 32, patch_size=(1, 2, 2),
    )  # fmt: skip
    return seen[-1]


def px_authors(img):
    seen.clear()
    encode_vae_condition(fake_vae, torch.from_numpy(np.array(img)).permute(2, 0, 1)[None, :, None], A_MEAN, A_STD)
    return seen[-1]


def diff(a, b):
    return float((a - b).abs().max()) if a.shape == b.shape else f"other size {list(a.shape)} vs {list(b.shape)}"


k = px_keyframe(Image.open(PIC), True)
ra = px_reference(Image.open(PIC), "first")
rf = px_reference(Image.open(PIC), None)
au = px_authors(load_image(PIC))
res["picture_whole_tensor"] = {
    "file": PIC,
    "start_picture_path": stats(k),
    "reference_anchored": stats(ra),
    "reference_free": stats(rf),
    "authors": stats(au),
    "max_abs_diff": {
        "start_vs_reference_anchored": diff(k, ra),
        "start_vs_reference_free": diff(k, rf),
        "start_vs_authors": diff(k, au),
    },
}
log(json.dumps(res["picture_whole_tensor"]))
# the 1920x1088 source: the only difference is the geometry of the resize
j_st, j_co = px_keyframe(Image.open(JPG), True), px_keyframe(Image.open(JPG), False)
j_ra = px_reference(Image.open(JPG), "first")
res["source_jpg_whole_tensor"] = {
    "file": JPG,
    "start_picture_stretched": stats(j_st),
    "later_picture_cover_crop": stats(j_co),
    "reference_anchored": stats(j_ra),
    "max_abs_diff": {"cover_crop_vs_reference_anchored": diff(j_co, j_ra), "stretched_vs_reference_anchored": diff(j_st, j_ra)},
}
log(json.dumps(res["source_jpg_whole_tensor"]))
# a sheet as a free reference picture: the range of its tensor against the range of its file
save()
try:
    sheet = Image.open(SHEET)
    s_rf = px_reference(sheet, None)
    back = (s_rf[0, :, 0] * torch.tensor(A_STD).view(3, 1, 1) + torch.tensor(A_MEAN).view(3, 1, 1)) * 255
    res["sheet_free_reference"] = {
        "file": SHEET,
        "file_size": list(sheet.size),
        "tensor": stats(s_rf),
        "tensor_mapped_back_to_levels_min_max": [round(float(back.min()), 3), round(float(back.max()), 3)],
        "file_levels_min_max": [int(np.asarray(sheet.convert("RGB")).min()), int(np.asarray(sheet.convert("RGB")).max())],
    }
    log(json.dumps(res["sheet_free_reference"]))
except Exception as e:  # a free picture's size may not suit the stand-in encoder
    res["sheet_free_reference_error"] = repr(e)[:300]
    log("sheet part failed", repr(e)[:300])
save()
# frames of the video files colour1795.py wrote, as a reference video's frames reach the encoder
res["video_whole_tensor"] = {}
for path in sorted(glob.glob(OUT + "/v-*.mp4")):
    if "device-frames" in path:
        continue
    frames, fps, _ = pref.decode_reference_video(path)
    f = px_keyframe(Image.fromarray(frames[len(frames) // 2]), True)
    res["video_whole_tensor"][os.path.basename(path)] = {
        "frame": stats(f),
        "max_abs_diff_vs_picture": diff(f, k),
        "mean_diff_vs_picture_per_channel": [round(float(v), 5) for v in (f - k).mean(dim=(0, 2, 3, 4))],
    }
    log(os.path.basename(path), json.dumps(res["video_whole_tensor"][os.path.basename(path)]))
save()

# The device's rows of record against CPU fp32 are in colour1795.py (key device_rows_1524): this script loads no VAE.
res["wall_s"] = round(time.time() - t0, 1)
save()
log("DONE")
