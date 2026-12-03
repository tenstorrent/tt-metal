#!/usr/bin/env python
"""end1182.py <device .fwd.pt> <fwd-0-devtext.npy> <reference folder> <out.txt>: task #1182, forward 1's clean
estimates side by side. CPU only, reads only.

Three pairs per stream (video, audio), each with PCC, relative error |a - b| / |b| and the least-squares scale:
  device           against ComfyUI's saved x0-0          (must repeat task #1176's fwd-check.txt: the layout check)
  ComfyUI-devtext  against ComfyUI's saved x0-0          (must repeat done.json's clean_video / clean_audio)
  device           against ComfyUI-devtext               (new: both sides on the device's text rows)
The device's clean estimate is sample + sigma * model_output of forward 1 (cmp1125.py). Layouts as cmp1125.py: video
(1, 24, T, H, W) -> frame-major rows of 96 (patch 1x2x2); audio (1, 32, 2, A) -> [2A, 32]; ComfyUI's clean audio is 4
times ours. fwd-0-devtext.npy is ComfyUI's packed output: video values first, then audio.
Run with -I from a folder that holds no downloaded tree; .npy with pickle off, torch.load weights_only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

SHIFT_RATIO = 4.0
VIDEO, AUDIO = (1, 24, 32, 16, 28), (1, 32, 2, 178)


def video_rows(x):
    b, c, t, h, w = x.shape
    x = x.reshape(b, c, t, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, c * 4)


def audio_rows(x):
    return x[0].permute(1, 2, 0).reshape(-1, x.shape[1])


def pair(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.shape != b.shape:
        raise SystemExit(f"shapes differ: {tuple(a.shape)} {tuple(b.shape)}")
    return {
        "pcc": float(torch.corrcoef(torch.stack([a, b]))[0, 1]),
        "rel_err": float((a - b).norm() / b.norm()),
        "scale": float((a * b).sum() / (b * b).sum()),
    }


def main():
    fwd, devtext, ref, out = (Path(p) for p in sys.argv[1:5])
    kept = torch.load(fwd, map_location="cpu", weights_only=True)
    packed = torch.from_numpy(np.load(devtext, allow_pickle=False)).double().flatten()
    n_video = int(np.prod(VIDEO))
    if packed.numel() != n_video + int(np.prod(AUDIO)):
        raise SystemExit(f"packed output has {packed.numel()} values")
    comfy = {
        "video": video_rows(packed[:n_video].reshape(VIDEO)),
        "audio": audio_rows(packed[n_video:].reshape(AUDIO)) / SHIFT_RATIO,
    }
    saved = {
        "video": video_rows(torch.from_numpy(np.load(ref / "x0-0-video.npy", allow_pickle=False)).double()),
        "audio": audio_rows(torch.from_numpy(np.load(ref / "x0-0-audio.npy", allow_pickle=False)).double()) / SHIFT_RATIO,
    }
    res, lines = {}, []
    for stream in ("video", "audio"):
        f = [f for f in kept[stream] if int(f["i"]) == 0][0]
        sigma = float(f["sigma"])
        device = f["sample"].double() + sigma * f["model_output"].double()
        res[stream] = {
            "sigma": sigma,
            "device_vs_saved": pair(device, saved[stream]),
            "devtext_vs_saved": pair(comfy[stream], saved[stream]),
            "device_vs_devtext": pair(device, comfy[stream]),
        }
        for key, label in (
            ("device_vs_saved", "device against ComfyUI's saved x0-0 (each side on its own text rows)"),
            ("devtext_vs_saved", "ComfyUI on the device's text rows against ComfyUI's saved x0-0"),
            ("device_vs_devtext", "device against ComfyUI on the device's text rows (equal text rows)"),
        ):
            p = res[stream][key]
            lines.append(f"{stream} forward 1 clean estimate, {label}: PCC {p['pcc']:.7f}  rel err {p['rel_err']:.6f}  scale {p['scale']:.5f}")
    out.write_text("\n".join(lines) + "\n")
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
