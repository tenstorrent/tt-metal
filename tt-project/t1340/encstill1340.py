#!/usr/bin/env python3
"""FastH3 task #1340, extra test "enc-still" (plan: EXTRA-ENC-STILL.txt beside the rule file; outside the rule).

A perfectly still 256x256 video of the sign text (or of the leaves) through the authors' VAE on the CPU:
encode (the posterior's mode), then decode, pasted at its place into an empty 1344x768 frame for wobble1320.py.
The chunks of a still video are identical, so each is computed once.

  encstill1340.py text | leaves [lx]   (through tt-project/harness/bin/fasth3-cpu, python3 -I)

With "lx" the still picture is LightX2V's frame of the same scene (plan: EXTRA-2-LX-STILL.txt), outputs enc-still-lx-*.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulse1340 as p  # noqa: E402

SRC = "/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.yuv"
SRCS = {"": SRC, "lx": "/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv"}
FRAME, W, H, T = 70, 1344, 768, 243
CROPS = {"text": (1088, 272), "leaves": (0, 256)}                                  # x0, y0 of the 256x256 crop
CELLS = {"text": (slice(2, 14), slice(4, 16)), "leaves": (slice(1, 13), slice(0, 12))}  # the rule's cells, in the crop
T0, LATENT, STEP, JOIN = 24, (5, 9, 13), (0, 1), (0, 1, 3)


def crop_rgb(name, SRC=SRC):
    """Frame FRAME of the lossless device clip, cropped: BT.601 limited yuv420p -> RGB 0-1, [3, 256, 256]."""
    x0, y0 = CROPS[name]
    size = W * H * 3 // 2
    assert os.path.getsize(SRC) == size * T, os.path.getsize(SRC)
    with open(SRC, "rb") as f:
        f.seek(FRAME * size)
        buf = np.frombuffer(f.read(size), np.uint8)
    y = buf[:W * H].reshape(H, W)[y0:y0 + 256, x0:x0 + 256].astype(np.float32)
    c = buf[W * H:].reshape(2, H // 2, W // 2)[:, y0 // 2:y0 // 2 + 128, x0 // 2:x0 // 2 + 128].astype(np.float32)
    u, v = (c[i].repeat(2, 0).repeat(2, 1) for i in (0, 1))
    yy, cb, cr = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
    rgb = np.stack([yy + 1.402 * cr, yy - 0.344136 * cb - 0.714136 * cr, yy + 1.772 * cb]).clip(0, 1)
    return torch.from_numpy(rgb)


def once(fn, stats, tag):
    """Wrap a per-chunk VAE call so identical inputs are computed once."""
    seen = {}

    def run(x):
        key = hashlib.sha256(np.ascontiguousarray(x.numpy()).tobytes()).hexdigest()
        if key not in seen:
            t0 = time.time()
            seen[key] = fn(x)
            stats[tag + "_passes"] = stats.get(tag + "_passes", 0) + 1
            p.log(tag, "pass", tuple(x.shape), "->", tuple(seen[key].shape), f"{time.time() - t0:.0f} s")
        else:
            stats[tag + "_reused"] = stats.get(tag + "_reused", 0) + 1
        return seen[key].clone()

    return run


def levels(win):
    """wobble1320.py's series and levels on a window [T, h, w] (any dtype), frames after T0."""
    win = win.astype(np.float32)
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    s = np.concatenate([[np.nan], np.abs(d).mean((1, 2))])
    t = np.arange(T0 + 1, len(s))

    def level(phases, inside=True):
        hit = np.isin(t % 17, phases)
        return float(s[t[hit if inside else ~hit]].mean())

    out = {"L_latent": level(LATENT), "plain": level(JOIN + LATENT, inside=False), "L_step": level(STEP),
           "L_fade": level((3,)), "F": float(s[T0 + 1:].mean())}
    out["P"] = out["L_latent"] - out["plain"]
    out["R"] = out["L_latent"] / max(out["plain"], 0.02)
    out["profile17"] = [float(s[t[t % 17 == k]].mean()) for k in range(17)]
    return out


def main():
    name = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    stem = f"enc-still-{tag}-{name}" if tag else f"enc-still-{name}"
    x0, y0 = CROPS[name]
    out = os.path.join(p.OUT, stem + ".yuv")
    if os.path.exists(out):
        return p.log(name, "already there")
    torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_grad_enabled(False)
    os.makedirs(p.OUT, exist_ok=True)
    rgb = crop_rgb(name, SRCS[tag])
    x = ((rgb[None, :, None] - p.PIXEL_MEAN) / p.PIXEL_STD).repeat(1, 1, T, 1, 1).contiguous()
    vae = p.load_vae()
    p.wait_for_memory()
    stats = {}
    vae._encode_clip = once(vae._encode_clip, stats, "encode")
    vae._decode_clip = once(vae._decode_clip, stats, "decode")
    t0 = time.time()
    z = vae.encode(x).latent_dist.mode()
    p.log(name, "encoded", tuple(x.shape), "->", tuple(z.shape), f"{time.time() - t0:.0f} s")
    video = vae.decode(z.contiguous(), return_dict=False)[0]
    frames = min(T, video.shape[2])
    p.log(name, "decoded", tuple(video.shape), f"{time.time() - t0:.0f} s", json.dumps(stats))
    assert frames >= 119 and video.shape[-2:] == (256, 256), video.shape

    # latent side: the still video's own code, in the normalized units of latent-change.json
    cfg = json.load(open(os.path.join(p.VAE, "config.json")))
    mean = torch.tensor(cfg["latents_mean"]).view(1, 24, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, 24, 1, 1, 1)
    zn = ((z - mean) / std)[0].numpy()                                   # [24, Tl, 16, 16]
    np.save(os.path.join(p.OUT, stem + ".latents.npy"), zn)
    ys, xs = CELLS[name]
    step = np.abs(zn[:, 1:] - zn[:, :-1])                                # step into latent j = index + 1
    j = np.arange(1, zn.shape[1])
    keep = j >= 7
    e_cells = {str(m): float(step[:, keep & (j % 5 == m)][:, :, ys, xs].mean()) for m in range(5)}
    e_crop = {str(m): float(step[:, keep & (j % 5 == m)].mean()) for m in range(5)}
    lat = {"latent_frames": int(zn.shape[1]), "e_cells_by_j_mod_5": e_cells, "e_crop_by_j_mod_5": e_crop,
           "e_cells_latent_starts": float(np.mean([e_cells[m] for m in "234"])),
           "e_cells_chunk_starts": float(np.mean([e_cells[m] for m in "01"])),
           "rms_cells": float(np.sqrt((zn[:, :, ys, xs] ** 2).mean())),
           "period5_max_diff": float(np.abs(zn[:, 10:15] - zn[:, 5:10]).max())}

    # picture side: paste the crop into an empty frame, as stored yuv420p; float Y of the window beside it
    planes, yf = p.bt601(p.to_unit(video[:, :, :frames]))
    wx, wy, size = p.WINDOWS[name]
    win = yf[:, wy - y0:wy - y0 + size, wx - x0:wx - x0 + size].numpy()
    np.save(os.path.join(p.OUT, f"{stem}.{name}-y-float.npy"), win)
    src_y = 16 + 219 * (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
    err = (yf - src_y[None]).abs()
    sw = src_y[wy - y0:wy - y0 + size, wx - x0:wx - x0 + size]
    lap = (4 * sw[1:-1, 1:-1] - sw[:-2, 1:-1] - sw[2:, 1:-1] - sw[1:-1, :-2] - sw[1:-1, 2:]).abs().mean()
    canvas = [np.zeros((frames, H, W), np.uint8), np.full((frames, H // 2, W // 2), 128, np.uint8),
              np.full((frames, H // 2, W // 2), 128, np.uint8)]
    canvas[0][:, y0:y0 + 256, x0:x0 + 256] = planes[0]
    for k in (1, 2):
        canvas[k][:, y0 // 2:y0 // 2 + 128, x0 // 2:x0 // 2 + 128] = planes[k]
    p.write_yuv(canvas, out)
    rec = {"name": name, "source": SRCS[tag], "source_window_mean_abs_laplacian_y": float(lap),
           "source_frame": FRAME, "crop": [x0, y0, 256], "frames": frames, "seconds": time.time() - t0,
           **stats, "latent": lat, "float_y": levels(win),
           "stored_y": levels(canvas[0][:, wy:wy + size, wx:wx + size]),
           "round_trip_mean_abs_error_y": float(err.mean()), "round_trip_max_abs_error_y": float(err.max())}
    json.dump(rec, open(os.path.join(p.PRIV, stem + ".json"), "w"), indent=1)
    p.log(name, "written", out, "float Y", json.dumps({k: round(v, 4) for k, v in rec["float_y"].items() if k != "profile17"}),
          "latent", json.dumps(lat["e_cells_by_j_mod_5"]))


if __name__ == "__main__":
    main()
