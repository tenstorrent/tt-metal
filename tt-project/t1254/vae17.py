#!/usr/bin/env python3
"""Task 1254: the authors' VAE on CPU, for RULE-VAE17's two tests.

Run with the authors' environment (diffusers 0.40.0), through fasth3-cpu:
  fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B vae17.py <stage> [<stage> ...]
Stages:
  check  one tile of job 366's first decode against the device's frames (is the row unpack right?)
  S      the ex4 start picture x 124, encode -> mode -> decode
  R7     the authors' HyperFlow CPU clip from its frame 7 on (107 frames), encode -> mode -> decode
  R      the same clip whole (124 frames), encode -> mode -> decode
  L      job 366's kept rows, latent frames 0-21, decode at 1344x768

Each single decode's raw output (28 frames, float32, before the join) is saved under <stage>/dec/, so the
join can be redone off line, and a stage that was stopped goes on where it was. Safetensors only; .npy is
read with allow_pickle off. Nothing is written outside OUT.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch.set_num_threads(4)
torch.set_grad_enabled(False)

OUT = "/home/smarton/fasth3/data/t1254"
VAE = "/home/smarton/models/minimax-h3/vae"
PICTURE = "/home/smarton/fasth3/data/t1124/ex4-first-448x256.png"
REAL = "/home/smarton/fasth3/data/t1124/ref-ex4-hf/frames"
ROWS = "/home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.rows.npy"
DEV_YUV = "/home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv"
PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
MIN_FREE_GB = 80


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_for_memory():
    while True:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                free = int(line.split()[1]) / 1e6
        if free >= MIN_FREE_GB:
            return
        log(f"free host memory {free:.0f} GB under {MIN_FREE_GB} GB: waiting")
        time.sleep(60)


def load_vae():
    from diffusers import AutoencoderKLMiniMaxH3

    vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE, torch_dtype=torch.float32, local_files_only=True)
    vae.eval()
    log("vae loaded; tiling", vae.use_tiling, "tile", vae.tile_sample_min_height, vae.tile_sample_min_width,
        "overlap", vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width)
    return vae


def capture(vae, folder):
    """Save every single decode's raw output; a saved one is returned instead of decoded again.

    Identical inputs (the static clip's chunks) are decoded once: the second is decoded again as a check
    that the decode is deterministic, later ones reuse the first.
    """
    os.makedirs(folder, exist_ok=True)
    inner = vae._decode_clip
    state = {"n": 0, "by_hash": {}, "calls": [], "checked": False}

    def wrapped(z):
        i = state["n"]
        state["n"] += 1
        key = hashlib.sha256(z.contiguous().numpy().tobytes()).hexdigest()
        if key in state["by_hash"]:
            name = state["by_hash"][key]
            out = torch.from_numpy(np.load(os.path.join(folder, name), allow_pickle=False))
            if not state["checked"]:
                wait_for_memory()
                again = inner(z)
                state["checked"] = True
                log(f"decode {i}: same input as {name}; decoded again, max |difference| "
                    f"{float((again - out).abs().max()):.3g}")
            else:
                log(f"decode {i}: same input as {name}, reused")
        else:
            name = f"{i:02d}.npy"
            path = os.path.join(folder, name)
            if os.path.exists(path):
                out = torch.from_numpy(np.load(path, allow_pickle=False))
                log(f"decode {i}: read back {name}")
            else:
                wait_for_memory()
                out = inner(z).to(torch.float32)
                tmp = path + ".tmp.npy"
                np.save(tmp, out.numpy())
                os.replace(tmp, path)
                log(f"decode {i}: in {tuple(z.shape)} out {tuple(out.shape)} saved {name}")
            state["by_hash"][key] = name
        state["calls"].append(name)
        json.dump(state["calls"], open(os.path.join(folder, "calls.json"), "w"))
        return out

    vae._decode_clip = wrapped
    return lambda: setattr(vae, "_decode_clip", inner)


def to_unit(video):
    """Decoder output -> RGB in 0-1, as the authors' pipeline does."""
    return (video.float() * PIXEL_STD + PIXEL_MEAN).clamp(0, 1)


def save_pngs(unit, folder):
    os.makedirs(folder, exist_ok=True)
    u8 = torch.round(unit[0] * 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()  # T H W 3
    for t in range(u8.shape[0]):
        Image.fromarray(u8[t]).save(os.path.join(folder, f"{t:04d}.png"))
    return u8.shape[0]


def bt601(unit):
    """RGB 0-1 [1,3,T,H,W] -> yuv420p limited range, uint8 planes (Y [T,H,W], U and V [T,H/2,W/2])."""
    r, g, b = unit[0, 0], unit[0, 1], unit[0, 2]
    y = 16 + 219 * (0.299 * r + 0.587 * g + 0.114 * b)
    u = 128 + 224 * (-0.168736 * r - 0.331264 * g + 0.5 * b)
    v = 128 + 224 * (0.5 * r - 0.418688 * g - 0.081312 * b)
    pool = torch.nn.functional.avg_pool2d
    planes = [y, pool(u[None], 2)[0], pool(v[None], 2)[0]]
    return [torch.round(p).clamp(0, 255).to(torch.uint8).numpy() for p in planes]


def write_yuv(planes, path):
    y, u, v = planes
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        for t in range(y.shape[0]):
            f.write(y[t].tobytes())
            f.write(u[t].tobytes())
            f.write(v[t].tobytes())
    os.replace(tmp, path)


def pixels_from_pngs(paths):
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)[None].float() / 255  # 1 3 T H W
    return (x - PIXEL_MEAN) / PIXEL_STD


def round_trip(vae, name, paths):
    folder = os.path.join(OUT, name)
    if os.path.exists(os.path.join(folder, "done")):
        log(name, "already done")
        return
    os.makedirs(folder, exist_ok=True)
    json.dump(paths, open(os.path.join(folder, "input.json"), "w"))
    lat_path = os.path.join(folder, "lat.npy")
    if os.path.exists(lat_path):
        lat = torch.from_numpy(np.load(lat_path, allow_pickle=False))
        log(name, "latents read back", tuple(lat.shape))
    else:
        wait_for_memory()
        x = pixels_from_pngs(paths)
        log(name, "encode", tuple(x.shape))
        lat = vae.encode(x).latent_dist.mode()
        np.save(lat_path + ".tmp.npy", lat.numpy())
        os.replace(lat_path + ".tmp.npy", lat_path)
        log(name, "latents", tuple(lat.shape), "mean", float(lat.mean()), "std", float(lat.std()))
    undo = capture(vae, os.path.join(folder, "dec"))
    try:
        video = vae.decode(lat, return_dict=False)[0]
    finally:
        undo()
    n = save_pngs(to_unit(video), os.path.join(folder, "frames"))
    log(name, "decoded", tuple(video.shape), "frames written", n, "of", len(paths), "input frames")
    open(os.path.join(folder, "done"), "w").write(f"{n}\n")


def job366_latents():
    """Rows -> latents as the device's decode does: drop the start picture's 1008 rows, undo the 2x2
    patches, x std + mean."""
    rows = np.load(ROWS, mmap_mode="r", allow_pickle=False)
    assert rows.shape == (73 * 1008, 96), rows.shape
    z = torch.from_numpy(np.ascontiguousarray(rows[1008:])).float()
    z = z.reshape(1, 72, 24, 42, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, 72, 48, 84)
    cfg = json.load(open(os.path.join(VAE, "config.json")))
    mean = torch.tensor(cfg["latents_mean"]).view(1, 24, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, 24, 1, 1, 1)
    return z * std + mean


def device_luma(t, w=1344, h=768):
    frame = w * h * 3 // 2
    y = np.memmap(DEV_YUV, dtype=np.uint8, mode="r", offset=t * frame, shape=(h, w))
    return (np.asarray(y, dtype=np.float32) - 16) * 255 / 219


def stage_check(vae):
    """One 256x256 tile (top left) of the first decode against the device's frames 0-16 there. A wrong
    unpack gives noise: stop before the long decode."""
    folder = os.path.join(OUT, "L")
    os.makedirs(folder, exist_ok=True)
    out_path = os.path.join(folder, "check.json")
    if os.path.exists(out_path):
        log("check already done:", open(out_path).read().strip())
        return
    z = job366_latents()
    wait_for_memory()
    tile = vae.decoder(vae.post_quant_conv(z[:, :, 0:7, 0:16, 0:16]))
    log("check: tile out", tuple(tile.shape))
    unit = to_unit(tile[:, :, 3:20])  # frames 0-16 of the clip
    y = (0.299 * unit[0, 0] + 0.587 * unit[0, 1] + 0.114 * unit[0, 2]).numpy() * 255
    res = {}
    for t in (0, 1, 8, 16):
        d = device_luma(t)[:192, :192] - y[t][:192, :192]  # away from the tile's inner edges
        res[t] = round(float(10 * np.log10(255.0**2 / max(float((d * d).mean()), 1e-12))), 2)
    log("check: PSNR of luma, device frame against the CPU tile, by frame:", res)
    json.dump(res, open(out_path, "w"))
    if min(res.values()) < 20:
        raise SystemExit("check failed: the CPU tile does not match the device's frames; the unpack is wrong")


def stage_L(vae):
    folder = os.path.join(OUT, "L")
    if os.path.exists(os.path.join(folder, "done")):
        log("L already done")
        return
    z = job366_latents()[:, :, 0:22].contiguous()
    log("L latents", tuple(z.shape), "mean", float(z.mean()), "std", float(z.std()))
    undo = capture(vae, os.path.join(folder, "dec"))
    try:
        video = vae.decode(z, return_dict=False)[0]
    finally:
        undo()
    write_yuv(bt601(to_unit(video)), os.path.join(folder, "cpu.yuv"))
    log("L decoded", tuple(video.shape), "cpu.yuv written")
    open(os.path.join(folder, "done"), "w").write(f"{video.shape[2]}\n")


def main():
    stages = sys.argv[1:]
    vae = load_vae()
    real = [os.path.join(REAL, f"{t:04d}.png") for t in range(124)]
    for s in stages:
        log("stage", s)
        if s == "check":
            stage_check(vae)
        elif s == "S":
            round_trip(vae, "S", [PICTURE] * 124)
        elif s == "R7":
            round_trip(vae, "R7", real[7:114])
        elif s == "R":
            round_trip(vae, "R", real)
        elif s == "L":
            stage_L(vae)
        else:
            raise SystemExit(f"unknown stage {s}")
    log("all stages done:", " ".join(stages))


if __name__ == "__main__":
    main()
