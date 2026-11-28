#!/usr/bin/env python
"""t915: CPU reference decode of NVIDIA's Sol-H3-VAE (the "ref" engine, fp32) against our decoder's planes.

Run with `python -I` through tt-project/harness/bin/fasth3-cpu (4 threads, CPUs 16-23). The downloaded files are
data: every path is an argument, the two model files are loaded by path only after their sha256 matches the copies
read for this task, and weights load through safetensors. No fast/Triton module is imported.

  solref915.py --code DIR --weights F --vae-config F --latent c14_sN.pt --ours c14_sN.npy --out DIR --tag T
               [--latents 47] [--compare-frames 153] [--crop T,H,W] [--ck-every 3]

The latent is what the pipeline hands MiniMaxH3Vae.decode: (1, 24, T, H, W), de-normalized. Sol-H3-VAE takes the
normalized latent as (1, T, 24, H, W) and applies mean/std itself, so the driver normalizes first.
Output planes are yuv420 planar uint8 (F, H*3//2, W) like ours: BT.601 limited range from RGB clipped to [-1, 1],
chroma as the 2x2 mean. A row per clip is appended to <out>/results.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch

PIN = {
    "model.py": "7832dae90e7bfb332162509f683931976c8c6c61a6f72c86275fb5c7621d8afb",
    "template.py": "4e4be107f407056b3065c52bc2a1c608be88da948e90d71906a3162b1ad00ee9",
}
T0 = time.time()


def log(msg):
    print(f"[t915 {time.time() - T0:8.1f}s] {msg}", flush=True)


class H3Rope(torch.nn.Module):
    """Stand-in for diffusers' MiniMaxH3VideoRotaryPosEmbed (not in this environment's diffusers 0.38).

    As our device port documents the reference (models/tt_dit/models/vae/minimax_h3/rope_minimax_h3.py):
    8 frequencies 1 / theta ** arange(0, 1, 6 / dim) per axis, angle = 2 pi * position * frequency, the 24
    angles tiled twice to 48. Sol-H3-VAE calls it with a (1, N, 3) grid and uses the result as (1, N, 1, 48).
    """

    def __init__(self, dim, theta=100.0):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / theta ** torch.arange(0, 1, 6.0 / dim, dtype=torch.float32), persistent=False)

    def forward(self, grid):
        ang = 2.0 * math.pi * grid[..., :, None] * self.inv_freq
        ang = ang.flatten(-2).tile(2).unsqueeze(-2)
        return ang.cos(), ang.sin()


def load_model(code_dir, weights, cfg, sdpa_windows):
    for name, want in PIN.items():
        got = hashlib.sha256(open(os.path.join(code_dir, name), "rb").read()).hexdigest()
        if got != want:
            sys.exit(f"[t915] {name}: sha256 {got} is not the reviewed copy {want}")
    stub = types.ModuleType("diffusers.models.autoencoders.autoencoder_kl_minimax_h3")
    stub.MiniMaxH3VideoRotaryPosEmbed = H3Rope
    sys.modules[stub.__name__] = stub
    pkg = types.ModuleType("solref")
    pkg.__path__ = []
    sys.modules["solref"] = pkg
    mods = {}
    for name in ("template", "model"):
        spec = importlib.util.spec_from_file_location(f"solref.{name}", os.path.join(code_dir, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    real_f = torch.nn.functional

    class ChunkedF:
        """torch.nn.functional with scaled_dot_product_attention run a few windows at a time: same math,
        without the (windows, heads, 1280, 1290) weights of the whole clip in memory at once."""

        def __getattr__(self, name):
            return getattr(real_f, name)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, attn_mask=None):
            if q.shape[0] <= sdpa_windows:
                return real_f.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = []
            for i in range(0, q.shape[0], sdpa_windows):
                j = i + sdpa_windows
                out.append(real_f.scaled_dot_product_attention(q[i:j], k[i:j], v[i:j], attn_mask=None if attn_mask is None else attn_mask[i:j]))
            return torch.cat(out, 0)

    mods["model"].F = ChunkedF()
    from safetensors.torch import load_file

    dec = mods["model"].NonCausalViTDecoder(mods["template"].make_template(cfg), time_norm=5)
    dec.load_state_dict(load_file(weights, device="cpu"), strict=True, assign=True)
    return dec.eval()


def rgb_to_yuv420(rgb01):
    """(3, F, H, W) float -> (F, H*3//2, W) uint8: ffmpeg yuv420p planar bytes per frame (Y, then Cb, then Cr),
    BT.601 limited range as rgb_to_yuv.hpp derives it; chroma as the 2x2 mean."""
    _, f, h, w = rgb01.shape
    out = np.empty((f, h * 3 // 2, w), np.uint8)
    flat = out.reshape(f, -1)
    n = h * w
    pool = lambda c: torch.nn.functional.avg_pool2d(c[None, None], 2)[0, 0]
    q = lambda x: x.add(0.5).floor().clamp(0, 255).to(torch.uint8).numpy().ravel()
    for i in range(f):
        r, g, b = rgb01[:, i].clamp(0.0, 1.0).double()
        y = 0.299 * r + 0.587 * g + 0.114 * b
        flat[i, :n] = q(16 + 219 * y)
        flat[i, n : n + n // 4] = q(128 + 224 * pool((b - y) / (2 * (1 - 0.114))))
        flat[i, n + n // 4 :] = q(128 + 224 * pool((r - y) / (2 * (1 - 0.299))))
    return out


def crop_planes(planes, h, w, ch, cw):
    """Top-left (ch, cw) pixels of yuv420p planar frames of size (h, w), as yuv420p planar frames."""
    f = planes.shape[0]
    src = planes.reshape(f, -1)
    n, m = h * w, ch * cw
    out = np.empty((f, ch * 3 // 2, cw), np.uint8)
    dst = out.reshape(f, -1)
    dst[:, :m] = src[:, :n].reshape(f, h, w)[:, :ch, :cw].reshape(f, -1)
    for k in range(2):
        c = src[:, n + k * (n // 4) : n + (k + 1) * (n // 4)].reshape(f, h // 2, w // 2)[:, : ch // 2, : cw // 2]
        dst[:, m + k * (m // 4) : m + (k + 1) * (m // 4)] = c.reshape(f, -1)
    return out


def first_pass(ours, sol, h, frames):
    a, b = ours[:frames].astype(np.float64), sol[:frames].astype(np.float64)
    psnr = lambda x, y: float("inf") if np.array_equal(x, y) else 10 * math.log10(255.0**2 / np.mean((x - y) ** 2))
    pcc = lambda x, y: float(np.corrcoef(x.ravel()[::7], y.ravel()[::7])[0, 1])
    per = [psnr(a[i, :h], b[i, :h]) for i in range(frames)]
    row = {
        "frames_compared": frames,
        "psnr_all": psnr(a, b),
        "psnr_luma": psnr(a[:, :h], b[:, :h]),
        "psnr_chroma": psnr(a[:, h:], b[:, h:]),
        "psnr_luma_worst_frame": min(per),
        "worst_frame": int(np.argmin(per)),
        "pcc_all": pcc(a, b),
        "pcc_luma": pcc(a[:, :h], b[:, :h]),
        "mean_abs_luma": float(np.mean(np.abs(a[:, :h] - b[:, :h]))),
        "max_abs_luma": float(np.max(np.abs(a[:, :h] - b[:, :h]))),
        "psnr_luma_per_frame": [round(x, 2) for x in per],
    }
    # Flicker at native-block starts (frames 17, 34, ...): mean luma change into a block's first frame over the
    # mean change between the other neighbouring frames, for each decoder.
    for name, x in (("ours", a), ("sol", b)):
        step = np.array([np.mean(np.abs(x[i + 1, :h] - x[i, :h])) for i in range(frames - 1)])
        edge = np.array([(i + 1) % 17 == 0 for i in range(frames - 1)])
        if edge.any() and (~edge).any():
            row[f"block_edge_step_ratio_{name}"] = float(step[edge].mean() / max(step[~edge].mean(), 1e-9))
    return row


def main():
    ap = argparse.ArgumentParser()
    for name in ("code", "weights", "vae-config", "latent", "ours", "out", "tag"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--latents", type=int, default=0, help="decode only the first N latent frames")
    ap.add_argument("--compare-frames", type=int, default=0, help="frames compared with ours (default: all decoded)")
    ap.add_argument("--crop", default="", help="T,H,W latent crop from the origin (smoke test)")
    ap.add_argument("--ck-every", type=int, default=3)
    ap.add_argument("--sdpa-windows", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(min(args.threads, 4))
    os.makedirs(args.out, exist_ok=True)
    planes_path = os.path.join(args.out, f"{args.tag}.npy")
    cfg = {k: v for k, v in json.load(open(args.vae_config)).items() if not k.startswith("_")}

    z = torch.load(args.latent, weights_only=True, map_location="cpu").float()
    assert z.ndim == 5 and z.shape[:2] == (1, 24), z.shape
    full_h, full_w = z.shape[3] * 16, z.shape[4] * 16
    if args.latents:
        z = z[:, :, : args.latents]
    if args.crop:
        ct, ch, cw = (int(v) for v in args.crop.split(","))
        z = z[:, :, :ct, :ch, :cw]
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)
    z = ((z - mean) / std).transpose(1, 2).contiguous()
    T, H, W = z.shape[1], z.shape[3], z.shape[4]
    log(f"{args.tag}: latent (T,H,W)=({T},{H},{W}), {T * H * W} tokens, threads {torch.get_num_threads()}")

    if os.path.exists(planes_path):
        log(f"{args.tag}: planes already there, decode skipped")
        sol = np.load(planes_path)
        layer_s = []
    else:
        dec = load_model(args.code, args.weights, cfg, args.sdpa_windows)
        log(f"model loaded: {len(dec.blocks)} layers, {sum(p.numel() for p in dec.parameters()) / 1e9:.3f} B parameters")
        ck = lambda li: os.path.join(args.out, f"{args.tag}.ck{li}.pt")
        have = [li for li in range(len(dec.blocks)) if os.path.exists(ck(li))]
        resume = max(have) if have else -1
        layer = dec._layer
        layer_s = []

        def stepped(li, blk, x, g):
            if li < resume:
                return x, g
            if li == resume:
                x, g = torch.load(ck(li), weights_only=True, map_location="cpu")
                log(f"layer {li}: resumed from its checkpoint")
                return x, g
            t = time.time()
            x, g = layer(li, blk, x, g)
            layer_s.append(time.time() - t)
            log(f"layer {li}: {layer_s[-1]:.1f} s")
            if args.ck_every and (li + 1) % args.ck_every == 0 and li + 1 < len(dec.blocks):
                torch.save((x, g), ck(li) + ".tmp")
                os.replace(ck(li) + ".tmp", ck(li))
                for old in range(li):
                    if os.path.exists(ck(old)):
                        os.remove(ck(old))
            return x, g

        dec._layer = stepped
        with torch.inference_mode():
            out = dec(z)[0].float()
        del dec
        img_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        img_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        over = float(((out * img_std + img_mean) > 1).float().mean() + ((out * img_std + img_mean) < 0).float().mean())
        log(f"decoded {tuple(out.shape)}; {100 * over:.2f}% of values outside [0, 1] before the clip")
        sol = rgb_to_yuv420(out * img_std + img_mean)
        del out
        np.save(planes_path + ".tmp.npy", sol)
        os.replace(planes_path + ".tmp.npy", planes_path)
        for li in range(24):
            if os.path.exists(ck(li)):
                os.remove(ck(li))

    ours = np.load(args.ours, mmap_mode="r")
    frames = min(args.compare_frames or sol.shape[0], sol.shape[0], ours.shape[0])
    ours = ours[:frames]
    if args.crop:
        ours = crop_planes(np.asarray(ours), full_h, full_w, H * 16, W * 16)
        np.save(os.path.join(args.out, f"{args.tag}.ours.npy"), ours)
    assert ours.shape[1:] == sol.shape[1:], (ours.shape, sol.shape)
    row = {"tag": args.tag, "latent": args.latent, "ours": args.ours, "latent_frames": T, "frames": int(sol.shape[0]),
           "tokens": T * H * W, "crop": args.crop, "planes": planes_path}
    row.update(first_pass(ours, sol, H * 16, frames))
    if frames < sol.shape[0]:
        row["note"] = f"compared over the first {frames} frames: our decoder's planes for the cut latent are these bytes"
    if layer_s:
        row["layer_s_median"] = float(np.median(layer_s))
        row["decode_s"] = float(sum(layer_s))
    row["threads"] = torch.get_num_threads()
    row["load1"] = os.getloadavg()[0]
    with open(os.path.join(args.out, "results.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    log("ROW " + json.dumps({k: v for k, v in row.items() if k != "psnr_luma_per_frame"}))


if __name__ == "__main__":
    main()
