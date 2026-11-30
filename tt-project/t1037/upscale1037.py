#!/usr/bin/env python
"""t1037: the card workflow's learned 2D latent upscaler on the host CPU, in plain torch (no ComfyUI, no device).

Run with `python -I`; every path is an argument. The network is the node's own, copied into h3up_model.py; the
weights load only from .safetensors. The node normalizes a raw VAE latent with the VAE's per-channel mean and std
before the network and undoes it after: the tt pipeline's denoise latents are already in that normalized space
(the same 24 means and stds, checked in NOTES.md), so they go in and come out as they are.

  upscale1037.py --model-py h3up_model.py --weights W.safetensors --synthetic 72 32 56 --target 48 84 --out O.safetensors
  upscale1037.py --model-py h3up_model.py --weights W.safetensors --in small.safetensors --target 48 84 --out O.safetensors
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file, save_file


def load_model(model_py: str, weights: str):
    spec = importlib.util.spec_from_file_location("h3up_model", model_py)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sd = m._extract_upscaler_sd(load_file(weights))
    cfg = m._detect_arch(sd)
    # The same call as the node's load_model().
    model = m.VideoLatentResizer(
        in_channels=cfg["in_channels"],
        in_blocks=cfg["in_blocks"],
        out_blocks=cfg["out_blocks"],
        channels=cfg["channels"],
        dropout=cfg["dropout"],
        attn=cfg["attn"],
        temporal_every=cfg["temporal_every"],
        use_multiscale_temporal=cfg["use_multiscale_temporal"],
        temporal_kernel_sizes=cfg["temporal_kernel_sizes"],
        temporal_kernel=cfg["temporal_kernel"],
        use_dual_scale=cfg["use_dual_scale"],
        use_coord=cfg["use_coord"],
        use_se=cfg["use_se"],
        se_reduction=cfg["se_reduction"],
        use_large_kernel=cfg["use_large_kernel"],
        large_kernel_size=cfg["large_kernel_size"],
        large_kernel_every=cfg["large_kernel_every"],
        use_post_refine=cfg["use_post_refine"],
        post_refine_layers=cfg["post_refine_layers"],
        dual_embed_freq=cfg["dual_embed_freq"],
        embed_dim=cfg["embed_dim"],
        tier_dim=cfg.get("tier_dim", 0),
        learned_upsample_ks=cfg["learned_upsample_ks"],
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"weights do not fit the node's module: missing {missing[:10]}, unexpected {unexpected[:10]}")
    model = model.float().eval().requires_grad_(False)
    return model, cfg, len(sd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-py", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--in", dest="src", help="safetensors with 'latent' [1, 24, T, h, w], normalized (pipeline) space")
    ap.add_argument("--synthetic", nargs=3, type=int, metavar=("T", "H", "W"), help="unit noise stand-in latent")
    ap.add_argument("--target", nargs=2, type=int, required=True, metavar=("H", "W"), help="latent size out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", type=int, default=1, help="the node's sharpness (the workflow sets 1)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk-frames", type=int, default=32, help="the node's default temporal chunk; 0: one forward")
    ap.add_argument("--raw", action="store_true", help="input is a raw VAE latent: normalize as the node does")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    model, cfg, n_keys = load_model(args.model_py, args.weights)
    t_load = time.perf_counter() - t0
    params = sum(p.numel() for p in model.parameters())
    if args.src:
        x = load_file(args.src)["latent"].float()
    else:
        t, h, w = args.synthetic
        x = torch.randn((1, cfg["in_channels"], t, h, w), generator=torch.Generator().manual_seed(1037))
    assert x.ndim == 5 and x.shape[1] == cfg["in_channels"], x.shape
    h_out, w_out = args.target
    # The node's "target dimensions" mode: the mean of the two side ratios.
    scale = (w_out / x.shape[-1] + h_out / x.shape[-2]) / 2.0
    tier = int(args.tier) if cfg.get("tier_dim", 0) > 0 else None
    if args.raw:
        mean = torch.tensor(load_file(args.src)["latents_mean"]).view(1, -1, 1, 1, 1)
        std = torch.tensor(load_file(args.src)["latents_std"]).view(1, -1, 1, 1, 1)
        x = (x - mean) / std
    t1 = time.perf_counter()
    with torch.inference_mode():
        y = model(
            x,
            scale=scale,
            target_hw=(h_out, w_out),
            enable_chunking=args.chunk_frames > 0,
            chunk_frames=args.chunk_frames or None,
            tier=tier,
        )
    t_run = time.perf_counter() - t1
    if args.raw:
        y = y * std + mean
    y = y.float().contiguous()
    ok = bool(torch.isfinite(y).all()) and tuple(y.shape) == (1, cfg["in_channels"], x.shape[2], h_out, w_out)
    ref = torch.nn.functional.interpolate(x, size=(x.shape[2], h_out, w_out), mode="trilinear")
    tmp = args.out + ".tmp"
    save_file({"latent": y}, tmp)
    os.replace(tmp, args.out)
    rec = {
        "ok": ok,
        "in": list(x.shape),
        "out": list(y.shape),
        "scale": round(scale, 4),
        "tier": tier,
        "threads": args.threads,
        "affinity": sorted(os.sched_getaffinity(0)),
        "chunk_frames": args.chunk_frames,
        "load_s": round(t_load, 2),
        "upscale_s": round(t_run, 2),
        "keys": n_keys,
        "params": params,
        "arch": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "in_std": round(float(x.std()), 4),
        "out_std": round(float(y.std()), 4),
        "rms_vs_trilinear": round(float((y - ref).pow(2).mean().sqrt()), 4),
        "out_sha256_16": hashlib.sha256(y.numpy().tobytes()).hexdigest()[:16],
        "src": args.src or "synthetic unit noise, seed 1037",
        "weights": args.weights,
    }
    print("UPSCALE1037 " + json.dumps(rec), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
