#!/usr/bin/env python
"""t1037: the card workflow's learned 2D latent upscaler on the host CPU, in plain torch (no ComfyUI, no device).

Run with `python -I`; every path is an argument. The network is the node's own, copied into h3up_model.py; the
weights load only from .safetensors.

Latent space (corrected 2026-11-30): the node takes the ComfyUI LATENT, does (s - LATENTS_MEAN) / LATENTS_STD before
the network and out * LATENTS_STD + LATENTS_MEAN after it (node file lines 1110-1115). ComfyUI's H3 latent format
(comfy/latent_formats.py, MiniMaxH3Video: scale_factor 1.0, no mean or std) is the identity, so that LATENT is the
denoiser's own space: the tt pipeline's denoise latent. The node's step is therefore applied here to the pipeline's
latent, with the node's two constant lists read out of its file as text (`--space node`, the default). The first run
of this task fed the latent straight in (`--space as-is`): the output had 7.7 times the spread of the input and no
correlation with the resized input (space1037.py), and its clips are void. A result that fails the same check is
not written.

  upscale1037.py --model-py h3up_model.py --weights W.safetensors --node-py NODE.py --in small.safetensors \
      --target 48 84 --out O.safetensors
  upscale1037.py --model-py h3up_model.py --weights W.safetensors --synthetic 72 32 56 --target 48 84 --out O.safetensors
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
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


def node_stats(node_py: str):
    """LATENTS_MEAN and LATENTS_STD read out of the node file as text (the file is never imported or run)."""
    src = open(node_py, encoding="utf-8").read()
    out = []
    for name in ("LATENTS_MEAN", "LATENTS_STD"):
        body = re.search(name + r"\s*=\s*(\[[^\]]*\])", src).group(1)
        out.append([float(v) for v in ast.literal_eval(body)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-py", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--in", dest="src", help="safetensors with 'latent' [1, 24, T, h, w], the pipeline's denoise latent")
    ap.add_argument("--synthetic", nargs=3, type=int, metavar=("T", "H", "W"), help="unit noise stand-in latent")
    ap.add_argument("--target", nargs=2, type=int, required=True, metavar=("H", "W"), help="latent size out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", type=int, default=1, help="the node's sharpness (the workflow sets 1)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk-frames", type=int, default=32, help="the node's default temporal chunk; 0: one forward")
    ap.add_argument("--space", choices=("node", "as-is"), default="node", help="node: the node's mean/std step around the network")
    ap.add_argument("--node-py", help="the node's file, read as text for LATENTS_MEAN and LATENTS_STD (--space node)")
    ap.add_argument("--vae-config", help="the pipeline VAE's config.json: its latents_mean/std must equal the node's")
    ap.add_argument("--frames", nargs=2, type=int, metavar=("A", "B"), help="latent frames A..B-1 only (a quick check run)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    model, cfg, n_keys = load_model(args.model_py, args.weights)
    t_load = time.perf_counter() - t0
    params = sum(p.numel() for p in model.parameters())
    if args.src:
        x = load_file(args.src)["latent"].float()
        if args.frames:
            x = x[:, :, args.frames[0] : args.frames[1]]
    else:
        t, h, w = args.synthetic
        x = torch.randn((1, cfg["in_channels"], t, h, w), generator=torch.Generator().manual_seed(1037))
    assert x.ndim == 5 and x.shape[1] == cfg["in_channels"], x.shape
    h_out, w_out = args.target
    # The node's "target dimensions" mode: the mean of the two side ratios.
    scale = (w_out / x.shape[-1] + h_out / x.shape[-2]) / 2.0
    tier = int(args.tier) if cfg.get("tier_dim", 0) > 0 else None
    xin, stats_equal = x, None
    if args.space == "node":
        if not args.node_py:
            raise SystemExit("--space node needs --node-py (the node's file, for its two constant lists)")
        mean_l, std_l = node_stats(args.node_py)
        assert len(mean_l) == len(std_l) == x.shape[1], (len(mean_l), len(std_l))
        if args.vae_config:
            vae = json.load(open(args.vae_config))
            stats_equal = max(abs(a - b) for a, b in zip(mean_l + std_l, vae["latents_mean"] + vae["latents_std"])) < 1e-6
        mean = torch.tensor(mean_l).view(1, -1, 1, 1, 1)
        std = torch.tensor(std_l).view(1, -1, 1, 1, 1)
        xin = (x - mean) / std
    t1 = time.perf_counter()
    with torch.inference_mode():
        y = model(
            xin,
            scale=scale,
            target_hw=(h_out, w_out),
            enable_chunking=args.chunk_frames > 0,
            chunk_frames=args.chunk_frames or None,
            tier=tier,
        )
    t_run = time.perf_counter() - t1
    if args.space == "node":
        y = y * std + mean
    y = y.float().contiguous()
    ok = bool(torch.isfinite(y).all()) and tuple(y.shape) == (1, cfg["in_channels"], x.shape[2], h_out, w_out)
    ref = torch.nn.functional.interpolate(x, size=(x.shape[2], h_out, w_out), mode="trilinear")
    # The space check: a trained upscaler's output stays close to the resize of its input. The right space gave a
    # mean per-channel correlation of 0.87 and 1.06 times the spread on seed 6; the wrong one 0.06 and 8.4 times.
    corr = []
    for c in range(y.shape[1]):
        corr.append(float(torch.corrcoef(torch.stack([y[0, c].flatten(), ref[0, c].flatten()]))[0, 1]))
    ratio = float(y.std()) / max(float(ref.std()), 1e-9)
    sane = sum(corr) / len(corr) >= 0.4 and 0.6 <= ratio <= 1.8
    if args.src and not sane:
        ok = False
    if ok or not args.src:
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
        "space": args.space,
        "frames": args.frames,
        "node_stats_equal_pipeline_vae_config": stats_equal,
        "sane": sane,
        "corr_vs_trilinear_mean": round(sum(corr) / len(corr), 3),
        "corr_vs_trilinear_min": round(min(corr), 3),
        "std_ratio_vs_trilinear": round(ratio, 3),
        "in_std": round(float(x.std()), 4),
        "out_mean": round(float(y.mean()), 4),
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
