#!/usr/bin/env python
"""t1094: the LBH "MinimaxH3LatentUpscalerNode2D" learned latent upscaler, "target dimensions" mode, on the host CPU
in plain torch fp32 (no ComfyUI, no device, no network), for any target size.

  python -I upscale1094.py --weights W.safetensors --in X-small.safetensors --out X-up.safetensors \
      --width 1344 --height 768 [--sharpness 1] [--align 32] [--chunk 32] [--threads 4] [--log LOG.jsonl]

--in holds key "latent", float, [1, 24, T, h, w]: the first pass's denoised video latent in the denoiser's own space
(what ComfyUI hands the node as LATENT "samples"). --out gets key "latent", float32, [1, 24, T, h_out, w_out].

It follows the node's execute() (nodes/minimax_h3_latent_upscaler_2d.py, lines 1027-1133) step by step:
  1. target size: the pixel width and height are each rounded to a multiple of --align (the node's "align" widget,
     32 in the workflow; Python round, so a tie goes to the even multiple), then divided by 16. For a width and
     height that are multiples of 32 this is height/16 x width/16. Any other size is moved as the node moves it
     (said on stderr; shape_out has the size written).
  2. (x - LATENTS_MEAN) / LATENTS_STD per channel, the network at the target size (it resizes its own 640-channel
     features once in the middle: with this weights file always F.interpolate bilinear, align_corners False, no
     antialias; the two side ratios h_out/h and w_out/w and the sharpness go in as an embedding), then
     out * LATENTS_STD + LATENTS_MEAN. No resize of the latent itself, before or after.
  3. chunks of --chunk frames, each run with 24 real frames of context on both sides, context thrown away, no
     blend. --chunk 0 is the node's "single pass".
Differences from the node as the workflow runs it: fp32 on the CPU where the node runs fp16 on cuda (the fp16
weights are widened), and the output is always float32. The network code is the node's own (h3up_model.py beside
this file). Weights and latents load from .safetensors only.

Check kept from upscale1037.py: the output must stay close to a plain resize of the input (mean per-channel
correlation >= 0.4, spread 0.6 to 1.8 times the resize's). A result that fails is not written and the exit code
is 3. One JSON line goes to stdout (and is appended to --log): in, out, shape_in, shape_out, seconds (the
network), corr, spread_ratio, scale_w, scale_h, ok, total_seconds.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file, save_file

VAE_DOWNSAMPLE = 16
MAX_THREADS = 4  # blx04's rule for a CPU batch (harness/bin/fasth3-cpu)

# The node file's lines 104-119, copied as they stand.
LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523
]


def load_model(weights: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h3up_model.py")
    spec = importlib.util.spec_from_file_location("h3up_model", path)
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
    return model.float().eval().requires_grad_(False), cfg


def node_target(width: int, height: int, h_in: int, w_in: int, align: int):
    """The node's "target dimensions" size and its pixel alignment (node file lines 1055-1076)."""
    w_pixel_target = float(width)
    h_pixel_target = float(height)
    effective_scale = (w_pixel_target / (w_in * VAE_DOWNSAMPLE) + h_pixel_target / (h_in * VAE_DOWNSAMPLE)) / 2.0
    alignment = max(1, align)
    w_pixel_aligned = round(w_pixel_target / alignment) * alignment
    h_pixel_aligned = round(h_pixel_target / alignment) * alignment
    w_pixel_final = round(w_pixel_aligned / VAE_DOWNSAMPLE) * VAE_DOWNSAMPLE
    h_pixel_final = round(h_pixel_aligned / VAE_DOWNSAMPLE) * VAE_DOWNSAMPLE
    w_out = max(1, int(w_pixel_final // VAE_DOWNSAMPLE))
    h_out = max(1, int(h_pixel_final // VAE_DOWNSAMPLE))
    return h_out, w_out, effective_scale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors")
    ap.add_argument("--in", dest="src", required=True, help="safetensors with 'latent' [1, 24, T, h, w]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, required=True, help="target pixel width (latent = pixels / 16)")
    ap.add_argument("--height", type=int, required=True, help="target pixel height")
    ap.add_argument("--sharpness", type=int, default=1, choices=range(1, 7), help="the node's sharpness; workflow: 1")
    ap.add_argument("--align", type=int, default=32, help="the node's pixel alignment; workflow: 32")
    ap.add_argument("--chunk", type=int, default=32, help="the node's frames per chunk; workflow: 32; 0: single pass")
    ap.add_argument("--threads", type=int, default=4, help=f"torch threads, held to {MAX_THREADS} at most")
    ap.add_argument("--log", help="append the JSON line to this file")
    args = ap.parse_args()

    torch.set_num_threads(max(1, min(args.threads, MAX_THREADS)))
    t0 = time.perf_counter()
    x = load_file(args.src)["latent"].float()
    model, cfg = load_model(args.weights)
    if x.ndim != 5 or x.shape[0] != 1 or x.shape[1] != cfg["in_channels"]:
        print(f"upscale1094: 'latent' must be [1, {cfg['in_channels']}, T, h, w], got {list(x.shape)}", file=sys.stderr)
        return 2
    t_frames, h_in, w_in = x.shape[2:]
    h_out, w_out, effective_scale = node_target(args.width, args.height, h_in, w_in, args.align)
    if (w_out * VAE_DOWNSAMPLE, h_out * VAE_DOWNSAMPLE) != (args.width, args.height):
        print(
            f"upscale1094: the node's align {args.align} moves {args.width}x{args.height} to "
            f"{w_out * VAE_DOWNSAMPLE}x{h_out * VAE_DOWNSAMPLE} (latent {h_out}x{w_out})",
            file=sys.stderr,
        )
    if effective_scale < 1.0 and (w_out < w_in or h_out < h_in):
        print("upscale1094: this model only upscales (the node raises here)", file=sys.stderr)
        return 2

    t1 = time.perf_counter()
    if (h_out, w_out) == (h_in, w_in):
        y = x.clone()  # the node hands the latent back untouched
    else:
        mean = torch.tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
        # Only weights with the sharpness channel answer to it (this file has it); else the node passes None.
        tier = int(args.sharpness) if cfg.get("tier_dim", 0) > 0 else None
        # The network prints its resize path; keep stdout to the one JSON line.
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            y = model(
                (x - mean) / std,
                scale=effective_scale,  # ignored by the network once target_hw is given, as in the node
                target_hw=(h_out, w_out),
                enable_chunking=args.chunk > 0,
                chunk_frames=args.chunk or None,
                tier=tier,
            )
            y = y * std + mean
    t_run = time.perf_counter() - t1
    y = y.float().contiguous()

    # upscale1037's check: a trained upscaler's output stays close to the resize of its input. The right latent
    # space gave a mean per-channel correlation of 0.87 and 1.06 times the spread; the wrong one 0.06 and 8.4 times.
    ok = bool(torch.isfinite(y).all()) and tuple(y.shape) == (1, x.shape[1], t_frames, h_out, w_out)
    ref = torch.nn.functional.interpolate(x, size=(t_frames, h_out, w_out), mode="trilinear")
    corr = []
    for c in range(y.shape[1]):
        corr.append(float(torch.corrcoef(torch.stack([y[0, c].flatten(), ref[0, c].flatten()]))[0, 1]))
    corr_mean = sum(corr) / len(corr)
    ratio = float(y.std()) / max(float(ref.std()), 1e-9)
    ok = ok and corr_mean >= 0.4 and 0.6 <= ratio <= 1.8
    if ok:
        tmp = f"{args.out}.tmp{os.getpid()}"
        try:
            save_file({"latent": y}, tmp)
            os.replace(tmp, args.out)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    rec = {
        "in": args.src,
        "out": args.out,
        "shape_in": list(x.shape),
        "shape_out": list(y.shape),
        "seconds": round(t_run, 2),
        "corr": round(corr_mean, 4),
        "spread_ratio": round(ratio, 4),
        "scale_w": round(w_out / w_in, 6),
        "scale_h": round(h_out / h_in, 6),
        "ok": ok,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    line = json.dumps(rec)
    print(line, flush=True)
    if args.log:
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
