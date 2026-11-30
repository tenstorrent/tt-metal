#!/usr/bin/env python
"""t1037: which latent space does the learned upscaler take? A few frames of a saved small-pass latent go through
the network three ways and each result is set beside the plain bilinear resize of the same frames:
  as-is   the pipeline's denoise latent straight in (what the first run of this task did)
  node    (x - mean) / std in, y * std + mean out: what the node does to the ComfyUI LATENT it is given
  inverse x * std + mean in, (y - mean) / std out
A trained upscaler's output stays close to the resize of its input (per-channel correlation near 1, the same
spread); the wrong space gives values far outside the latent's range. python -I; every path is an argument.

  space1037.py --model-py h3up_model.py --upscale-py upscale1037.py --weights W.safetensors --node-py NODE.py \
      --vae-config config.json --in small.safetensors
"""
import argparse
import ast
import importlib.util
import json
import re
import sys

import torch
from safetensors.torch import load_file


def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def node_stats(node_py):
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
    ap.add_argument("--upscale-py", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--node-py", required=True, help="the node's file, read as text for its two constant lists")
    ap.add_argument("--vae-config", required=True, help="the pipeline VAE's config.json (latents_mean, latents_std)")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--frames", nargs=2, type=int, default=[30, 38])
    ap.add_argument("--target", nargs=2, type=int, default=[48, 84])
    ap.add_argument("--modes", default="as-is,node,inverse")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    up = load_py("upscale1037", args.upscale_py)
    model, cfg, _ = up.load_model(args.model_py, args.weights)
    mean_l, std_l = node_stats(args.node_py)
    vae = json.load(open(args.vae_config))
    same = max(abs(a - b) for a, b in zip(mean_l + std_l, vae["latents_mean"] + vae["latents_std"])) < 1e-6
    print("SPACE1037 " + json.dumps({"node_stats_equal_pipeline_vae_config": same, "n": len(mean_l)}), flush=True)
    mean = torch.tensor(mean_l).view(1, -1, 1, 1, 1)
    std = torch.tensor(std_l).view(1, -1, 1, 1, 1)
    x = load_file(args.src)["latent"].float()[:, :, args.frames[0] : args.frames[1]]
    size = tuple(args.target)
    ref = torch.nn.functional.interpolate(x, size=(x.shape[2], *size), mode="trilinear")
    for mode in args.modes.split(","):
        xin = {"as-is": x, "node": (x - mean) / std, "inverse": x * std + mean}[mode]
        with torch.inference_mode():
            y = model(xin, scale=1.5, target_hw=size, enable_chunking=False, tier=1)
        y = {"as-is": y, "node": y * std + mean, "inverse": (y - mean) / std}[mode].float()
        corr = []
        for c in range(y.shape[1]):
            a, b = y[0, c].flatten(), ref[0, c].flatten()
            corr.append(float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
        rec = {
            "mode": mode,
            "frames": args.frames,
            "out_mean": round(float(y.mean()), 3),
            "out_std": round(float(y.std()), 3),
            "ref_mean": round(float(ref.mean()), 3),
            "ref_std": round(float(ref.std()), 3),
            "rms_vs_bilinear": round(float((y - ref).pow(2).mean().sqrt()), 3),
            "corr_min": round(min(corr), 3),
            "corr_mean": round(sum(corr) / len(corr), 3),
            "ch_std_ratio_min_max": [round(float(v), 2) for v in (y.std(dim=(0, 2, 3, 4)) / ref.std(dim=(0, 2, 3, 4))).aminmax()],
        }
        print("SPACE1037 " + json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
