"""Task 1100: plain interpolation of task 1094's first-pass latents in place of the learned latent upscaler.

Run (host CPU, 4 threads):
  tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1100/plain1100.py \
      --src /home/smarton/fasth3/data/t1094/out/ad0eadcc6592-v1tm025 --out <t1100 out folder> --log <plain.jsonl>
For hedgehog case 4 seed 42 and alley case a seed 6 it reads p1-046-fl-<key>.safetensors (the denoised latent of the
896x512 first pass, [1, C, T, 32, 56]) and writes two upscaled latents of the 1344x768 size, [1, C, T, 48, 84]:
  up-bic-fl-<key>.safetensors  torch.nn.functional.interpolate(x, size=(48, 84), mode="bicubic",
                               align_corners=False, antialias=False), x = the latent with its frames as the batch
                               axis ([T, C, 32, 56]): bicubic takes 4-D input only, so each frame is resized by itself
  up-tri-fl-<key>.safetensors  torch.nn.functional.interpolate(latent, size=(T, 48, 84), mode="trilinear",
                               align_corners=False): the call of the pipeline's own low-res hand-off
                               (pipeline_minimax_h3.py lowres_handoff_rows at ad0eadcc6592), frame count unchanged
The frame axis is never resampled. The script also checks that trilinear with an unchanged frame axis equals bilinear
in space, and sets each result beside the learned upscaler's latent of the same first pass (task 1094's up-046-*).
"""
import argparse
import hashlib
import json
import os
import time

import torch
from safetensors.torch import load_file, save_file

KEYS = {"fl-c4-s42": ("4", 42), "fl-ca-s6": ("a", 6)}
SMALL, FULL = (32, 56), (48, 84)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:16]


def corr(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return round(float((a * b).sum() / (a.norm() * b.norm())), 4)


def timed(fn, repeats=3):
    best, out = None, None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return out, dt, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    records = {r["name"]: r for r in map(json.loads, open(f"{args.src}/results.jsonl")) if "name" in r}
    for key, (case, seed) in KEYS.items():
        src = f"{args.src}/p1-046-{key}.safetensors"
        rec = records[f"p1-046-{key}"]
        assert (str(rec["case"]), rec["seed"], rec["width"], rec["height"], rec["forwards"], rec["sampler"]) == \
            (case, seed, 896, 512, 8, "lcm"), rec
        first = load_file(src)
        latent = first["latent"]
        dtype = latent.dtype
        latent = latent.to(torch.float32)
        n, c, t, h, w = latent.shape
        assert (n, h, w) == (1, *SMALL), latent.shape
        assert list(latent.shape) == rec["latent"]["shape"], (latent.shape, rec["latent"])
        learned = load_file(f"{args.src}/up-046-{key}.safetensors")["latent"].to(torch.float32)
        assert list(learned.shape) == [1, c, t, *FULL], learned.shape
        frames = latent[0].permute(1, 0, 2, 3).contiguous()  # [T, C, 32, 56]

        bic, bic_s, bic_best = timed(lambda: torch.nn.functional.interpolate(
            frames, size=FULL, mode="bicubic", align_corners=False, antialias=False))
        bic = bic.permute(1, 0, 2, 3)[None].contiguous()
        tri, tri_s, tri_best = timed(lambda: torch.nn.functional.interpolate(
            latent, size=(t, *FULL), mode="trilinear", align_corners=False))
        bil = torch.nn.functional.interpolate(frames, size=FULL, mode="bilinear", align_corners=False, antialias=False)
        bil = bil.permute(1, 0, 2, 3)[None]
        same = float((tri - bil).abs().max())
        for arm, up, secs, best in (("bic", bic, bic_s, bic_best), ("tri", tri, tri_s, tri_best)):
            assert list(up.shape) == [1, c, t, *FULL] and bool(torch.isfinite(up).all()), up.shape
            path = f"{args.out}/up-{arm}-{key}.safetensors"
            save_file({"latent": up.to(dtype).contiguous()}, path + ".tmp")
            os.replace(path + ".tmp", path)
            line = {
                "name": f"up-{arm}-{key}", "case": case, "seed": seed, "mode": {"bic": "bicubic", "tri": "trilinear"}[arm],
                "call": ("interpolate(frames [T,C,32,56], size=(48, 84), mode='bicubic', align_corners=False, antialias=False)"
                         if arm == "bic" else f"interpolate(latent [1,C,T,32,56], size=({t}, 48, 84), mode='trilinear', align_corners=False)"),
                "in": src, "in_sha256": sha(src), "in_shape": list(latent.shape), "in_dtype": str(dtype),
                "out": path, "out_sha256": sha(path), "out_shape": list(up.shape),
                "seconds_last_call": round(secs, 4), "seconds_best_of_3": round(best, 4), "threads": args.threads,
                "in_mean_std": [round(float(latent.mean()), 4), round(float(latent.std()), 4)],
                "out_mean_std": [round(float(up.mean()), 4), round(float(up.std()), 4)],
                "learned_mean_std": [round(float(learned.mean()), 4), round(float(learned.std()), 4)],
                "corr_with_learned": corr(up, learned),
                "rms_diff_from_learned": round(float((up - learned).pow(2).mean().sqrt()), 4),
                "max_abs": round(float(up.abs().max()), 3), "in_max_abs": round(float(latent.abs().max()), 3),
                "trilinear_minus_bilinear_max_abs": same if arm == "tri" else None,
                "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "load1": round(os.getloadavg()[0], 1),
            }
            with open(args.log, "a") as f:
                f.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
