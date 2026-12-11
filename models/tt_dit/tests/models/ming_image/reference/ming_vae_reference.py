# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU reference for the Ming-Image-0.2-Design VAE decoder (AutoencoderKLQwenImage, RGBA).

Imports the reference VAE from --code (diffusion/autoencoder_kl_qwenimage.py) and the checkpoint from
--weights/vae, and for each latent size writes, per case:

  <case>_<n>_latents.pt  scaled latents [1, 16, n, n] fp32, as the scheduler hands them to the VAE
  <case>_<n>_image.pt    reference decode [1, 4, 8n, 8n] fp32 in [-1, 1]: the pipeline's
                         vae.decode(latents / scaling_factor + shift_factor), clamped

Cases: "image" = a real RGBA sample image of the model repo (assets/t2i_samples/transparent_rgba), resized to
8n x 8n, encoded with the reference encoder (latent_dist.mode(), the pipeline's argmax mode) and scaled as the
pipeline does; "randn" = a unit-normal scaled latent (seed 0). Writes <out>/manifest.json.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


def metrics(ref, out):
    a = ref.detach().flatten().double()
    b = out.detach().flatten().double()
    a0, b0 = a - a.mean(), b - b.mean()
    pcc = float(a0 @ b0 / (a0.norm() * b0.norm()))
    rrmse = float((a - b).pow(2).mean().sqrt() / a.std())
    return {"pcc": round(pcc, 7), "rrmse": round(rrmse, 6)}


def image_metrics(ref, out):
    m = {"all": metrics(ref, out)}
    for i, name in enumerate("RGBA"[: ref.shape[1]]):
        m[name] = metrics(ref[:, i], out[:, i])
    return m


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", default=os.environ.get("MING_CODE"), help="Ming-Image repo checkout")
    p.add_argument("--weights", default=os.environ.get("MING_WEIGHTS"), help="Ming-Image-0.2-Design checkpoint dir")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--image", default="assets/t2i_samples/transparent_rgba/02_tabby_cat.webp", help="relative to --code"
    )
    p.add_argument("--sizes", default="256,128", help="latent sizes for the fp32 reference")
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
    from PIL import Image

    torch.set_grad_enabled(False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"torch {torch.__version__}, threads {torch.get_num_threads()}")

    vae = AutoencoderKLQwenImage.from_pretrained(str(Path(args.weights) / "vae"), torch_dtype=torch.float32).eval()
    cfg = vae.config
    scale, shift = float(cfg.scaling_factor), float(cfg.shift_factor)
    log(f"vae loaded: input_channels {cfg.input_channels}, scaling {scale}, shift {shift}")

    def decode(latents, model, dtype):
        z = latents.to(dtype)
        z = (z / scale + shift).unsqueeze(2)  # the pipeline: latents / scaling_factor + shift_factor
        img = model.decode(z, return_dict=False)[0]
        return img.squeeze(2).float()

    src = Image.open(Path(args.code) / args.image)
    log(f"image {args.image}: mode {src.mode} size {src.size}")
    src = src.convert("RGBA")
    side = min(src.size)
    left, top = (src.size[0] - side) // 2, (src.size[1] - side) // 2
    src = src.crop((left, top, left + side, top + side))

    manifest = {
        "model": "inclusionAI/Ming-Image-0.2-Design",
        "vae": str(Path(args.weights) / "vae"),
        "image": args.image,
        "scaling_factor": scale,
        "shift_factor": shift,
        "torch": torch.__version__,
        "entries": [],
        "times_s": {},
    }

    def save(name, t, note):
        torch.save(t.contiguous().clone(), out / f"{name}.pt")
        manifest["entries"].append({"name": name, "file": f"{name}.pt", "shape": list(t.shape), "note": note})

    for n in [int(s) for s in args.sizes.split(",") if s]:
        px = n * vae.spatial_compression_ratio
        img = np.asarray(src.resize((px, px), Image.LANCZOS)).astype(np.float32) / 127.5 - 1.0
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # [1, 4, px, px] in [-1, 1]
        t = time.time()
        z = vae.encode(x.unsqueeze(2)).latent_dist.mode().squeeze(2)
        manifest["times_s"][f"encode_{n}"] = round(time.time() - t, 1)
        lat_image = (z - shift) * scale
        lat_randn = torch.randn(1, cfg.z_dim, n, n, generator=torch.Generator().manual_seed(0))
        log(f"n={n}: encoded latents std {lat_image.std():.3f} mean {lat_image.mean():.3f}")
        save(f"image_{n}_input", x, "input RGBA image in [-1, 1]")
        for case, lat in (("image", lat_image), ("randn", lat_randn)):
            t = time.time()
            ref = decode(lat, vae, torch.float32)
            manifest["times_s"][f"decode_{case}_{n}_fp32"] = round(time.time() - t, 1)
            log(f"decoded {case} {n} fp32 in {time.time() - t:.1f}s: image std {ref.std():.3f}")
            save(f"{case}_{n}_latents", lat, "scaled latents [1, 16, n, n] (scheduler output)")
            save(f"{case}_{n}_image", ref, "reference decode fp32, [-1, 1]")
            if case == "image":
                manifest["image_roundtrip"] = manifest.get("image_roundtrip", {})
                manifest["image_roundtrip"][str(n)] = image_metrics(x, ref)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    log("done")


if __name__ == "__main__":
    main()
