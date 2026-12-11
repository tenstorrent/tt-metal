#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Final-correctness scores of generated images against a reference image of the same prompt and seed.

Per image (CPU only):
- CLIP score vs its prompt, two scorers: open_clip ViT-B-32-quickgelu "openai" (gives the same scores as the tt_dit
  pipeline tests' scorer, models/tt_dit/tests/dataset_eval/clip_encoder.py; score = 100 * cosine) and
  ViT-L-14-quickgelu "openai". OpenAI CLIP uses QuickGELU: the plain open_clip names load these weights with GELU
  and score about 6 points lower.
- VBench's two per-frame quality dimensions, computed the way VBench computes them for one frame:
  aesthetic_quality = LAION aesthetic linear head on normalized CLIP ViT-L/14 image features, / 10;
  imaging_quality = MUSIQ (SPAQ checkpoint, pyiqa "musiq-spaq") on the image resized so its longer side is
  512 (VBench's "longer" preprocess), / 100.
- Against the reference image: PSNR (RGB), SSIM (pyiqa, Y channel), LPIPS (pyiqa, alex, at 1024x1024).
- Against the reference final latent, when both latents are given: PCC and RMSE / reference std.

  python ming_final_scores.py --spec spec.yaml --aesthetic-head sa_0_4_vit_l_14_linear.pth --out scores.json \
      --item <label>:<prompt index>:<image png>[:<reference png>[:<latent .pt>:<reference latent .pt>]] ...
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open_clip
import pyiqa
import torch
import torch.nn.functional as F
import yaml
from PIL import Image


def load_rgb(path):
    img = Image.open(path)
    img.load()
    return img, img.convert("RGB")


def to_tensor(img_rgb, size=None):
    if size is not None:
        img_rgb = img_rgb.resize(size, Image.BICUBIC)
    return torch.from_numpy(np.asarray(img_rgb).copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0


def psnr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def latent(path):
    t = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(t, dict):
        t = next(v for v in t.values() if torch.is_tensor(v))
    return t.float().flatten()


class Clip:
    def __init__(self, arch):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained="openai")
        self.model.eval()
        self.tok = open_clip.get_tokenizer(arch)

    @torch.no_grad()
    def image_features(self, img):
        f = self.model.encode_image(self.preprocess(img).unsqueeze(0)).float()
        return f / f.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def score(self, feats, text):
        t = self.model.encode_text(self.tok([text])).float()
        t = t / t.norm(dim=-1, keepdim=True)
        return float((feats @ t.T).item() * 100.0)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--aesthetic-head", required=True, help="LAION sa_0_4_vit_l_14_linear.pth")
    p.add_argument("--item", action="append", default=[])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    prompts = yaml.safe_load(open(args.spec))["inputs"]["prompts"]
    t0 = time.time()
    clip_b = Clip("ViT-B-32-quickgelu")
    clip_l = Clip("ViT-L-14-quickgelu")
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(torch.load(args.aesthetic_head, map_location="cpu", weights_only=True))
    head.eval()
    musiq = pyiqa.create_metric("musiq-spaq", device="cpu", as_loss=False)
    ssim = pyiqa.create_metric("ssim", device="cpu")
    lpips = pyiqa.create_metric("lpips", device="cpu")
    print(f"models loaded in {time.time() - t0:.1f}s (open_clip {open_clip.__version__}, pyiqa {pyiqa.__version__})")

    res = []
    for item in args.item:
        parts = item.split(":")
        label, idx, path = parts[0], int(parts[1]), parts[2]
        ref = parts[3] if len(parts) > 3 and parts[3] else None
        img, rgb = load_rgb(path)
        prompt = prompts[idx]
        r = {"label": label, "prompt_index": idx, "image": path, "mode": img.mode, "size": list(img.size)}
        r["clip_b32"] = clip_b.score(clip_b.image_features(img), prompt)  # as loaded, like the pipeline test
        r["clip_b32_rgb"] = clip_b.score(clip_b.image_features(rgb), prompt)
        fl = clip_l.image_features(rgb)
        r["clip_l14_rgb"] = clip_l.score(fl, prompt)
        r["vbench_aesthetic_quality"] = float(head(F.normalize(fl, dim=-1)).item() / 10.0)
        w, h = rgb.size
        s = 512.0 / max(w, h)
        small = rgb.resize((round(w * s), round(h * s)), Image.BILINEAR) if s < 1 else rgb
        r["vbench_imaging_quality"] = float(musiq(to_tensor(small)).item() / 100.0)
        if ref:
            _, ref_rgb = load_rgb(ref)
            r["reference"] = ref
            r["psnr_db"] = psnr(ref_rgb, rgb)
            r["ssim"] = float(ssim(to_tensor(rgb), to_tensor(ref_rgb)).item())
            r["lpips_1024"] = float(lpips(to_tensor(rgb, (1024, 1024)), to_tensor(ref_rgb, (1024, 1024))).item())
        if len(parts) > 5:
            a, b = latent(parts[4]), latent(parts[5])
            if a.numel() == b.numel():
                r["latent_pcc"] = float(torch.corrcoef(torch.stack([a, b]))[0, 1].item())
                r["latent_rrmse"] = float(((a - b).pow(2).mean().sqrt() / b.std()).item())
            else:
                r["latent_note"] = f"sizes differ: {a.numel()} vs {b.numel()}"
        print(json.dumps(r))
        res.append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "open_clip": open_clip.__version__,
            "pyiqa": pyiqa.__version__,
            "torch": torch.__version__,
            "scores": res,
        },
        open(args.out, "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
