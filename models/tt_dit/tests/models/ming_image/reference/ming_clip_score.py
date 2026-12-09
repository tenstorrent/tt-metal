#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CLIP score of reference images vs their spec prompts, with the scorer the tt_dit pipeline tests use
(models/tt_dit/tests/dataset_eval/clip_encoder.py: open_clip ViT-B/32, pretrained "openai";
score = get_clip_score(prompt, PIL image) * 100, the image passed as loaded, e.g. RGBA).

  python ming_clip_score.py --spec spec.yaml --image 0=<p0.png> --image 1=<p1.png> [--cache-dir D] [--out scores.json]
"""

import argparse
import json
import time
from pathlib import Path

import open_clip
import yaml
from PIL import Image

from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--image", action="append", default=[], help="<prompt index>=<png path>, repeatable")
    p.add_argument("--cache-dir", default=None, help="open_clip cache_dir (passed to CLIPEncoder)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    prompts = yaml.safe_load(open(args.spec))["inputs"]["prompts"]
    t = time.time()
    clip = CLIPEncoder(cache_dir=args.cache_dir)
    print(f"open_clip {open_clip.__version__}: loaded ViT-B/32 openai in {time.time() - t:.1f}s (cache_dir={args.cache_dir})")
    res = []
    for item in args.image:
        idx, path = item.split("=", 1)
        img = Image.open(path)
        img.load()
        score = clip.get_clip_score(prompts[int(idx)], img).item() * 100.0
        score_rgb = clip.get_clip_score(prompts[int(idx)], img.convert("RGB")).item() * 100.0
        print(f"prompt {idx}: CLIP {score:.2f} (as loaded, mode {img.mode}) / {score_rgb:.2f} (RGB) {path}")
        res.append({"prompt_index": int(idx), "image": path, "mode": img.mode, "size": list(img.size), "clip": score, "clip_rgb": score_rgb})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"open_clip": open_clip.__version__, "model": "ViT-B/32", "pretrained": "openai", "scores": res}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
