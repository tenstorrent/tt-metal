# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 reference image embeddings on CPU, to check an encoder service against.

Each image goes through GLM-5.4's image processor, then Hugging Face's vision tower on the checkpoint's weights (bf16,
as the tower ships). <out>/<name>.safetensors holds
    rows  [image tokens, 6144] bf16  the image's embedding rows (pooler_output)
    grid  [2] int64                  its token grid (rows, columns)
and <out>/manifest.json the checkpoint, the transformers version and each image's file, sha256, grid and token count.

Run from the tt-metal root, with models/demos/glm53_flash/requirements.txt installed:

    python3 -m models.demos.deepseek_v3_d_p.scripts.glm54_vision_ref_embeddings --out <dir> \\
        [--image <path> ...] [--checkpoint <GLM-5.4-BF16>] [--golden <GLM-5.4 image golden dir>]

--golden compares the rows of the golden's image (matched by sha256) with its media/image_rows.safetensors.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import transformers
from loguru import logger
from PIL import Image
from safetensors.torch import load_file, save_file

from models.demos.glm53_flash.multimodal.media import GLM54Media
from models.demos.glm53_flash.tests.test_vision import build_hf_vision, hf_vision_config
from models.demos.glm53_flash.tt.vision import load_vision_weights

LLAMA_PROMPTS = "models/ttt_compat/demo/sample_prompts/llama_models"
IMAGES = {
    "pasta": f"{LLAMA_PROMPTS}/pasta.jpeg",
    "perf_report": "models/perf/images/example_perf_report.png",
    "ocr_image": f"{LLAMA_PROMPTS}/ocr_image.jpeg",
    "house": "models/sample_data/house_in_field_1080p.jpg",
    "cat": "models/sample_data/huggingface_cat_image.jpg",
    "cluster_cabling": "tests/scale_out/4x_bh_quietbox/images/cluster_cabling.jpg",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", help="image to encode (repeatable); default: IMAGES")
    parser.add_argument("--checkpoint", type=Path, default=Path("/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16"))
    parser.add_argument("--golden", type=Path, help="GLM-5.4 image golden directory to compare with")
    args = parser.parse_args()
    torch.set_num_threads(os.cpu_count())

    images = {p.stem: p for p in args.image} if args.image else {name: Path(f) for name, f in IMAGES.items()}
    if args.image and len(images) != len(args.image):
        raise ValueError("--image names must have distinct file stems")
    media = GLM54Media(json.loads((args.checkpoint / "config.json").read_text()))
    tower = build_hf_vision(hf_vision_config(args.checkpoint), load_vision_weights(args.checkpoint), torch.bfloat16)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint": str(args.checkpoint), "transformers": transformers.__version__, "images": {}}
    for name, path in images.items():
        item = media.prepare_image(Image.open(path))
        pixels, grid = media.pixel_values(item)
        with torch.no_grad():
            rows = tower(pixels.to(torch.bfloat16), grid_thw=grid).pooler_output.to(torch.bfloat16)
        assert rows.shape[0] == item.n_tokens, f"{name}: {rows.shape[0]} rows for {item.n_tokens} image tokens"
        save_file({"rows": rows.contiguous(), "grid": torch.tensor(item.token_grid)}, args.out / f"{name}.safetensors")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["images"][name] = {
            "file": str(path),
            "sha256": sha,
            "grid": list(item.token_grid),
            "tokens": len(rows),
        }
        logger.info(f"{name}: {len(rows)} tokens, grid {item.token_grid}")

    if args.golden:
        meta = json.loads((args.golden / "metadata.json").read_text())
        name = next((n for n, e in manifest["images"].items() if e["sha256"] == meta["image"]["sha256"]), None)
        if name is None:
            raise ValueError(f"none of the images is the golden's {meta['image']['file']}")
        want = load_file(args.golden / "media/image_rows.safetensors")["image_rows"]
        got = load_file(args.out / f"{name}.safetensors")["rows"]
        assert got.shape == want.shape, f"{name}: rows {tuple(got.shape)}, golden {tuple(want.shape)}"
        diff = (got.float() - want.float()).abs().max().item()
        manifest["golden"] = {
            "dir": str(args.golden),
            "image": name,
            "identical": torch.equal(got, want),
            "max_abs_diff": diff,
        }
        logger.info(f"golden {args.golden}: {name} identical={torch.equal(got, want)} max |diff| {diff:.3g}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
