# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""HF fp32 CPU reference for the pplx-embed-v2-context-0.6b vision tower, with per-block captures.

Inputs come from the model's own image path: `PplxContextualModel.prepare_images` (Qwen3VLProcessor,
min_pixels 16384, max_pixels 1800000, mean/std 0.5) turns PIL images into `pixel_values`
[N_patches, 3*2*16*16] (patches already in 2x2 merge-block order) and `image_grid_thw` [n_images, 3].
The reference then runs `model.visual(pixel_values, grid_thw)` (`Qwen3_5VisionModel`, fp32, sdpa:
block-diagonal attention per image) and captures with forward hooks:

  patch_embed      patch-embed (Conv3d) output                        [N, 768]
  block_in[0]      patch_embed + interpolated position embedding      [N, 768]
  block_out[i]     vision block i output (block_in[i] = block_out[i-1])[N, 768]
  cos, sin         2D rotary position embeddings                      [N, 64]
  merged           merger output (the tower output, pooler_output)    [N / 4, 1024]
  attn_out[i] / mlp_out[i]   optional sub-layer outputs (capture_sublayers)

Test images (`TEST_IMAGES`) are real images from the repository plus one rendered text page; each is
identified by name. References are memoized under `reference_cache_dir()` with the image bytes, the
processor bounds and `vision_reference_code_hash()` in the key.
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass, field
from pathlib import Path

import torch

from models.demos.pplx_embed_v2_context.reference.hf_reference import load_reference_model, reference_cache_dir
from models.demos.pplx_embed_v2_context.tt.config import HF_REVISION

MIN_PIXELS = 16384
MAX_PIXELS = 1800000

_REPO = Path(__file__).resolve().parents[4]

# name -> repository image (path relative to the tt-metal root) or "render:<w>x<h>" (rendered text page)
TEST_IMAGES = {
    "min_pixels": "models/sample_data/torchvision_mnist_digit_7.jpg",  # 28x28 -> upscaled to min_pixels
    "dog_512": "models/demos/multimodal/gemma3/dog.jpg",  # 512x512
    "page_800x1100": "render:800x1100",  # document-page-like, non-square
    "max_pixels": "models/sample_data/demo.jpeg",  # 2048x1365 -> downscaled to max_pixels
    "cat_640x480": "models/sample_data/huggingface_cat_image.jpg",
    "ocr_248x76": "models/sample_data/iam_ocr_image.jpg",
}


PAGE_TEXT_FILE = Path(__file__).resolve().parent / "page_800x1100.txt"


def _page_text() -> str:
    """Deterministic natural-language text for the rendered page. Frozen copy of the words this
    model folder's README put on the 800x1100 page as of P3 (one rendered line per file line), so
    README edits do not change the fixture image, its HF cache keys or the recorded scores."""
    return PAGE_TEXT_FILE.read_text()


def render_text_page(width: int, height: int):
    """White page with black text wrapped to the width (PIL default font, deterministic)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    margin, y, line_h = 40, 40, 24
    words = _page_text().split()
    line = ""
    for w in words:
        trial = f"{line} {w}".strip()
        if draw.textlength(trial, font=font) > width - 2 * margin:
            draw.text((margin, y), line, fill="black", font=font)
            y += line_h
            line = w
            if y > height - margin - line_h:
                break
        else:
            line = trial
    if line and y <= height - margin - line_h:
        draw.text((margin, y), line, fill="black", font=font)
    draw.rectangle((margin, height - 30, width - margin, height - 26), fill=(40, 90, 200))
    return img


def load_test_image(name: str):
    from PIL import Image

    src = TEST_IMAGES[name]
    if src.startswith("render:"):
        w, h = map(int, src.split(":")[1].split("x"))
        return render_text_page(w, h)
    return Image.open(_REPO / src).convert("RGB")


def image_fingerprint(name: str) -> str:
    img = load_test_image(name)
    return hashlib.sha1(img.tobytes() + repr(img.size).encode()).hexdigest()[:12]


def prepare_pixels(model, images, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS):
    """PIL images -> (pixel_values [N, 1536] fp32, image_grid_thw [n, 3] int64) via the model's own
    `prepare_images` (one batch, all images)."""
    feats = model.prepare_images(list(images), min_pixels=min_pixels, max_pixels=max_pixels)
    return feats["pixel_values"].float(), feats["image_grid_thw"].long()


def vision_reference_code_hash() -> str:
    """HF revision, transformers / torch versions and the source of the input builders and the runner."""
    import transformers

    parts = [
        HF_REVISION,
        transformers.__version__,
        torch.__version__,
        repr(TEST_IMAGES),
        str(MIN_PIXELS),
        str(MAX_PIXELS),
    ]
    parts += [
        inspect.getsource(f)
        for f in (
            load_reference_model,
            _page_text,
            render_text_page,
            load_test_image,
            prepare_pixels,
            run_vision_reference,
        )
    ]
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]


@dataclass
class VisionReference:
    names: list[str]
    pixel_values: torch.Tensor  # [N, 1536]
    grid_thw: torch.Tensor  # [n_images, 3]
    patch_embed: torch.Tensor  # [N, 768]
    block_in0: torch.Tensor  # [N, 768]
    block_out: dict[int, torch.Tensor]  # i -> [N, 768]
    cos: torch.Tensor  # [N, 64]
    sin: torch.Tensor  # [N, 64]
    merged: torch.Tensor  # [N / 4, 1024]
    attn_out: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_out: dict[int, torch.Tensor] = field(default_factory=dict)

    def block_in(self, i: int) -> torch.Tensor:
        return self.block_in0 if i == 0 else self.block_out[i - 1]

    @property
    def patches_per_image(self) -> list[int]:
        return [int(t * h * w) for t, h, w in self.grid_thw.tolist()]

    def split_merged(self, x: torch.Tensor) -> list[torch.Tensor]:
        """[sum N_i / 4, D] -> per-image merged tokens."""
        return list(torch.split(x, [n // 4 for n in self.patches_per_image]))


@torch.inference_mode()
def run_vision_reference(
    model, pixel_values: torch.Tensor, grid_thw: torch.Tensor, capture_sublayers: tuple[int, ...] = ()
) -> dict:
    """model.visual forward in fp32 on CPU with hooks (see module docstring)."""
    visual = model.visual
    cap: dict = {"block_out": {}, "attn_out": {}, "mlp_out": {}}
    hooks = []

    def blk_hook(i):
        def hook(_m, args, kwargs, out):
            if i == 0:
                cap["block_in0"] = (args[0] if args else kwargs["hidden_states"]).detach().clone()
                pe = kwargs.get("position_embeddings")
                cap["cos"], cap["sin"] = pe[0].detach().clone(), pe[1].detach().clone()
            cap["block_out"][i] = out.detach().clone()

        return hook

    def sub_hook(store, i):
        def hook(_m, _args, out):
            cap[store][i] = out.detach().clone()

        return hook

    hooks.append(
        visual.patch_embed.register_forward_hook(lambda _m, _a, out: cap.__setitem__("patch_embed", out.clone()))
    )
    for i, blk in enumerate(visual.blocks):
        hooks.append(blk.register_forward_hook(blk_hook(i), with_kwargs=True))
        if i in capture_sublayers:
            hooks.append(blk.attn.register_forward_hook(sub_hook("attn_out", i)))
            hooks.append(blk.mlp.register_forward_hook(sub_hook("mlp_out", i)))
    try:
        out = visual(pixel_values.float(), grid_thw=grid_thw, return_dict=True)
    finally:
        for h in hooks:
            h.remove()
    cap["merged"] = out.pooler_output.detach().clone()
    return cap


def cached_vision_reference(
    model_fn, names: list[str], capture_sublayers: tuple[int, ...] = (), cache_dir: Path | None = None
) -> VisionReference:
    """prepare_pixels(images by name) + run_vision_reference, memoized on disk.

    model_fn: zero-arg callable returning the HF model (called only on a cache miss).
    Key: vision_reference_code_hash(), the names, each image's pixel fingerprint, capture_sublayers.
    """
    key = "|".join(
        [
            vision_reference_code_hash(),
            ",".join(names),
            ",".join(image_fingerprint(n) for n in names),
            str(capture_sublayers),
        ]
    )
    path = (cache_dir or reference_cache_dir()) / f"vision_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pt"
    if path.exists():
        return VisionReference(**torch.load(path, weights_only=False))
    model = model_fn()
    pixel_values, grid_thw = prepare_pixels(model, [load_test_image(n) for n in names])
    cap = run_vision_reference(model, pixel_values, grid_thw, capture_sublayers)
    ref = VisionReference(names=list(names), pixel_values=pixel_values, grid_thw=grid_thw, **cap)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ref.__dict__, path)
    return ref
