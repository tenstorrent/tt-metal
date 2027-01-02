# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash image geometry and span layout, on the host and without torch or ttnn.

An image becomes an `n_vit_h x n_vit_w` grid of 14x14 ViT patches and, after the aligner's 3x3 downsample, an
`n_llm_h x n_llm_w` grid of tokens. The LLM sees the grid folded into one span

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

of `n_llm_h * (n_llm_w + 1) + 2` positions, all carrying the same `image_token_id`: the aligner's rows fill the IMAGE
positions in reading order and the three learned delimiter embeddings fill the rest.

`plan_image_grid` is the checkpoint's `inference/image_processor.py:plan_image_grid` (with `max_wh_ratio` None, as in
DeepSeek-V4.1-Flash-1214) and `tt-frontend-crates`' `deepseek_v41::plan_image_grid`, so a router that counts the span
from the image's size and this module agree on every size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PATCH_SIZE = 14
DOWNSAMPLE = 3
MAX_IMAGE_TOKENS = 1024
"""The folded span's budget, delimiters included."""
MIN_PIXELS = 295936  # 544 * 544
IMAGE_TOKEN_ID = 129264  # <｜deepseek_image｜>

# Token types of a span's positions, as the checkpoint's `image_processor.py` numbers them.
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class GridSpec:
    """The vision settings of the checkpoint's config.json that decide an image's grid."""

    patch_size: int = PATCH_SIZE
    downsample: int = DOWNSAMPLE
    min_pixels: int = MIN_PIXELS
    max_tokens: int = MAX_IMAGE_TOKENS

    def __post_init__(self) -> None:
        if self.patch_size <= 0 or self.downsample <= 0 or self.min_pixels < 0:
            raise ValueError(f"{self}: patch size and downsample must be positive and min_pixels not negative")
        if self.max_tokens < 4:  # one cell, one row separator and two delimiters
            raise ValueError(f"{self}: a span needs at least 4 tokens")


@dataclass(frozen=True)
class ImagePlan:
    """Pixel canvas, patch grid and token grid of one image; every dimension is (height, width)."""

    canvas: tuple[int, int]
    """Pixels of the resized and padded image: multiples of the patch size."""
    vit_grid: tuple[int, int]
    """Rows and columns of ViT patches."""
    llm_grid: tuple[int, int]
    """Rows and columns of tokens after the aligner's downsample (a partial last block counts)."""
    downsample: int = DOWNSAMPLE
    """The aligner's downsample ratio the grids were planned with."""

    @property
    def n_tokens(self) -> int:
        """Positions of the folded span: the rows of the stored value."""
        return span_tokens(*self.llm_grid)

    @property
    def n_cells(self) -> int:
        """Aligner rows: the IMAGE positions of the span."""
        return self.llm_grid[0] * self.llm_grid[1]

    @property
    def n_vit_patches(self) -> int:
        return self.vit_grid[0] * self.vit_grid[1]

    def padded_vit_patches(self) -> int:
        """Patches the aligner unfolds: the grid padded up to whole downsample x downsample blocks."""
        return self.llm_grid[0] * self.downsample * self.llm_grid[1] * self.downsample


def span_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(canvas_height: int, canvas_width: int, spec: GridSpec) -> tuple[int, int]:
    """Token grid the aligner makes from a canvas of this size."""
    p, d = spec.patch_size, spec.downsample
    return math.ceil((canvas_height // p) / d), math.ceil((canvas_width // p) / d)


def _solve_resize_ratio(height: int, width: int, spec: GridSpec) -> tuple[int, int]:
    """Largest aspect-preserving canvas whose span fits max_tokens."""
    r = height / width
    max_w = math.sqrt((spec.max_tokens - 2) / r + 0.25) - 0.5
    max_h = max_w * r
    cell = spec.patch_size * spec.downsample
    if max_w < 1.0:  # very tall: one column
        return (spec.max_tokens - 2) // 2 * cell, cell
    if max_h < 1.0:  # very wide: one row
        return cell, (spec.max_tokens - 3) * cell
    beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
    p = spec.patch_size
    return math.floor(height * beta / p) * p, math.floor(width * beta / p) * p


def plan_image_grid(width: int, height: int, spec: GridSpec | None = None) -> ImagePlan:
    """Resize plan for an image of `width` x `height` pixels: a pure function of the size.

    An image under `min_pixels` is scaled up to it (each side truncated, as Python's `int` does), the canvas is the
    size rounded up to whole patches, and one over the token budget is scaled down to the largest canvas that fits.
    No aspect ratio is refused. ValueError for a side that is not positive."""
    spec = spec or GridSpec()
    if width <= 0 or height <= 0:
        raise ValueError(f"an image of {width}x{height} pixels has no area")
    p = spec.patch_size
    w, h = width, height
    if w * h < spec.min_pixels:
        ratio = (spec.min_pixels / (w * h)) ** 0.5
        w, h = int(w * ratio), int(h * ratio)
    best_w, best_h = math.ceil(w / p) * p, math.ceil(h / p) * p
    n_h, n_w = llm_grid(best_h, best_w, spec)
    if span_tokens(n_h, n_w) > spec.max_tokens:
        best_h, best_w = _solve_resize_ratio(h, w, spec)
        n_h, n_w = llm_grid(best_h, best_w, spec)
    if n_h < 1 or n_w < 1 or span_tokens(n_h, n_w) > spec.max_tokens:
        raise ValueError(f"no canvas for {width}x{height} fits {spec.max_tokens} tokens")
    return ImagePlan((best_h, best_w), (best_h // p, best_w // p), (n_h, n_w), spec.downsample)


def placed_size(width: int, height: int, canvas: tuple[int, int]) -> tuple[int, int]:
    """(height, width) the image is resized to inside `canvas` (height, width) by Pillow's `ImageOps.pad`: the largest
    size of its aspect ratio that fits, each side rounded half to even. A side of 0 is an image too thin for its canvas:
    a recent Pillow then pastes nothing (and an older one raises), and the frontend's planner refuses it."""
    canvas_h, canvas_w = canvas
    resize_h, resize_w = canvas_h, canvas_w
    if width / height > canvas_w / canvas_h:
        resize_h = round(height / width * canvas_w)
    elif width / height < canvas_w / canvas_h:
        resize_w = round(width / height * canvas_h)
    return resize_h, resize_w


def token_types(n_llm_h: int, n_llm_w: int) -> np.ndarray:
    """The type of each position of the span, int64 [n_tokens]: IMAGE_START, then per row n_llm_w IMAGE and an
    IMAGE_NEW_LINE, then IMAGE_END."""
    types = np.empty(span_tokens(n_llm_h, n_llm_w), np.int64)
    types[0], types[-1] = IMAGE_START, IMAGE_END
    rows = types[1:-1].reshape(n_llm_h, n_llm_w + 1)
    rows[:, :n_llm_w], rows[:, n_llm_w] = IMAGE, IMAGE_NEW_LINE
    return types


def fold_span(aligner_rows: np.ndarray, delimiters: np.ndarray, n_llm_h: int, n_llm_w: int) -> np.ndarray:
    """The span's rows: the aligner's [n_llm_h * n_llm_w, hidden] rows in reading order with the learned delimiter
    embeddings between them. `delimiters` is [3, hidden] in the order IMAGE_START, IMAGE_NEW_LINE, IMAGE_END.

    Both are bf16 bit patterns (uint16); the result is [span_tokens, hidden] uint16, as the stored value holds it."""
    if aligner_rows.dtype != np.uint16 or delimiters.dtype != np.uint16:
        raise ValueError(f"rows are bf16 bit patterns (uint16), got {aligner_rows.dtype} and {delimiters.dtype}")
    if aligner_rows.ndim != 2 or aligner_rows.shape[0] != n_llm_h * n_llm_w:
        raise ValueError(f"{aligner_rows.shape} aligner rows for a {n_llm_h}x{n_llm_w} grid")
    hidden = aligner_rows.shape[1]
    if delimiters.shape != (3, hidden):
        raise ValueError(f"delimiters {delimiters.shape}, not (3, {hidden}): start, new line, end")
    out = np.empty((span_tokens(n_llm_h, n_llm_w), hidden), np.uint16)
    out[0], out[-1] = delimiters[IMAGE_START], delimiters[2]
    rows = out[1:-1].reshape(n_llm_h, n_llm_w + 1, hidden)
    rows[:, :n_llm_w] = aligner_rows.reshape(n_llm_h, n_llm_w, hidden)
    rows[:, n_llm_w] = delimiters[1]
    return out
