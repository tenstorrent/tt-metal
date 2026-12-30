# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Image pre-processing on the host: a PIL image to `(pixel_values, grid_thws)`, as Kimi-K3's HF
processor (`reference/kimi_k3_vision_processing.py`) produces them. Two steps: `resize_image` (resize and
pad, uint8) and `pixels_to_patches` (normalize and patchify, float32); `image_to_patches` runs both.
`resize_array` is `resize_image` for a uint8 RGB array; an image that needs no resize skips PIL.

This is layer 1 of the padding: the image is padded with black on the bottom and right to a multiple
of `merge_kernel_size * patch_size` (28 px), and after normalization that black is -1.0. Those pad
patches are real tokens. Layer 2 is the zero rows up to the length of its bucket
(`tests.host_prep.prepare_host_inputs`).

Every Pillow mode is accepted, converted as HF does: the image is resized in its own mode, and only
then made RGB. HF leaves RGB pixels unchanged, even if a PNG names a transparent RGB color. In other
modes, an alpha band or `transparency` metadata triggers compositing onto HF's chessboard (`chessboard`);
otherwise the image is converted to RGB. The order matters, because Pillow
resizes P and 1 with nearest neighbour and RGBA and LA with premultiplied alpha. The default `config.max_patches`
holds the grid of every image size; with a smaller one, an image over it is rejected before the
resize, never shrunk to fit. `tests/test_image_prep.py` checks the rest bit for bit against the HF copy.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from .model_config import MoonViTConfig, check_grid

# `image_mean` and `image_std` of `preprocessor_config.json`, the same for every channel.
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5
CHESSBOARD_SQUARE = 8
CHESSBOARD_WHITE = 255
CHESSBOARD_GRAY = 180


class ResizePlan(NamedTuple):
    new_w: int
    new_h: int
    pad_w: int
    pad_h: int
    grid_h: int
    grid_w: int


def resize_plan(width: int, height: int, config: MoonViTConfig) -> ResizePlan:
    """HF's `navit_resize_image`: shrink (never enlarge) to the patch limits, then pad each side to a
    multiple of one merge window."""
    p, side = config.patch_size, config.max_side_patches
    s1 = math.sqrt(config.in_patch_limit / (max(1.0, width // p) * max(1.0, height // p)))
    scale = min(1.0, s1, side * p / width, side * p / height)
    new_w = min(max(1, int(width * scale)), side * p)
    new_h = min(max(1, int(height * scale)), side * p)
    fh, fw = config.merge_kernel_size[0] * p, config.merge_kernel_size[1] * p
    pad_h, pad_w = (fh - new_h % fh) % fh, (fw - new_w % fw) % fw
    return ResizePlan(new_w, new_h, pad_w, pad_h, (new_h + pad_h) // p, (new_w + pad_w) // p)


def resize_image(image: Image.Image, config: MoonViTConfig) -> np.ndarray:
    """A PIL image of any mode -> uint8 [H, W, 3], resized, made RGB and padded with black as HF's processor does.
    H and W are multiples of one merge window (28 px), so the image is whole patches and whole merge windows."""
    return _resize_and_pad(image, image.width, image.height, config)


def resize_array(media: np.ndarray, config: MoonViTConfig, out: np.ndarray | None = None) -> np.ndarray:
    """`resize_image` for uint8 RGB pixels [height, width, 3]. An image that needs no resize never goes through PIL
    (at scale 1 Pillow's resize returns a copy, so this is the same), and is copied once, into the padded array.
    With `out`, a uint8 array of the padded size, the result is written there and `out` is returned: a video chunk
    takes each frame straight into its own array."""
    if media.dtype != np.uint8 or media.ndim != 3 or media.shape[2] != 3 or 0 in media.shape:
        raise ValueError(f"expected a non-empty uint8 RGB [height, width, 3] array, got {media.dtype} {media.shape}")
    return _resize_and_pad(media, media.shape[1], media.shape[0], config, out)


def chessboard(height: int, width: int) -> np.ndarray:
    """HF's background for transparent pixels, uint8 [height, width, 1]: squares of CHESSBOARD_SQUARE px, white where
    the square's row and column indices sum to an even number and gray elsewhere."""
    rows = np.arange(height)[:, None] // CHESSBOARD_SQUARE
    cols = np.arange(width)[None, :] // CHESSBOARD_SQUARE
    return np.where((rows + cols) % 2 == 1, CHESSBOARD_GRAY, CHESSBOARD_WHITE).astype(np.uint8)[:, :, None]


def composite(rgba: np.ndarray) -> np.ndarray:
    """uint8 RGBA [height, width, 4] over the chessboard -> uint8 RGB, in float32 and truncated, as HF's
    `fill_transparent_bg_with` does."""
    alpha = (rgba[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    return (alpha * rgba[:, :, :3] + (1 - alpha) * chessboard(*rgba.shape[:2])).astype(np.uint8)


def _to_rgb(image: Image.Image | np.ndarray) -> np.ndarray:
    """A resized image -> uint8 RGB pixels, as HF's `fill_transparent_bg_with`: RGB as it is, an image with alpha
    over the chessboard, any other mode through Pillow's conversion."""
    if isinstance(image, np.ndarray) or image.mode == "RGB":
        return np.asarray(image)
    if "A" in image.getbands() or "transparency" in image.info:
        return composite(np.asarray(image.convert("RGBA")))
    return np.asarray(image.convert("RGB"))


def _resize_and_pad(
    image: Image.Image | np.ndarray, width: int, height: int, config: MoonViTConfig, out: np.ndarray | None = None
) -> np.ndarray:
    """The steps `resize_image` and `resize_array` share, for an image of width x height: check the grid, resize
    with Pillow only if the size changes, make it RGB, and pad."""
    plan = resize_plan(width, height, config)
    try:
        check_grid(torch.tensor([[1, plan.grid_h, plan.grid_w]]), config)
    except ValueError as e:
        raise ValueError(f"image {width}x{height}: {e}") from e
    if (plan.new_w, plan.new_h) != (width, height):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = image.resize((plan.new_w, plan.new_h), resample=Image.Resampling.BICUBIC)
    return _pad(_to_rgb(image), plan, out)


def _pad(pixels: np.ndarray, plan: ResizePlan, out: np.ndarray | None = None) -> np.ndarray:
    """`np.pad` with black on the bottom and right, zeroing only the pad; into `out` when given, else a new array."""
    height, width = pixels.shape[:2]
    shape = (height + plan.pad_h, width + plan.pad_w, 3)
    if out is None:
        out = np.empty(shape, np.uint8)
    elif out.shape != shape or out.dtype != np.uint8:
        raise ValueError(f"out must be uint8 {shape}, got {out.dtype} {out.shape}")
    out[:height, :width] = pixels
    out[:height, width:] = 0
    out[height:] = 0
    return out


def check_pixels(pixels: np.ndarray, config: MoonViTConfig) -> tuple[int, int, int]:
    """The grid (t, h, w) of `resize_image`'s output, uint8 [H, W, 3] (t = 1), or of a video chunk of t such frames,
    uint8 [t, H, W, 3]. ValueError unless H and W are multiples of one merge window and the grid is within the
    config's limits (`check_grid`)."""
    fh, fw = (k * config.patch_size for k in config.merge_kernel_size)
    shape = pixels.shape
    frame = shape[-3:] if len(shape) in (3, 4) else shape
    if pixels.dtype != np.uint8 or len(frame) != 3 or frame[2] != 3 or frame[0] % fh or frame[1] % fw:
        raise ValueError(
            f"expected uint8 [H, W, 3] or [t, H, W, 3], H a multiple of {fh} and W of {fw}; got {pixels.dtype} {shape}"
        )
    t = shape[0] if len(shape) == 4 else 1
    h, w = frame[0] // config.patch_size, frame[1] // config.patch_size
    check_grid(torch.tensor([[t, h, w]]), config)
    return t, h, w


def check_pixel_values(
    pixel_values: torch.Tensor, grid_thws: torch.Tensor, config: MoonViTConfig
) -> tuple[int, int, int]:
    """The grid (t, h, w) of `grid_thws` (`check_grid`); ValueError unless `pixel_values` is (t*h*w, C, p, p)."""
    t, h, w = check_grid(grid_thws, config)
    expected = (t * h * w, config.in_channels, config.patch_size, config.patch_size)
    if tuple(pixel_values.shape) != expected:
        raise ValueError(f"pixel_values {tuple(pixel_values.shape)} != {expected} for grid {t}x{h}x{w}")
    return t, h, w


def pixels_to_patches(pixels: np.ndarray, config: MoonViTConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """`resize_image`'s uint8 [H, W, 3], or a chunk of t such frames [t, H, W, 3] -> `pixel_values` (t*h*w, 3, p, p)
    float32, frame by frame, each in raster order, and `grid_thws` [[t, h, w]] int64: normalized and cut into patches
    as HF's processor does."""
    t, h, w = check_pixels(pixels, config)
    grid_thws = torch.tensor([[t, h, w]], dtype=torch.int64)
    p = config.patch_size

    x = (pixels / 255.0).astype(np.float32)
    x -= IMAGE_MEAN
    x *= 1.0 / IMAGE_STD
    x = x.reshape(t, h, p, w, p, 3).transpose(0, 1, 3, 5, 2, 4).reshape(-1, 3, p, p)
    return torch.from_numpy(x), grid_thws


def image_to_patches(image: Image.Image, config: MoonViTConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """A PIL image -> `pixel_values` (h*w, 3, p, p) float32 in raster order and `grid_thws` [[1, h, w]] int64:
    `resize_image`, then `pixels_to_patches`."""
    return pixels_to_patches(resize_image(image, config), config)
