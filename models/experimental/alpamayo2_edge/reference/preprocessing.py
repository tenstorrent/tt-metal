# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Camera frames to packed vision patches, as the Cosmos3-Edge image processor does it.

Each frame is resized to a multiple of ``patch_size * merge_size`` that fits its
camera's pixel budget, normalized to [-1, 1], and cut into ``patch_size`` patches.
Patches are ordered block-major (the four patches of each 2x2 merge group are
consecutive) and flattened HWC, which is the layout the patch-embedding weights
were trained on.
"""

import math

import torch
from torchvision.transforms.v2 import functional as tvF

PATCH_SIZE = 16
MERGE_SIZE = 2

# Driving profile: camera id -> frames per observation, in the order the model consumes them.
# 0 cross left, 1 front wide, 2 cross right, 3 rear left, 5 rear right, 6 front tele; the
# profile has no camera 4.
CAMERA_FRAME_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
# Pixel budget per frame, (min, max): 640 to 768 patches for the two front cameras, half
# that for the cross and rear cameras.
_PATCH_PIXELS = PATCH_SIZE * PATCH_SIZE
CAMERA_PIXEL_BOUNDS = {
    camera: (640 * _PATCH_PIXELS, 768 * _PATCH_PIXELS)
    if camera in (1, 6)
    else (320 * _PATCH_PIXELS, 384 * _PATCH_PIXELS)
    for camera in CAMERA_FRAME_COUNTS
}


def smart_resize(height: int, width: int, min_pixels: int, max_pixels: int, factor: int = PATCH_SIZE * MERGE_SIZE):
    """Output size: both sides multiples of ``factor``, area in [min_pixels, max_pixels], aspect kept."""
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def patch_grid(height: int, width: int, camera: int) -> tuple[int, int]:
    """Patch grid ``(h, w)`` a ``height x width`` frame from ``camera`` is encoded at."""
    h, w = smart_resize(height, width, *CAMERA_PIXEL_BOUNDS[camera])
    return h // PATCH_SIZE, w // PATCH_SIZE


def patchify(images: torch.Tensor) -> torch.Tensor:
    """``[n, c, H, W]`` float -> ``[n * (H/p) * (W/p), p * p * c]``, block-major, HWC inside a patch."""
    n, c, height, width = images.shape
    p, m = PATCH_SIZE, MERGE_SIZE
    gh, gw = height // p, width // p
    patches = images.reshape(n, c, gh // m, m, p, gw // m, m, p)
    patches = patches.permute(0, 2, 5, 3, 6, 4, 7, 1)
    return patches.reshape(n * gh * gw, p * p * c)


def preprocess_frames(frames: torch.Tensor, cameras: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode uint8 frames ``[n, 3, H, W]`` taken by ``cameras`` ``[n]``.

    Returns ``pixel_values`` ``[num_patches, 768]`` float32 and ``grid_thw`` ``[n, 3]``.
    """
    assert frames.dtype == torch.uint8 and frames.ndim == 4, (frames.dtype, frames.shape)
    height, width = frames.shape[-2:]
    pixel_values, grids = [], []
    for frame, camera in zip(frames, cameras.tolist()):
        gh, gw = patch_grid(height, width, camera)
        resized = tvF.resize(
            frame.unsqueeze(0),
            [gh * PATCH_SIZE, gw * PATCH_SIZE],
            interpolation=tvF.InterpolationMode.BICUBIC,
            antialias=True,
        )
        normalized = (resized.float() / 255.0 - 0.5) / 0.5
        pixel_values.append(patchify(normalized))
        grids.append([1, gh, gw])
    return torch.cat(pixel_values, dim=0), torch.tensor(grids, dtype=torch.long)
