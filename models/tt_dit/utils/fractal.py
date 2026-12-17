# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A deterministic synthetic conditioning image for image-to-video runs, so CI needs no image file."""

from __future__ import annotations

import numpy as np
from PIL import Image


def create_fractal_image(width: int, height: int) -> Image.Image:
    """A Mandelbrot image: content a model would never generate, so a pipeline that ignores its keyframe
    cannot pass a check against it."""
    c = np.linspace(-2.0, 1.0, width)[None, :] + 1j * np.linspace(-1.5, 1.5, height)[:, None]
    z = np.zeros_like(c)
    img = np.zeros(c.shape, dtype=np.uint8)
    for i in range(32):
        z = z * z + c
        img[(img == 0) & (np.abs(z) > 2)] = 255 - 8 * i
    return Image.fromarray(np.dstack((img, np.roll(img, width // 10, 1), np.roll(img, height // 10, 0))), "RGB")
