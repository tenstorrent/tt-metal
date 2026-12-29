# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared settings of the Ming-Image tests.

Weights: MING_WEIGHTS (a local checkpoint directory), else the Hugging Face repo (downloaded once, cached).
Images go to MING_OUT (default ./ming_image_out).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from ....pipelines.ming_image.pipeline_ming_image import device_params

MESH_PARAMS = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [((4, 8), {**device_params((4, 8)), "require_exact_physical_num_devices": True})],
    indirect=True,
    ids=["4x8"],
)

# The checkpoint's recommended run.
GENERATE_KWARGS = {"width": 2048, "height": 2048, "num_inference_steps": 12, "guidance_scale": 1.0, "seed": 0}
PROMPTS = [
    "A minimalist e-commerce hero image of a matte white ceramic coffee mug on a pale oak table, soft morning light "
    'from the left, the headline "Slow Mornings" in clean sans-serif type above the mug.',
    "A modern mobile app login screen for a travel company, teal and coral palette, a mountain illustration at the "
    'top, email and password fields, and a rounded "Sign in" button.',
]


def save_image(image, name: str) -> None:
    """Save `image` to MING_OUT and check that it is a 2048x2048 RGBA image and not flat."""
    out = Path(os.environ.get("MING_OUT", "ming_image_out"))
    out.mkdir(parents=True, exist_ok=True)
    image.save(out / f"{name}.png")
    rgba = np.asarray(image)
    assert rgba.shape == (2048, 2048, 4), f"{name}: shape {rgba.shape}"
    assert rgba[..., :3].std() > 5.0, f"{name}: flat image"
