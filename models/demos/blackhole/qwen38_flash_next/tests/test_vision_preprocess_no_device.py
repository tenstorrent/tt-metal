# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The host image preprocessing against the checkpoint's HF image processor: ``preprocess_image`` must resize the uint8
pixels with the same torchvision bicubic kernel, so the patches agree with ``Qwen2VLImageProcessor`` on sizes the
processor changes.  No device and no TTNN import."""

from __future__ import annotations

import pytest
from transformers import Qwen2VLImageProcessor

from models.demos.blackhole.qwen38_flash_next.tests.helpers import vision_fixture
from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig, preprocess_image, smart_resize

CONFIG = VisionTowerConfig()


def _checkpoint_image_processor() -> Qwen2VLImageProcessor:
    """``Qwen2VLImageProcessor`` with the checkpoint's preprocessor_config values (no hub download)."""

    return Qwen2VLImageProcessor(
        size={"shortest_edge": CONFIG.min_pixels, "longest_edge": CONFIG.max_pixels},
        patch_size=CONFIG.patch_size,
        temporal_patch_size=CONFIG.temporal_patch_size,
        merge_size=CONFIG.spatial_merge_size,
        image_mean=[CONFIG.image_mean] * CONFIG.in_channels,
        image_std=[CONFIG.image_std] * CONFIG.in_channels,
    )


@pytest.mark.parametrize("height,width", [(37, 53), (203, 131), (400, 300), (1000, 17)])
def test_preprocess_image_matches_the_checkpoint_image_processor(height, width):
    resized = smart_resize(
        height, width, factor=CONFIG.resize_factor, min_pixels=CONFIG.min_pixels, max_pixels=CONFIG.max_pixels
    )
    assert resized != (height, width), "the test sizes must exercise the processor's resize"
    image = vision_fixture.synthetic_image(993, height, width)
    patches, grid_thw = preprocess_image(image, CONFIG)
    processed = _checkpoint_image_processor()(images=image, return_tensors="pt")
    hf_patches = processed["pixel_values"]
    assert grid_thw.tolist() == processed["image_grid_thw"].tolist()
    assert tuple(patches.shape) == (hf_patches.shape[0], CONFIG.patch_dim)
    assert float((patches - hf_patches).abs().max()) <= 1e-6
