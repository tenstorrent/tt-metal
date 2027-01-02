# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch
from PIL import Image

from models.experimental.qwen_image_2_1.common.config import DROP_IDX
from models.experimental.qwen_image_2_1.tt.pipeline import LATENT_C, QwenImage21Pipeline


def test_edit_target_uses_last_input_image_aspect_ratio():
    pipeline = QwenImage21Pipeline.__new__(QwenImage21Pipeline)
    pipeline.output_resolution = 1024
    pipeline._vae_cfg_json = {"latents_mean": [0.0] * LATENT_C, "latents_std": [1.0] * LATENT_C}
    pipeline._proc = lambda **kwargs: SimpleNamespace(
        input_ids=torch.zeros((1, DROP_IDX + 1), dtype=torch.long),
        pixel_values=None,
        image_grid_thw=None,
    )
    pipeline.te_vl = SimpleNamespace(encode=lambda *args: torch.zeros((DROP_IDX + 1, 4096)))
    pipeline.vae_enc = SimpleNamespace(
        encode=lambda tensor: torch.zeros((1, LATENT_C, tensor.shape[-2] // 16, tensor.shape[-1] // 16))
    )

    images = [Image.new("RGB", (32, 32)), Image.new("RGB", (160, 110))]
    *_, target_hw = pipeline.encode_prompt_with_images("Change the background", images)

    assert target_hw == (864 // 16, 1248 // 16)
