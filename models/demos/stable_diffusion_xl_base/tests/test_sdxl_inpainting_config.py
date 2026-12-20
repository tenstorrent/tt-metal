# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.demos.stable_diffusion_xl_base.tt.tt_sdxl_inpainting_pipeline import TtSDXLInpaintingPipelineConfig


def test_inpainting_default_strength():
    config = TtSDXLInpaintingPipelineConfig(num_inference_steps=20, guidance_scale=8.0, is_galaxy=False)

    assert config.strength == 0.99, f"Expected the inpainting default strength 0.99, got {config.strength}"
