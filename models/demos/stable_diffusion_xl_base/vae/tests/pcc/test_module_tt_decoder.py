# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
import gc
from pathlib import Path

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKL
from loguru import logger
from PIL import Image, ImageOps

import ttnn
from models.common.utility_functions import is_blackhole, torch_random
from models.demos.stable_diffusion_xl_base.vae.tt.model_configs import load_vae_model_optimisations
from models.demos.stable_diffusion_xl_base.vae.tt.tt_decoder import TtDecoder
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc

# <repo>/models/sample_data, so that the test does not depend on the working directory
SAMPLE_IMAGE = Path(__file__).resolve().parents[5] / "sample_data" / "huggingface_cat_image.jpg"


@torch.no_grad()
@pytest.mark.parametrize(
    "image_resolution, input_shape, pcc",
    [
        # 1024x1024 image resolution
        ((1024, 1024), (1, 4, 128, 128), 0.93),
        # 512x512 image resolution
        ((512, 512), (1, 4, 64, 64), 0.95),
    ],
)
def test_vae_decoder(
    device,
    image_resolution,
    input_shape,
    pcc,
    debug_mode,
    is_ci_env,
    is_ci_v2_env,
    sdxl_base_vae_location,
    reset_seeds,
):
    if image_resolution == (512, 512) and is_blackhole():
        pytest.skip("512x512 not supported on Blackhole")
    vae = AutoencoderKL.from_pretrained(
        sdxl_base_vae_location,
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=is_ci_v2_env or is_ci_env,
        subfolder=None if is_ci_v2_env else "vae",
    )
    vae.eval()
    state_dict = vae.state_dict()

    torch_vae = vae.decoder

    logger.info("Loading weights to device")
    model_config = load_vae_model_optimisations(image_resolution)
    tt_vae = TtDecoder(device, state_dict, model_config=model_config, debug_mode=debug_mode)
    logger.info("Loaded weights")
    torch_input_tensor = torch_random(input_shape, -0.1, 0.1, dtype=torch.float32)

    logger.info("Running reference model")
    torch_output_tensor = torch_vae(torch_input_tensor)
    logger.info("Torch model done")

    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    B, C, H, W = list(ttnn_input_tensor.shape)

    ttnn_input_tensor = ttnn.permute(ttnn_input_tensor, (0, 2, 3, 1))
    ttnn_input_tensor = ttnn.reshape(ttnn_input_tensor, (B, 1, H * W, C))

    logger.info("Running TT model")
    output_tensor, [C, H, W] = tt_vae.forward(ttnn_input_tensor, [B, C, H, W])
    logger.info("TT model done")

    output_tensor = ttnn.to_torch(output_tensor, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0)).float()
    output_tensor = output_tensor.reshape(B, C, H, W)

    del vae
    gc.collect()

    _, pcc_message = assert_with_pcc(torch_output_tensor, output_tensor, pcc)
    logger.info(f"PCC is: {pcc_message}")


@torch.no_grad()
@pytest.mark.parametrize("image_resolution", [(1024, 1024), (512, 512)])
def test_vae_decoder_output_scale(
    device,
    image_resolution,
    debug_mode,
    is_ci_env,
    is_ci_v2_env,
    sdxl_base_vae_location,
):
    if image_resolution == (512, 512) and is_blackhole():
        pytest.skip("512x512 not supported on Blackhole")
    vae = AutoencoderKL.from_pretrained(
        sdxl_base_vae_location,
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=is_ci_v2_env or is_ci_env,
        subfolder=None if is_ci_v2_env else "vae",
    )
    vae.eval()

    model_config = load_vae_model_optimisations(image_resolution)
    tt_vae = TtDecoder(device, vae.state_dict(), model_config=model_config, debug_mode=debug_mode)

    # A real latent: with random input a change of output scale does not show
    image = Image.open(SAMPLE_IMAGE).convert("RGB")
    image = ImageOps.fit(image, image_resolution)
    image = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
    torch_input_tensor = vae.post_quant_conv(vae.encode(image).latent_dist.mean)
    torch_output_tensor = vae.decoder(torch_input_tensor)

    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    B, C, H, W = list(ttnn_input_tensor.shape)

    ttnn_input_tensor = ttnn.permute(ttnn_input_tensor, (0, 2, 3, 1))
    ttnn_input_tensor = ttnn.reshape(ttnn_input_tensor, (B, 1, H * W, C))

    output_tensor, [C, H, W] = tt_vae.forward(ttnn_input_tensor, [B, C, H, W])
    output_tensor = ttnn.to_torch(output_tensor, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0)).float()
    output_tensor = output_tensor.reshape(B, C, H, W)

    # PCC does not see a change of scale, so compare the mean magnitude as well
    scale = (output_tensor.abs().mean() / torch_output_tensor.abs().mean()).item()
    logger.info(f"Output scale relative to the reference: {scale:.5f}")
    assert abs(scale - 1) < 0.02, f"Decoder output scale is {scale:.5f} of the reference"
