# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.demos.vision.generative.stable_diffusion.wormhole.common import SD_L1_SMALL_SIZE
from models.demos.vision.generative.stable_diffusion.wormhole.sd_helper_funcs import get_reference_vae
from models.demos.vision.generative.stable_diffusion.wormhole.tt.vae.ttnn_vae_midblock import MidBlock
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


@pytest.mark.parametrize("device_params", [{"l1_small_size": SD_L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize(
    "input_channels, input_height, input_width",
    [
        (512, 64, 64),
    ],
)
def test_vae_midblock(
    device,
    input_channels,
    input_height,
    input_width,
    is_ci_env,
    is_ci_v2_env,
    model_location_generator,
):
    vae = get_reference_vae(is_ci_env, is_ci_v2_env, model_location_generator)

    torch_midblock = vae.decoder.mid_block

    # Run pytorch model
    torch_input = torch.randn([1, input_channels, input_height, input_width])
    torch_output = torch_midblock(torch_input)

    # Initialize ttnn model
    ttnn_model = MidBlock(
        torch_midblock,
        device,
        input_channels,
        input_height,
        input_width,
    )

    # Prepare ttnn input
    ttnn_input = ttnn.from_torch(
        torch_input.permute([0, 2, 3, 1]), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b
    )

    # Run ttnn model twice to test program cache and weights reuse
    ttnn_output = ttnn_model(ttnn_input)
    ttnn_input = ttnn.from_torch(
        torch_input.permute([0, 2, 3, 1]), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b
    )
    ttnn_output = ttnn_model(ttnn_input)

    ttnn_output = ttnn.reshape(ttnn_output, [1, input_height, input_width, input_channels])
    ttnn_output = ttnn.permute(ttnn_output, [0, 3, 1, 2])
    result = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, result, 0.99)
