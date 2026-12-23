# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The window attention on non-square stage-1 maps, against the Hugging Face attention.

The PCC tests run square maps only, where the height and the width get the same padding, so they
cannot tell the two paddings apart. Not run in CI: run it on changes to the attention's padding or
window partition.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from ttnn.model_preprocessing import preprocess_model_parameters
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.experimental.swin_v1.common import load_torch_model, SWIN_S_DEPTHS, SWIN_S_L1_SMALL_SIZE
from models.experimental.swin_v1.tt.common import activation_memory_config
from models.experimental.swin_v1.tt.tt_shifted_window_attention import TtShiftedWindowAttention
from models.experimental.swin_v1.tests.pcc.test_ttnn_shifted_window_attention import (
    create_custom_mesh_preprocessor,
    preprocess_attn_mask,
    shifted_window_attention,
)

PATCH_SIZE = 4
STAGE_1_DIM = 96
STAGE_1_HEADS = 3


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_S_L1_SMALL_SIZE}], indirect=True)
# The stage-1 maps of 512x256 and 256x512 images: the window padding of the height and the width differ.
@pytest.mark.parametrize("height, width", [(128, 64), (64, 128)], ids=["128x64", "64x128"])
@pytest.mark.parametrize("block, shift_size", [(0, [0, 0]), (1, [3, 3])], ids=["regular", "shifted"])
def test_nonsquare_window_attention(device, height, width, block, shift_size, reset_seeds, model_location_generator):
    hf_model = load_torch_model(model_location_generator=model_location_generator, depths=SWIN_S_DEPTHS)
    layer = hf_model.swin.encoder.layers[0].blocks[block]

    torch_input_tensor = torch.randn(1, height, width, STAGE_1_DIM)
    torch_output = shifted_window_attention(layer, torch_input_tensor)

    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: layer.attention,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )
    image_shape = [1, 3, PATCH_SIZE * height, PATCH_SIZE * width]
    attn_mask = preprocess_attn_mask(image_shape, [PATCH_SIZE, PATCH_SIZE], [7, 7], [3, 3], device)[0]

    memory_config = activation_memory_config(device, height * width, STAGE_1_DIM)
    ttnn_model = TtShiftedWindowAttention(
        parameters,
        device,
        STAGE_1_DIM,
        [7, 7],
        shift_size,
        STAGE_1_HEADS,
        attn_mask=attn_mask,
        memory_config=memory_config,
    )
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn.to_torch(ttnn_model(input_tensor))
    assert_with_pcc(torch_output, tt_output, 0.99)
