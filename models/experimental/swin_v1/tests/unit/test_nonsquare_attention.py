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
from models.experimental.swin_v1.common import load_torch_model, SWIN_L1_SMALL_SIZE
from models.experimental.swin_v1.tt.common import activation_memory_config, preprocess_attn_mask
from models.experimental.swin_v1.tt.tt_shifted_window_attention import TtShiftedWindowAttention
from models.experimental.swin_v1.tests.pcc.test_ttnn_shifted_window_attention import (
    create_custom_mesh_preprocessor,
    shifted_window_attention,
)


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_L1_SMALL_SIZE}], indirect=True)
# Non-square images, whose stage-1 maps get different window padding in height and width.
@pytest.mark.parametrize("resolution", [(512, 256), (256, 512)], ids=["512x256", "256x512"])
@pytest.mark.parametrize("block", [0, 1], ids=["regular", "shifted"])
def test_nonsquare_window_attention(device, resolution, block, reset_seeds, model_location_generator):
    # The stage-1 attention of a block of the SWIN_VARIANT model; odd blocks shift their windows.
    hf_model = load_torch_model(model_location_generator=model_location_generator, full_depth=True)
    config = hf_model.config
    layer = hf_model.swin.encoder.layers[0].blocks[block]
    dim = config.embed_dim
    window_size = [config.window_size, config.window_size]
    shift_size = [0, 0] if block % 2 == 0 else [w // 2 for w in window_size]
    patch_size = [config.patch_size, config.patch_size]
    height = resolution[0] // patch_size[0]
    width = resolution[1] // patch_size[1]

    torch_input_tensor = torch.randn(1, height, width, dim)
    torch_output = shifted_window_attention(layer, torch_input_tensor)

    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: layer.attention,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )
    attn_mask = preprocess_attn_mask(
        [1, 3, *resolution], patch_size, window_size, [w // 2 for w in window_size], device
    )[0]

    memory_config = activation_memory_config(device, height * width, dim)
    ttnn_model = TtShiftedWindowAttention(
        parameters,
        device,
        dim,
        window_size,
        shift_size,
        config.num_heads[0],
        attn_mask=attn_mask,
        memory_config=memory_config,
    )
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn.to_torch(ttnn_model(input_tensor))
    assert_with_pcc(torch_output, tt_output, 0.99)
