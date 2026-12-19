# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from transformers.models.swin.modeling_swin import SwinLayer

import ttnn
from models.experimental.swin_s.tt.tt_swin_transformer_block import TtSwinTransformerBlock
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from ttnn.model_preprocessing import preprocess_model_parameters
from models.experimental.swin_s.tests.pcc.test_ttnn_shifted_window_attention import (
    create_custom_mesh_preprocessor as create_custom_mesh_preprocessor_shifted_window_attention,
)
from models.experimental.swin_s.tests.pcc.test_ttnn_mlp import (
    create_custom_mesh_preprocessor as create_custom_mesh_preprocessor_mlp,
)
from models.experimental.swin_s.common import load_torch_model, SWIN_S_DEPTHS, SWIN_S_L1_SMALL_SIZE
from models.experimental.swin_s.tt.common import (
    activation_memory_config,
    preprocess_layernorm_parameter,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


def preprocess_attn_mask(input_shape, patch_size, window_size, shift_size, device, weights_mesh_mapper=None):
    h, w = input_shape[2], input_shape[3]
    attention_h = ((h - (patch_size[0] - 1) - 1) // patch_size[0]) + 1
    attention_w = ((w - (patch_size[0] - 1) - 1) // patch_size[0]) + 1
    attn_mask_tuple = ()
    for i in range(4):
        pad_r = (window_size[1] - attention_w % window_size[1]) % window_size[1]
        pad_b = (window_size[0] - attention_h % window_size[0]) % window_size[0]
        pad_H = attention_h + pad_b
        pad_W = attention_w + pad_r
        num_windows = (pad_H // window_size[0]) * (pad_W // window_size[1])

        attn_mask = torch.zeros((pad_H, pad_W))
        h_slices = (
            (0, -window_size[0]),
            (-window_size[0], -shift_size[0]),
            (-shift_size[0], None),
        )
        w_slices = (
            (0, -window_size[1]),
            (-window_size[1], -shift_size[1]),
            (-shift_size[1], None),
        )
        count = 0
        for h in h_slices:
            for w in w_slices:
                attn_mask[h[0] : h[1], w[0] : w[1]] = count
                count += 1
        attn_mask = attn_mask.view(pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1])
        attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        attn_mask = attn_mask.unsqueeze(1).unsqueeze(0)
        attn_mask = ttnn.from_torch(attn_mask, device=device, layout=ttnn.TILE_LAYOUT, mesh_mapper=weights_mesh_mapper)
        attention_h = attention_h // 2
        attention_w = attention_w // 2

        attn_mask_tuple += (attn_mask,)

    return attn_mask_tuple


def custom_preprocessor(torch_model, name, mesh_mapper=None):
    parameters = {}
    if isinstance(torch_model, SwinLayer):
        parameters["norm1"] = {}
        parameters["norm1"]["weight"] = preprocess_layernorm_parameter(
            torch_model.layernorm_before.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["norm1"]["bias"] = preprocess_layernorm_parameter(
            torch_model.layernorm_before.bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["attn"] = {}
        shifted_window_attention_preprocessor = create_custom_mesh_preprocessor_shifted_window_attention(mesh_mapper)
        parameters["attn"] = shifted_window_attention_preprocessor(torch_model.attention, None)
        parameters["norm2"] = {}
        parameters["norm2"]["weight"] = preprocess_layernorm_parameter(
            torch_model.layernorm_after.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["norm2"]["bias"] = preprocess_layernorm_parameter(
            torch_model.layernorm_after.bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["mlp"] = {}
        mlp_preprocessor = create_custom_mesh_preprocessor_mlp(mesh_mapper)
        parameters["mlp"] = mlp_preprocessor(torch_model.mlp, None)

    return parameters


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name):
        return custom_preprocessor(model, name, mesh_mapper)

    return custom_mesh_preprocessor


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_S_L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize(
    "batch_size",
    [
        1,
    ],
)
@pytest.mark.parametrize(
    "dim,window_size,shift_size,num_heads,seq_len,stage,block",
    [
        (96, [7, 7], [0, 0], 3, 128, 0, 0),
        (96, [7, 7], [3, 3], 3, 128, 0, 1),
        (192, [7, 7], [0, 0], 6, 64, 1, 0),
        (192, [7, 7], [3, 3], 6, 64, 1, 1),
        (384, [7, 7], [0, 0], 12, 32, 2, 0),
        (384, [7, 7], [3, 3], 12, 32, 2, 1),  # Low pcc after precomputing attn_mask outside,  check it
        (768, [7, 7], [0, 0], 24, 16, 3, 0),
        (768, [7, 7], [3, 3], 24, 16, 3, 1),  # Low pcc after precomputing attn_mask outside, check it
    ],
)
def test_swin_transformer_block(
    device,
    batch_size,
    dim,
    window_size,
    shift_size,
    num_heads,
    seq_len,
    stage,
    block,
    reset_seeds,
    model_location_generator,
):
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    attn_mask_tuple = preprocess_attn_mask(
        [1, 3, 512, 512], [4, 4], [7, 7], [3, 3], device, weights_mesh_mapper=weights_mesh_mapper
    )

    if seq_len == 128:
        attn_mask = attn_mask_tuple[0]
    elif seq_len == 64:
        attn_mask = attn_mask_tuple[1]
    elif seq_len == 32:
        attn_mask = attn_mask_tuple[2]
    elif seq_len == 16:
        attn_mask = attn_mask_tuple[3]

    # The block of the Hugging Face model, which takes (B, H * W, C) tokens; odd blocks shift their windows.
    hf_model = load_torch_model(model_location_generator=model_location_generator, depths=SWIN_S_DEPTHS)
    torch_model = hf_model.swin.encoder.layers[stage].blocks[block]

    torch_input_tensor = torch.randn(batch_size, seq_len, seq_len, dim)
    torch_output, _ = torch_model(torch_input_tensor.flatten(1, 2), (seq_len, seq_len))
    torch_output = torch_output.reshape(batch_size, seq_len, seq_len, dim)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    # Activations in L1, or in DRAM when the grid's L1 cannot hold them.
    memory_config = activation_memory_config(device, batch_size * seq_len * seq_len, dim)
    ttnn_model = TtSwinTransformerBlock(
        device, parameters, dim, num_heads, window_size, shift_size, attn_mask=attn_mask, memory_config=memory_config
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn_model(input_tensor)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.99)
