# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from transformers.models.swin.modeling_swin import SwinAttention, window_partition, window_reverse

import ttnn
from models.experimental.swin_s.tt.tt_shifted_window_attention import TtShiftedWindowAttention
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from ttnn.model_preprocessing import preprocess_model_parameters
from models.experimental.swin_s.common import load_torch_model, SWIN_S_DEPTHS, SWIN_S_L1_SMALL_SIZE
from models.experimental.swin_s.tt.common import (
    activation_memory_config,
    preprocess_linear_bias,
    preprocess_linear_weight,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


def preprocess_attn_mask(input_shape, patch_size, window_size, shift_size, device):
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
        attn_mask = ttnn.from_torch(attn_mask, device=device, layout=ttnn.TILE_LAYOUT)
        attention_h = attention_h // 2
        attention_w = attention_w // 2

        attn_mask_tuple += (attn_mask,)

    return attn_mask_tuple


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name):
        return custom_preprocessor(model, name, mesh_mapper)

    return custom_mesh_preprocessor


def custom_preprocessor(torch_model, name, mesh_mapper=None):
    parameters = {}
    if isinstance(torch_model, SwinAttention):
        # The TT attention runs one qkv matmul: the query, key and value projections stacked in that order.
        qkv_weight = torch.cat([torch_model.q_proj.weight, torch_model.k_proj.weight, torch_model.v_proj.weight])
        qkv_bias = torch.cat([torch_model.q_proj.bias, torch_model.k_proj.bias, torch_model.v_proj.bias])
        parameters["qkv"] = {}
        parameters["proj"] = {}
        parameters["qkv"]["weight"] = preprocess_linear_weight(qkv_weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper)
        parameters["qkv"]["bias"] = preprocess_linear_bias(qkv_bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper)
        parameters["relative_position_bias"] = ttnn.from_torch(
            torch_model.relative_position_bias(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mesh_mapper,
        )
        parameters["proj"]["weight"] = preprocess_linear_weight(
            torch_model.o_proj.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["proj"]["bias"] = preprocess_linear_bias(
            torch_model.o_proj.bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )

    return parameters


def shifted_window_attention(layer, input_tensor):
    """The attention part of a Hugging Face SwinLayer on (B, H, W, C) input, as SwinLayer.forward runs it: pad to
    whole windows, shift, attend within each window, then undo the shift and the padding."""
    _, height, width, channels = input_tensor.shape
    window_size = layer.window_size
    hidden_states, _ = layer.maybe_pad(input_tensor, height, width)
    _, height_pad, width_pad, _ = hidden_states.shape
    windows = window_partition(layer.cyclic_shift(hidden_states), window_size)
    windows = windows.view(-1, window_size * window_size, channels)
    attn_mask = layer.get_attn_mask(height_pad, width_pad, dtype=hidden_states.dtype, device=hidden_states.device)
    attention_output, _ = layer.attention(windows, attn_mask)
    attention_windows = attention_output.view(-1, window_size, window_size, channels)
    hidden_states = layer.cyclic_shift(
        window_reverse(attention_windows, window_size, height_pad, width_pad), reverse=True
    )
    return hidden_states[:, :height, :width, :]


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
        (384, [7, 7], [3, 3], 12, 32, 2, 1),
        (768, [7, 7], [0, 0], 24, 16, 3, 0),
        (768, [7, 7], [3, 3], 24, 16, 3, 1),
    ],
)
def test_shifted_window_attention(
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
    # Odd blocks shift their windows, as the shift_size of each case says.
    hf_model = load_torch_model(model_location_generator=model_location_generator, depths=SWIN_S_DEPTHS)
    layer = hf_model.swin.encoder.layers[stage].blocks[block]
    torch_model = layer.attention

    attn_mask_tuple = preprocess_attn_mask([1, 3, 512, 512], [4, 4], [7, 7], [3, 3], device)

    if seq_len == 128:
        attn_mask = attn_mask_tuple[0]
    elif seq_len == 64:
        attn_mask = attn_mask_tuple[1]
    elif seq_len == 32:
        attn_mask = attn_mask_tuple[2]
    elif seq_len == 16:
        attn_mask = attn_mask_tuple[3]

    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    torch_input_tensor = torch.randn(batch_size, seq_len, seq_len, dim)
    torch_output = shifted_window_attention(layer, torch_input_tensor)

    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    # Activations in L1, or in DRAM when the grid's L1 cannot hold them.
    memory_config = activation_memory_config(device, batch_size * seq_len * seq_len, dim)
    ttnn_model = TtShiftedWindowAttention(
        parameters, device, dim, window_size, shift_size, num_heads, attn_mask=attn_mask, memory_config=memory_config
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn_model(input_tensor)

    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.99)
