# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from transformers.models.swin.modeling_swin import SwinAttention, window_partition, window_reverse

import ttnn
from models.experimental.swin_v1.tt.tt_shifted_window_attention import TtShiftedWindowAttention
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from ttnn.model_preprocessing import preprocess_model_parameters
from models.experimental.swin_v1.common import load_torch_model, SWIN_L1_SMALL_SIZE
from models.experimental.swin_v1.tt.common import (
    model_memory_config,
    preprocess_attn_mask,
    preprocess_linear_bias,
    preprocess_linear_weight,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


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
    # As SwinLayer.forward does: no shift when one window covers the map (the last stage at 224x224).
    layer.set_shift_and_window_size((height, width))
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


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("resolution", [(224, 224)], ids=["224x224"])
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1], ids=["regular", "shifted"])
def test_shifted_window_attention(device, batch_size, resolution, stage, block, reset_seeds, model_location_generator):
    # The attention of a block of the SWIN_VARIANT model at the given stage; odd blocks shift their windows.
    hf_model = load_torch_model(model_location_generator=model_location_generator, full_depth=True)
    config = hf_model.config
    layer = hf_model.swin.encoder.layers[stage].blocks[block]
    torch_model = layer.attention
    dim = config.embed_dim * 2**stage
    num_heads = config.num_heads[stage]
    window_size = [config.window_size, config.window_size]
    shift_size = [0, 0] if block % 2 == 0 else [w // 2 for w in window_size]
    patch_size = [config.patch_size, config.patch_size]
    height = resolution[0] // patch_size[0] // 2**stage
    width = resolution[1] // patch_size[1] // 2**stage

    attn_mask = preprocess_attn_mask(
        [1, 3, *resolution], patch_size, window_size, [w // 2 for w in window_size], device
    )[stage]

    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    torch_input_tensor = torch.randn(batch_size, height, width, dim)
    torch_output = shifted_window_attention(layer, torch_input_tensor)

    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    # Activations in L1 or DRAM, as the whole model places them at this resolution.
    memory_config = model_memory_config(device, config, resolution)
    ttnn_model = TtShiftedWindowAttention(
        parameters, device, dim, window_size, shift_size, num_heads, attn_mask=attn_mask, memory_config=memory_config
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn_model(input_tensor)

    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.99)
