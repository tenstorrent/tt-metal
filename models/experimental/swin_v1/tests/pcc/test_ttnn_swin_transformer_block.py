# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from transformers.models.swin.modeling_swin import SwinLayer

import ttnn
from models.experimental.swin_v1.tt.tt_swin_transformer_block import TtSwinTransformerBlock
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from ttnn.model_preprocessing import preprocess_model_parameters
from models.experimental.swin_v1.tests.pcc.test_ttnn_shifted_window_attention import (
    create_custom_mesh_preprocessor as create_custom_mesh_preprocessor_shifted_window_attention,
)
from models.experimental.swin_v1.tests.pcc.test_ttnn_mlp import (
    create_custom_mesh_preprocessor as create_custom_mesh_preprocessor_mlp,
)
from models.experimental.swin_v1.common import load_torch_model, SWIN_L1_SMALL_SIZE
from models.experimental.swin_v1.tt.common import (
    model_memory_config,
    preprocess_attn_mask,
    preprocess_layernorm_parameter,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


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


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("resolution", [(224, 224)], ids=["224x224"])
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1], ids=["regular", "shifted"])
def test_swin_transformer_block(device, batch_size, resolution, stage, block, reset_seeds, model_location_generator):
    # A block of the SWIN_VARIANT model at the given stage, which takes (B, H * W, C) tokens; odd blocks shift
    # their windows.
    hf_model = load_torch_model(model_location_generator=model_location_generator, full_depth=True)
    config = hf_model.config
    torch_model = hf_model.swin.encoder.layers[stage].blocks[block]
    dim = config.embed_dim * 2**stage
    num_heads = config.num_heads[stage]
    window_size = [config.window_size, config.window_size]
    shift_size = [0, 0] if block % 2 == 0 else [w // 2 for w in window_size]
    patch_size = [config.patch_size, config.patch_size]
    height = resolution[0] // patch_size[0] // 2**stage
    width = resolution[1] // patch_size[1] // 2**stage

    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    attn_mask = preprocess_attn_mask(
        [1, 3, *resolution],
        patch_size,
        window_size,
        [w // 2 for w in window_size],
        device,
        weights_mesh_mapper=weights_mesh_mapper,
    )[stage]

    torch_input_tensor = torch.randn(batch_size, height, width, dim)
    torch_output, _ = torch_model(torch_input_tensor.flatten(1, 2), (height, width))
    torch_output = torch_output.reshape(batch_size, height, width, dim)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    # Activations in L1 or DRAM, as the whole model places them at this resolution.
    memory_config = model_memory_config(device, config, resolution)
    ttnn_model = TtSwinTransformerBlock(
        device,
        parameters,
        dim,
        num_heads,
        window_size,
        shift_size,
        mlp_ratio=config.mlp_ratio,
        attn_mask=attn_mask,
        memory_config=memory_config,
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn_model(input_tensor)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.99)
