# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.swin.modeling_swin import SwinMLP

import ttnn
from ttnn.model_preprocessing import preprocess_model_parameters
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from models.experimental.swin_v1.tt.tt_mlp import TtMLP
from models.experimental.swin_v1.common import load_torch_model, SWIN_L1_SMALL_SIZE
from models.experimental.swin_v1.tt.common import (
    model_memory_config,
    preprocess_linear_bias,
    preprocess_linear_weight,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


def custom_preprocessor(torch_model, name, mesh_mapper=None):
    parameters = {}
    if isinstance(torch_model, SwinMLP):
        for linear_name in ("fc1", "fc2"):
            linear = getattr(torch_model, linear_name)
            parameters[linear_name] = {
                "weight": preprocess_linear_weight(linear.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper),
                "bias": preprocess_linear_bias(linear.bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper),
            }
    return parameters


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name):
        return custom_preprocessor(model, name, mesh_mapper)

    return custom_mesh_preprocessor


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("resolution", [(224, 224)], ids=["224x224"])
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_mlp(device, batch_size, resolution, stage, reset_seeds, model_location_generator):
    # The MLP of the stage's first block in the SWIN_VARIANT model.
    hf_model = load_torch_model(model_location_generator=model_location_generator, full_depth=True)
    config = hf_model.config
    torch_model = hf_model.swin.encoder.layers[stage].blocks[0].mlp
    in_channels = config.embed_dim * 2**stage
    hidden_channels = [int(in_channels * config.mlp_ratio), in_channels]
    height = resolution[0] // config.patch_size // 2**stage
    width = resolution[1] // config.patch_size // 2**stage

    torch_input_tensor = torch.randn(batch_size, height, width, in_channels)
    torch_output_tensor = torch_model(torch_input_tensor)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    # Activations in L1 or DRAM, as the whole model places them at this resolution.
    memory_config = model_memory_config(device, config, resolution)
    ttnn_model = TtMLP(hidden_channels, device, parameters, activation_layer="gelu", memory_config=memory_config)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config
    )

    output_tensor = ttnn_model(input_tensor)

    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor, pcc=0.99)
