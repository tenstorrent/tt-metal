# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from transformers.models.swin.modeling_swin import SwinPatchMerging

import ttnn
from ttnn.model_preprocessing import preprocess_model_parameters
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from models.experimental.swin_s.tt.tt_patchmerging import TtPatchMerging
from models.experimental.swin_s.common import load_torch_model, SWIN_S_DEPTHS, SWIN_S_L1_SMALL_SIZE
from models.experimental.swin_s.tt.common import (
    activation_memory_config,
    preprocess_layernorm_parameter,
    preprocess_linear_weight,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


def custom_preprocessor(torch_model, name, mesh_mapper=None):
    parameters = {}
    if isinstance(torch_model, SwinPatchMerging):
        parameters["reduction"] = {}
        parameters["reduction"]["weight"] = preprocess_linear_weight(
            torch_model.reduction.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["norm"] = {}
        parameters["norm"]["weight"] = preprocess_layernorm_parameter(
            torch_model.norm.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["norm"]["bias"] = preprocess_layernorm_parameter(
            torch_model.norm.bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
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
    "dim,seq_len,stage",
    [
        (96, 128, 0),
        (192, 64, 1),
        (384, 32, 2),
    ],
)
def test_patchmerging(device, batch_size, dim, seq_len, stage, reset_seeds, model_location_generator):
    # The patch merging at the end of the stage in the Hugging Face model, which takes (B, H * W, C) tokens.
    hf_model = load_torch_model(model_location_generator=model_location_generator, depths=SWIN_S_DEPTHS)
    torch_model = hf_model.swin.encoder.layers[stage].downsample

    torch_input_tensor = torch.randn(batch_size, seq_len, seq_len, dim)
    torch_output_tensor = torch_model(torch_input_tensor.flatten(1, 2), (seq_len, seq_len))
    torch_output_tensor = torch_output_tensor.reshape(batch_size, seq_len // 2, seq_len // 2, 2 * dim)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    # Activations in L1, or in DRAM when the grid's L1 cannot hold them.
    memory_config = activation_memory_config(device, batch_size * seq_len * seq_len, dim)
    ttnn_model = TtPatchMerging(device, parameters, dim, memory_config=memory_config)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config
    )

    output_tensor = ttnn_model(input_tensor)

    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor, pcc=0.99)
