# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    preprocess_linear_bias,
    preprocess_linear_weight,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_selfoutput import TtSegformerSelfOutput
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        # The output projection of an attention, its o_proj.
        if isinstance(model, nn.Linear):
            parameters["dense"] = {}
            parameters["dense"]["weight"] = preprocess_linear_weight(
                model.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["dense"]["bias"] = preprocess_linear_bias(
                model.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize(
    "batch_size, seq_len, hidden_size, block_i, self_output_i",
    [
        (1, 16384, 32, 0, 0),
        (1, 16384, 32, 0, 1),
        (1, 4096, 64, 1, 0),
        (1, 4096, 64, 1, 1),
        (1, 1024, 160, 2, 0),
        (1, 1024, 160, 2, 1),
        (1, 256, 256, 3, 0),
        (1, 256, 256, 3, 1),
    ],
)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_selfoutput(
    device, block_i, self_output_i, batch_size, seq_len, hidden_size, model_location_generator
):
    torch_input_tensor = torch.randn(batch_size, seq_len, hidden_size)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat8_b,
        memory_config=activation_memory_config(device),
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    torch_model = load_torch_model(
        module="semantic_sub", model_location_generator=model_location_generator, full_depth=True
    )
    reference_model = torch_model.segformer.stages[block_i].blocks[self_output_i].attention.o_proj

    torch_output = reference_model(torch_input_tensor)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )
    ttnn_model = TtSegformerSelfOutput()

    ttnn_output = ttnn_model(device, ttnn_input_tensor, parameters=parameters)
    ttnn_output = ttnn.from_device(ttnn_output)
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, pcc=0.99)
