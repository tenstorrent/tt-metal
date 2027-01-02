# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerMixMLP
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_dwconv import (
    create_custom_mesh_preprocessor as create_custom_preprocessor_dwconv,
)
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    preprocess_linear_bias,
    preprocess_linear_weight,
    uses_dram_plan,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_mix_ffn import TtSegformerMixFFN
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        if isinstance(model, SegformerMixMLP):
            parameters["dense1"] = {}
            parameters["dense1"]["weight"] = preprocess_linear_weight(
                model.fc1.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["dense1"]["bias"] = preprocess_linear_bias(
                model.fc1.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

            parameters["dwconv"] = {}
            dwconv_preprocessor = create_custom_preprocessor_dwconv(mesh_mapper=mesh_mapper)
            parameters["dwconv"] = dwconv_preprocessor(model.dwconv, None, None, None)

            parameters["dense2"] = {}
            parameters["dense2"]["weight"] = preprocess_linear_weight(
                model.fc2.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["dense2"]["bias"] = preprocess_linear_bias(
                model.fc2.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_mix_ffn(device, stage, block, model_location_generator):
    # Block `block` of stage `stage` of the SEGFORMER_VARIANT model; its shapes come from the model's config.
    torch_model = load_torch_model(
        module="semantic_sub", model_location_generator=model_location_generator, full_depth=True
    )
    config = torch_model.config
    dram_plan = uses_dram_plan(device, config)
    batch_size = 1
    in_features = config.hidden_sizes[stage]
    hidden_features = in_features * config.mlp_ratios[stage]
    height = width = stage_side(config, stage)
    seq_len = height * width
    torch_input_tensor = torch.randn(batch_size, seq_len, in_features)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        memory_config=activation_memory_config(dram_plan),
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    reference_model = torch_model.segformer.stages[stage].blocks[block].mlp

    torch_output = reference_model(torch_input_tensor, height, width)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=None,
    )
    parameters["dense1"]["weight"] = ttnn.to_device(parameters["dense1"]["weight"], device=device)
    parameters["dense1"]["bias"] = ttnn.to_device(parameters["dense1"]["bias"], device=device)
    parameters["dense2"]["weight"] = ttnn.to_device(parameters["dense2"]["weight"], device=device)
    parameters["dense2"]["bias"] = ttnn.to_device(parameters["dense2"]["bias"], device=device)

    ttnn_model = TtSegformerMixFFN(parameters, hidden_features, dram_plan=dram_plan)

    ttnn_output = ttnn_model(device, ttnn_input_tensor, height=height, width=width, parameters=parameters)
    ttnn_output = ttnn.from_device(ttnn_output)
    ttnn_output = ttnn.to_torch(ttnn_output)[0]

    assert_with_pcc(torch_output, ttnn_output, pcc=0.99)
