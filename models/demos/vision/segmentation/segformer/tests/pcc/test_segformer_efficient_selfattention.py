# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch import nn
from transformers.models.segformer.modeling_segformer import SegformerAttention
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    preprocess_layernorm_parameter,
    preprocess_linear_bias,
    preprocess_linear_weight,
    uses_dram_plan,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_efficient_selfattention import (
    TtSegformerEfficientSelfAttention,
)
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        # The attention without its output projection, o_proj.
        if isinstance(model, SegformerAttention):
            parameters["query"] = {}
            parameters["query"]["weight"] = preprocess_linear_weight(
                model.q_proj.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["query"]["bias"] = preprocess_linear_bias(
                model.q_proj.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

            parameters["key"] = {}
            parameters["key"]["weight"] = preprocess_linear_weight(
                model.k_proj.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["key"]["bias"] = preprocess_linear_bias(
                model.k_proj.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

            parameters["value"] = {}
            parameters["value"]["weight"] = preprocess_linear_weight(
                model.v_proj.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["value"]["bias"] = preprocess_linear_bias(
                model.v_proj.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

            if model.sequence_reduction_ratio > 1:
                parameters["sr"] = {}

                parameters["sr"]["weight"] = ttnn.from_torch(
                    model.sequence_reduction.sequence_reduction.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
                )
                parameters["sr"]["bias"] = ttnn.from_torch(
                    torch.reshape(model.sequence_reduction.sequence_reduction.bias, (1, 1, 1, -1)),
                    dtype=ttnn.bfloat16,
                    mesh_mapper=mesh_mapper,
                )

                parameters["layer_norm"] = {}
                parameters["layer_norm"]["weight"] = preprocess_layernorm_parameter(
                    model.sequence_reduction.layer_norm.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
                )
                parameters["layer_norm"]["bias"] = preprocess_layernorm_parameter(
                    model.sequence_reduction.layer_norm.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
                )

        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_efficient_selfattention(device, stage, block, model_location_generator):
    # Block `block` of stage `stage` of the SEGFORMER_VARIANT model; its shapes come from the model's config.
    torch_model = load_torch_model(
        module="semantic_sub", model_location_generator=model_location_generator, full_depth=True
    )
    config = torch_model.config
    dram_plan = uses_dram_plan(device, config)
    batch_size = 1
    hidden_size = config.hidden_sizes[stage]
    num_attention_heads = config.num_attention_heads[stage]
    height = width = stage_side(config, stage)
    seq_len = height * width
    torch_input_tensor = torch.randn(batch_size, 1, seq_len, hidden_size)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat8_b,
        device=device,
        memory_config=activation_memory_config(dram_plan),
        layout=ttnn.TILE_LAYOUT,
    )

    reference_model = torch_model.segformer.stages[stage].blocks[block].attention
    # TtSegformerEfficientSelfAttention stops before the output projection.
    attention_without_output = copy.deepcopy(reference_model)
    attention_without_output.o_proj = nn.Identity()

    torch_input_tensor = torch.reshape(torch_input_tensor, (batch_size, seq_len, hidden_size))
    torch_output = attention_without_output(torch_input_tensor, height, width)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )
    if "sr" in parameters:
        parameters["sr"]["weight"] = ttnn.from_device(parameters["sr"]["weight"])
        parameters["sr"]["bias"] = ttnn.from_device(parameters["sr"]["bias"])

    ttnn_model = TtSegformerEfficientSelfAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        parameters=parameters,
        sequence_reduction_ratio=reference_model.sequence_reduction_ratio,
        dram_plan=dram_plan,
    )
    ttnn_output = ttnn_model(device, ttnn_input_tensor, height, width, parameters=parameters)
    ttnn_final_output = ttnn.to_torch(ttnn_output[0])
    if len(ttnn_final_output.shape) == 4:
        ttnn_final_output = ttnn_final_output[0]
    assert_with_pcc(torch_output[0], ttnn_final_output, pcc=0.977)
