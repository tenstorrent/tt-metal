# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerLayer
from ttnn.model_preprocessing import ParameterDict, ParameterList, preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_attention import (
    create_custom_mesh_preprocessor as create_custom_preprocessor_attention,
)
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_mix_ffn import (
    create_custom_mesh_preprocessor as create_custom_preprocessor_mix_ffn,
)
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    preprocess_layernorm_parameter,
    uses_dram_plan,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_layer import TtSegformerLayer
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        if isinstance(model, SegformerLayer):
            parameters["layer_norm_1"] = {}
            parameters["layer_norm_1"]["weight"] = preprocess_layernorm_parameter(
                model.layernorm_before.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["layer_norm_1"]["bias"] = preprocess_layernorm_parameter(
                model.layernorm_before.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )

            attention_preprocess = create_custom_preprocessor_attention(mesh_mapper)
            parameters["attention"] = {}
            parameters["attention"] = attention_preprocess(model.attention, None, None, None)

            mix_ffn_preprocess = create_custom_preprocessor_mix_ffn(mesh_mapper)
            parameters["mlp"] = {}
            parameters["mlp"] = mix_ffn_preprocess(model.mlp, None, None, None)

            parameters["layer_norm_2"] = {}
            parameters["layer_norm_2"]["weight"] = preprocess_layernorm_parameter(
                model.layernorm_after.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["layer_norm_2"]["bias"] = preprocess_layernorm_parameter(
                model.layernorm_after.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
        return parameters

    return custom_mesh_preprocessor


def move_to_device(object, device):
    if isinstance(object, ParameterDict):
        for name, value in list(object.items()):
            if name in ["sr", "proj", "dwconv"]:
                continue
            object[name] = move_to_device(value, device)
        return object
    elif isinstance(object, ParameterList):
        for index, element in enumerate(object):
            object[index] = move_to_device(element, device)
        return object
    elif isinstance(object, ttnn.Tensor):
        return ttnn.to_device(object, device)
    else:
        return object


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_layer(device, stage, block, model_location_generator):
    # Block `block` of stage `stage` of the SEGFORMER_VARIANT model; its shapes come from the model's config.
    torch_model = load_torch_model(
        module="semantic_sub", model_location_generator=model_location_generator, full_depth=True
    )
    config = torch_model.config
    dram_plan = uses_dram_plan(device, config)
    batch_size = 1
    hidden_size = config.hidden_sizes[stage]
    num_attention_heads = config.num_attention_heads[stage]
    sequence_reduction_ratio = config.sr_ratios[stage]
    mlp_ratio = config.mlp_ratios[stage]
    height = width = stage_side(config, stage)
    seq_len = height * width
    torch_input_tensor = torch.randn(batch_size, 1, seq_len, hidden_size)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=activation_memory_config(dram_plan),
        layout=ttnn.TILE_LAYOUT,
    )

    reference_model = torch_model.segformer.stages[stage].blocks[block]

    torch_input_tensor = torch.reshape(torch_input_tensor, (batch_size, seq_len, hidden_size))
    torch_output = reference_model(torch_input_tensor, height=height, width=width)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=None,
    )

    parameters = move_to_device(parameters, device)

    ttnn_model = TtSegformerLayer(
        hidden_size, num_attention_heads, sequence_reduction_ratio, parameters, mlp_ratio, dram_plan=dram_plan
    )

    ttnn_output = ttnn_model(
        device,
        ttnn_input_tensor,
        height,
        width,
        parameters=parameters,
    )
    ttnn_final_output = ttnn.to_torch(ttnn_output[0])
    if len(ttnn_final_output.shape) == 4:
        ttnn_final_output = ttnn_final_output[0]

    assert_with_pcc(torch_output, ttnn_final_output, pcc=0.99)
