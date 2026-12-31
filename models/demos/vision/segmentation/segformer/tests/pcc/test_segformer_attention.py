# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerAttention
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_efficient_selfattention import (
    create_custom_mesh_preprocessor as create_customer_preprocessor_selfattention,
)
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_selfoutput import (
    create_custom_mesh_preprocessor as create_customer_preprocessor_selfoutput,
)
from models.demos.vision.segmentation.segformer.tt.common import activation_memory_config, uses_dram_plan
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_attention import TtSegformerAttention
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper):
        parameters = {}
        if isinstance(model, SegformerAttention):
            parameters["self"] = {}
            self_attention_prepocessor = create_customer_preprocessor_selfattention(mesh_mapper)
            parameters["self"] = self_attention_prepocessor(model, None, None, None)

            parameters["output"] = {}
            self_output_prepocessor = create_customer_preprocessor_selfoutput(mesh_mapper)
            parameters["output"] = self_output_prepocessor(model.o_proj, None, None, None)

        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_attention(device, stage, block, model_location_generator):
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
    height = width = stage_side(config, stage)
    seq_len = height * width
    torch_input_tensor = torch.randn(batch_size, 1, seq_len, hidden_size)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        memory_config=activation_memory_config(dram_plan),
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    reference_model = torch_model.segformer.stages[stage].blocks[block].attention

    torch_input_tensor = torch.reshape(torch_input_tensor, (batch_size, seq_len, hidden_size))
    output = reference_model(torch_input_tensor, height, width)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )
    if "sr" in parameters["self"]:
        parameters["self"]["sr"]["weight"] = ttnn.from_device(parameters["self"]["sr"]["weight"])
        parameters["self"]["sr"]["bias"] = ttnn.from_device(parameters["self"]["sr"]["bias"])

    ttnn_model = TtSegformerAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        parameters=parameters,
        sequence_reduction_ratio=sequence_reduction_ratio,
        dram_plan=dram_plan,
    )

    ttnn_output = ttnn_model(device, ttnn_input_tensor, height, width, parameters=parameters)
    ttnn_final_output = ttnn.to_torch(ttnn_output[0])
    if len(ttnn_final_output.shape) == 4:
        ttnn_final_output = ttnn_final_output[0]

    assert_with_pcc(output[0], ttnn_final_output, pcc=0.977)
