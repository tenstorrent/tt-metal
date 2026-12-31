# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerDepthWiseConv
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tt.common import activation_memory_config, uses_dram_plan
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_dwconv import TtSegformerDWConv
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        if isinstance(model, SegformerDepthWiseConv):
            parameters["dwconv"] = {}
            parameters["dwconv"]["weight"] = ttnn.from_torch(
                model.dwconv.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )
            parameters["dwconv"]["bias"] = ttnn.from_torch(
                torch.reshape(model.dwconv.bias, (1, 1, 1, -1)), dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )

        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_segformer_dw_conv(device, stage, block, model_location_generator):
    # Block `block` of stage `stage` of the SEGFORMER_VARIANT model; its shapes come from the model's config.
    torch_model = load_torch_model(
        module="semantic_sub", model_location_generator=model_location_generator, full_depth=True
    )
    config = torch_model.config
    dram_plan = uses_dram_plan(device, config)
    batch_size = 1
    dim = config.hidden_sizes[stage] * config.mlp_ratios[stage]
    height = width = stage_side(config, stage)
    seq_len = height * width
    torch_input_tensor = torch.randn(batch_size, seq_len, dim)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat8_b,
        memory_config=activation_memory_config(dram_plan),
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    reference_model = torch_model.segformer.stages[stage].blocks[block].mlp.dwconv

    torch_output = reference_model(torch_input_tensor, height, width)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=None,
    )

    ttnn_model = TtSegformerDWConv(parameters, dim, dram_plan=dram_plan, activation=None)

    ttnn_output = ttnn_model(
        device,
        ttnn_input_tensor,
        height,
        width,
    )
    ttnn_output = ttnn.from_device(ttnn_output[0])
    ttnn_output = ttnn.to_torch(ttnn_output)[0]

    assert_with_pcc(torch_output, ttnn_output, pcc=0.99)
