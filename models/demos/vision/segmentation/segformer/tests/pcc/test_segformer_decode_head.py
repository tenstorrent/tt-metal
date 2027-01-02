# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerDecodeHead
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_mlp import (
    create_custom_mesh_preprocessor as create_custom_preprocessor_mlp,
)
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    fold_batch_norm2d_into_conv2d,
    uses_dram_plan,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_decode_head import TtSegformerDecodeHead
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        if isinstance(model, SegformerDecodeHead):
            parameters["linear_c"] = {}
            for i in range(len(model.linear_projections)):
                parameters["linear_c"][i] = {}
                mlp_preprocess = create_custom_preprocessor_mlp(mesh_mapper=mesh_mapper)
                parameters["linear_c"][i] = mlp_preprocess(model.linear_projections[i], None, None, None)

            conv_weight, conv_bias = fold_batch_norm2d_into_conv2d(model.linear_fuse, model.batch_norm)

            parameters["linear_fuse"] = {}
            parameters["linear_fuse"]["weight"] = ttnn.from_torch(
                conv_weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )
            parameters["linear_fuse"]["bias"] = ttnn.from_torch(
                torch.reshape(conv_bias, (1, 1, 1, -1)), dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )

            parameters["classifier"] = {}
            parameters["classifier"]["weight"] = ttnn.from_torch(
                model.classifier.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )
            parameters["classifier"]["bias"] = ttnn.from_torch(
                torch.reshape(model.classifier.bias, (1, 1, 1, -1)), dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )

        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_decode_head(device, model_location_generator):
    # The decode head of the SEGFORMER_VARIANT model, on one random map per encoder stage.
    batch_size = 1
    torch_model = load_torch_model(module="semantic_sub", model_location_generator=model_location_generator)
    reference_model = torch_model.decode_head
    config = torch_model.config
    dram_plan = uses_dram_plan(device, config)

    torch_input_tensor = []
    ttnn_input_tensor = []
    for stage, channels in enumerate(config.hidden_sizes):
        side = stage_side(config, stage)
        torch_map = torch.randn(batch_size, channels, side, side)
        torch_input_tensor.append(torch_map)
        tokens = torch.permute(torch.reshape(torch_map, (batch_size, channels, side * side)), (0, 2, 1))
        ttnn_input_tensor.append(
            ttnn.from_torch(
                tokens,
                dtype=ttnn.bfloat8_b,
                memory_config=activation_memory_config(dram_plan),
                device=device,
                layout=ttnn.TILE_LAYOUT,
            )
        )
    torch_input_tensor = tuple(torch_input_tensor)
    ttnn_input_tensor = tuple(ttnn_input_tensor)

    torch_output = reference_model(torch_input_tensor)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=None,
    )

    for i in range(4):
        parameters["linear_c"][i]["proj"]["weight"] = ttnn.to_device(
            parameters["linear_c"][i]["proj"]["weight"], device=device
        )
        parameters["linear_c"][i]["proj"]["bias"] = ttnn.to_device(
            parameters["linear_c"][i]["proj"]["bias"], device=device
        )

    ttnn_model = TtSegformerDecodeHead(config, parameters, dram_plan=dram_plan)
    ttnn_output = ttnn_model(device, ttnn_input_tensor, parameters)
    ttnn.deallocate(ttnn_input_tensor[0])

    ttnn_output = ttnn.to_torch(ttnn_output)
    ttnn_output = torch.permute(ttnn_output, (0, 3, 1, 2))
    h = w = int(math.sqrt(ttnn_output.shape[-1]))
    ttnn_output = torch.reshape(ttnn_output, (ttnn_output.shape[0], ttnn_output.shape[1], h, w))

    assert_with_pcc(torch_output, ttnn_output, pcc=0.99)
