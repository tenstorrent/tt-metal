# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerOverlapPatchEmbeddings
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import input_size, load_torch_model, stage_side
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    preprocess_layernorm_parameter,
    uses_dram_plan,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_overlap_patch_embeddings import (
    TtSegformerOverlapPatchEmbeddings,
)
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        if isinstance(model, SegformerOverlapPatchEmbeddings):
            parameters["proj"] = {}

            parameters["proj"]["weight"] = ttnn.from_torch(
                model.proj.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )
            parameters["proj"]["bias"] = ttnn.from_torch(
                torch.reshape(model.proj.bias, (1, 1, 1, -1)), dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
            )

            parameters["layer_norm"] = {}
            parameters["layer_norm"]["weight"] = preprocess_layernorm_parameter(
                model.layer_norm.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
            parameters["layer_norm"]["bias"] = preprocess_layernorm_parameter(
                model.layer_norm.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
            )
        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_overlap_patch_embeddings(stage, device, model_location_generator):
    # The patch embedding of stage `stage` of the SEGFORMER_VARIANT model, which takes the image or the previous
    # stage's map.
    torch_model = load_torch_model(module="semantic_sub", model_location_generator=model_location_generator)
    config = torch_model.config
    dram_plan = uses_dram_plan(device, config)
    batch_size = 1
    patch_size = config.patch_sizes[stage]
    stride = config.strides[stage]
    num_channels = config.num_channels if stage == 0 else config.hidden_sizes[stage - 1]
    height = width = input_size() if stage == 0 else stage_side(config, stage - 1)
    torch_input_tensor = torch.randn(batch_size, num_channels, height, width)

    reference_model = torch_model.segformer.stages[stage].patch_embeddings

    torch_output = reference_model(torch_input_tensor)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=None,
    )

    parameters.layer_norm.weight = ttnn.to_device(parameters.layer_norm.weight, device=device)
    parameters.layer_norm.bias = ttnn.to_device(parameters.layer_norm.bias, device=device)

    ttnn_model = TtSegformerOverlapPatchEmbeddings(
        parameters,
        patch_size=patch_size,
        stride=stride,
        dram_plan=dram_plan,
    )

    torch_input_tensor = torch.permute(torch_input_tensor, (0, 2, 3, 1))
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    CONV2D_MIN_CHANNEL_SIZE = 8
    # adjust padding if necessary
    if num_channels < CONV2D_MIN_CHANNEL_SIZE:
        ttnn_input_tensor = ttnn.pad(
            ttnn_input_tensor, [batch_size, height, width, CONV2D_MIN_CHANNEL_SIZE], [0, 0, 0, 0], 0
        )
    elif num_channels > CONV2D_MIN_CHANNEL_SIZE and num_channels % 32 != 0:
        ttnn_input_tensor = ttnn.pad(
            ttnn_input_tensor, [batch_size, height, width, (num_channels + 31) // 32 * 32], [0, 0, 0, 0], 0
        )

    ttnn_input_tensor = ttnn.to_device(
        ttnn_input_tensor, device=device, memory_config=activation_memory_config(dram_plan)
    )

    ttnn_output, height, width = ttnn_model(
        device,
        ttnn_input_tensor,
        parameters=parameters,
    )
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output[0], ttnn_output[0], pcc=0.99)
