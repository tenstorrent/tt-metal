# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.segformer.modeling_segformer import SegformerModel
from ttnn.model_preprocessing import ParameterDict, ParameterList, preprocess_model_parameters

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.vision.segmentation.segformer.common import input_size, load_torch_model
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_layer import (
    create_custom_mesh_preprocessor as create_customer_preprocessor_layer,
)
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_overlap_path_embeddings import (
    create_custom_mesh_preprocessor as create_customer_preprocessor_overlap_path,
)
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_memory_config,
    preprocess_layernorm_parameter,
    uses_dram_plan,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_encoder import TtSegformerEncoder
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper)

    def custom_preprocessor(model, name, mesh_mapper=None):
        parameters = {}
        # The encoder is the stages of the Hugging Face SegformerModel.
        if isinstance(model, SegformerModel):
            parameters["patch_embeddings"] = {}
            for i, stage in enumerate(model.stages):
                parameters["patch_embeddings"][i] = {}
                overlap_path_embedding_preprocess = create_customer_preprocessor_overlap_path(mesh_mapper)
                parameters["patch_embeddings"][i] = overlap_path_embedding_preprocess(
                    stage.patch_embeddings, None, None, None
                )

            # block starts
            parameters["block"] = {}
            for i, stage in enumerate(model.stages):
                parameters["block"][i] = {}
                for j in range(len(stage.blocks)):
                    parameters["block"][i][j] = {}
                    layer_preprocess = create_customer_preprocessor_layer(mesh_mapper)
                    parameters["block"][i][j] = layer_preprocess(stage.blocks[j], None, None, None)

            parameters["layer_norm"] = {}
            for i, stage in enumerate(model.stages):
                parameters["layer_norm"][i] = {}
                parameters["layer_norm"][i]["weight"] = preprocess_layernorm_parameter(
                    stage.layer_norm.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
                )
                parameters["layer_norm"][i]["bias"] = preprocess_layernorm_parameter(
                    stage.layer_norm.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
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


@pytest.mark.parametrize(
    "batch_size, num_channels, height, width",
    [
        (1, 3, input_size(), input_size()),
    ],
)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_encoder(batch_size, num_channels, height, width, device, model_location_generator):
    torch_input_tensor = torch.randn(batch_size, num_channels, height, width)

    torch_model = load_torch_model(module="semantic_sub", model_location_generator=model_location_generator)
    reference_model = torch_model.segformer
    config = reference_model.config
    dram_plan = uses_dram_plan(device, config)

    torch_output = reference_model(torch_input_tensor)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=None,
    )
    parameters = move_to_device(parameters, device)

    ttnn_model = TtSegformerEncoder(config, parameters, dram_plan=dram_plan)

    sharded_input_enabled = 0

    if not sharded_input_enabled:
        torch_input_tensor_permuted = torch.permute(torch_input_tensor, (0, 2, 3, 1))
        ttnn_input_tensor = ttnn.from_torch(
            torch_input_tensor_permuted,
            dtype=ttnn.bfloat16,
            memory_config=activation_memory_config(dram_plan),
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
    else:
        torch_input_tensor = torch.permute(torch_input_tensor, (0, 2, 3, 1))
        N, H, W, C = torch_input_tensor.shape
        shard_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(7, 7),
                ),
            }
        )
        n_cores = 64
        shard_spec = ttnn.ShardSpec(shard_grid, [N * H * W // n_cores, C], ttnn.ShardOrientation.ROW_MAJOR)
        input_mem_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )
        ttnn_input_tensor = ttnn.from_torch(
            torch_input_tensor,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=input_mem_config,
        )

    ttnn_output = ttnn_model(device, ttnn_input_tensor, parameters=parameters)

    ttnn_final_output = ttnn.to_torch(ttnn_output.last_hidden_state)
    torch_final_output = torch.permute(torch_output.last_hidden_state, (0, 2, 3, 1))

    assert_with_pcc(torch_final_output, ttnn_final_output, pcc=0.920)
