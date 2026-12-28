# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
from loguru import logger
from transformers import SwinForImageClassification

import ttnn
from ttnn.model_preprocessing import preprocess_model_parameters
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from models.experimental.swin_v1.tt.tt_swin_transformer import TtSwinTransformer
from models.experimental.swin_v1.tests.pcc.test_ttnn_swin_transformer_block import (
    create_custom_mesh_preprocessor as create_custom_mesh_preprocessor_transformer_block,
)
from models.experimental.swin_v1.tests.pcc.test_ttnn_patchmerging import (
    create_custom_mesh_preprocessor as create_custom_mesh_preprocessor_patch_merging,
)
from models.experimental.swin_v1.common import load_torch_model, model_args, SWIN_L1_SMALL_SIZE
from models.experimental.swin_v1.tt.common import (
    input_memory_config,
    preprocess_attn_mask,
    preprocess_layernorm_parameter,
    preprocess_linear_bias,
    preprocess_linear_weight,
)
from models.demos.utils.common_demo_utils import get_mesh_mappers


def custom_preprocessor(torch_model, name, mesh_mapper=None):
    """TT parameters of the Hugging Face classifier, laid out as the TT model reads them: features[0] the patch
    embedding (conv 0, layer norm 2), features[1, 3, 5, 7] the blocks of each stage, features[2, 4, 6] the patch
    mergings between them, then the final norm and the classifier head."""
    parameters = {}
    if isinstance(torch_model, SwinForImageClassification):
        embeddings = torch_model.swin.embeddings
        stages = torch_model.swin.encoder.layers
        parameters["features"] = {}
        parameters["features"][0] = {}
        parameters["features"][0][0] = {}
        parameters["features"][0][2] = {}
        parameters["features"][0][0]["weight"] = ttnn.from_torch(
            embeddings.patch_embeddings.projection.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["features"][0][0]["bias"] = ttnn.from_torch(
            torch.reshape(embeddings.patch_embeddings.projection.bias, (1, 1, 1, -1)),
            dtype=ttnn.bfloat16,
            mesh_mapper=mesh_mapper,
        )
        parameters["features"][0][2]["weight"] = preprocess_layernorm_parameter(
            embeddings.norm.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
        )
        parameters["features"][0][2]["bias"] = preprocess_layernorm_parameter(
            embeddings.norm.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
        )

        tranformer_block_preprocessor = create_custom_mesh_preprocessor_transformer_block(mesh_mapper)
        patch_merging_preprocessor = create_custom_mesh_preprocessor_patch_merging(mesh_mapper)
        for i_stage, stage in enumerate(stages):
            parameters["features"][2 * i_stage + 1] = {
                i_layer: tranformer_block_preprocessor(block, None) for i_layer, block in enumerate(stage.blocks)
            }
            if stage.downsample is not None:
                parameters["features"][2 * i_stage + 2] = patch_merging_preprocessor(stage.downsample, None)

        parameters["norm"] = {}
        parameters["head"] = {}
        parameters["norm"]["weight"] = preprocess_layernorm_parameter(
            torch_model.swin.layernorm.weight, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["norm"]["bias"] = preprocess_layernorm_parameter(
            torch_model.swin.layernorm.bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper
        )
        parameters["head"]["weight"] = preprocess_linear_weight(
            torch_model.classifier.weight, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
        )
        parameters["head"]["bias"] = preprocess_linear_bias(
            torch_model.classifier.bias, dtype=ttnn.bfloat8_b, mesh_mapper=mesh_mapper
        )

    return parameters


def create_custom_mesh_preprocessor(mesh_mapper=None):
    def custom_mesh_preprocessor(model, name):
        return custom_preprocessor(model, name, mesh_mapper)

    return custom_mesh_preprocessor


@pytest.mark.parametrize("device_params", [{"l1_small_size": SWIN_L1_SMALL_SIZE}], indirect=True, ids=["0"])
@pytest.mark.parametrize(
    "use_pretrained_weight",
    [
        False,
        True,
    ],
    ids=[
        "pretrained_weight_false",
        "pretrained_weight_true",
    ],
)
@pytest.mark.parametrize("resolution", [(224, 224)], ids=["224x224"])
def test_swin_transformer(device, use_pretrained_weight, resolution, reset_seeds, model_location_generator):
    # The SWIN_VARIANT classifier, with its blocks per stage capped at SWIN_NUM_LAYERS when it is set.
    torch_model = load_torch_model(
        model_location_generator=model_location_generator, use_pretrained_weight=use_pretrained_weight
    )
    args = model_args(torch_model.config)
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    torch_input_tensor = torch.randn(1, 3, *resolution)
    torch_output_tensor = torch_model(torch_input_tensor).logits

    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
        device=device,
    )

    attn_mask_tuple = preprocess_attn_mask(
        list(torch_input_tensor.shape),
        args["patch_size"],
        args["window_size"],
        [w // 2 for w in args["window_size"]],
        device,
        weights_mesh_mapper=weights_mesh_mapper,
    )

    ttnn_model = TtSwinTransformer(device, parameters, attn_mask_tuple=attn_mask_tuple, **args)

    # Convert input tensor to TTNN format
    n, c, h, w = torch_input_tensor.shape
    if c < 16:
        c = 16
    input_mem_config = input_memory_config(device, [n, c, h, w])
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=input_mem_config,
    )

    # The device perf test profiles this forward. Reading the profiler empties its device buffers, which
    # the weight and input uploads above would otherwise fill.
    ttnn.ReadDeviceProfiler(device)
    output_tensor = ttnn_model(input_tensor)

    # Convert output tensor back to Torch format
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    _, pcc_message = assert_with_pcc(
        torch_output_tensor, output_tensor, pcc=0.98 if use_pretrained_weight else 0.99  # pcc=0.9753986334439912
    )  # The drop starts as we use shard MM in patch_mergig & mlp sub_module sub_module
    logger.info(f"Swin output: {pcc_message}")
