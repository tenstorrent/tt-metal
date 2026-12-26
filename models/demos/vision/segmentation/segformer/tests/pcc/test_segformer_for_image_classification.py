# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from datasets import load_dataset
from models.demos.utils.common_demo_utils import get_mesh_mappers
from transformers import AutoImageProcessor
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.vision.segmentation.segformer.common import load_config, load_torch_model
from models.demos.vision.segmentation.segformer.reference.segformer_for_image_classification import (
    SegformerForImageClassificationReference,
)
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_model import (
    create_custom_mesh_preprocessor as custom_preprocessor_main_model,
)
from models.demos.vision.segmentation.segformer.tests.pcc.test_segformer_model import move_to_device
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_for_image_classification import (
    TtSegformerForImageClassification,
)


def create_custom_mesh_preprocessor(mesh_mapper=None, device=None):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(model, name, mesh_mapper, device)

    def custom_preprocessor(model, name, mesh_mapper=None, device=None):
        parameters = {}
        if isinstance(model, SegformerForImageClassificationReference):
            parameters["segformer"] = {}
            custom_preprocessor_main_model_obj = custom_preprocessor_main_model(mesh_mapper)
            parameters["segformer"] = custom_preprocessor_main_model_obj(
                model.segformer, name=None, ttnn_module_args=None, convert_to_ttnn=None
            )
            parameters["classifier"] = {}
            parameters["classifier"]["weight"] = ttnn.from_torch(
                model.classifier.weight.T,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                mesh_mapper=mesh_mapper,
            )
            parameters["classifier"]["bias"] = ttnn.from_torch(
                model.classifier.bias.reshape(1, model.classifier.bias.shape[-1]),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                mesh_mapper=mesh_mapper,
            )
        return parameters

    return custom_mesh_preprocessor


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_image_classificaton(device, model_location_generator):
    dataset = load_dataset("huggingface/cats-image")
    image = dataset["test"]["image"][0]
    _, weights_mesh_mapper, _ = get_mesh_mappers(device)
    image_processor = AutoImageProcessor.from_pretrained("nvidia/mit-b0")
    inputs = image_processor(image, return_tensors="pt")
    torch_input_tensor = inputs.pixel_values
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    CONV2D_MIN_CHANNEL_SIZE = 8
    # adjust padding if necessary
    if ttnn_input_tensor.shape[3] < CONV2D_MIN_CHANNEL_SIZE:
        padded_shape = [
            ttnn_input_tensor.shape[0],
            ttnn_input_tensor.shape[1],
            ttnn_input_tensor.shape[2],
            CONV2D_MIN_CHANNEL_SIZE,
        ]
        ttnn_input_tensor = ttnn.pad(ttnn_input_tensor, padded_shape, [0, 0, 0, 0], 0)
    elif ttnn_input_tensor.shape[3] > CONV2D_MIN_CHANNEL_SIZE and ttnn_input_tensor.shape[3] % 32 != 0:
        padded_shape = [
            ttnn_input_tensor.shape[0],
            ttnn_input_tensor.shape[1],
            ttnn_input_tensor.shape[2],
            (ttnn_input_tensor.shape[3] + 31) // 32 * 32,
        ]
        ttnn_input_tensor = ttnn.pad(ttnn_input_tensor, padded_shape, [0, 0, 0, 0], 0)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)

    config = load_config("configs/segformer_img_classification_config.json")
    reference_model = SegformerForImageClassificationReference(config)
    reference_model = load_torch_model(
        reference_model, f"", module="image_classification", model_location_generator=model_location_generator
    )

    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference_model,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper, device),
        device=None,
    )
    parameters = move_to_device(parameters, device)
    torch_output = reference_model(torch_input_tensor)

    ttnn_model = TtSegformerForImageClassification(config, parameters)
    ttnn_output = ttnn_model(
        ttnn_input_tensor,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        parameters=parameters,
        model=reference_model,
    )
    ttnn_final_output = ttnn.to_torch(ttnn_output.logits)
    assert_with_pcc(torch_output.logits, ttnn_final_output, pcc=0.96)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_segformer_classification_224_with_synthetic_image(device):
    torch.manual_seed(0)
    config = load_config("configs/segformer_img_classification_config.json")
    reference = SegformerForImageClassificationReference(config).eval()
    _, weights_mapper, _ = get_mesh_mappers(device)
    parameters = preprocess_model_parameters(
        initialize_model=lambda: reference,
        custom_preprocessor=create_custom_mesh_preprocessor(weights_mapper, device),
        device=None,
    )
    parameters = move_to_device(parameters, device)
    image = torch.randn(1, 3, 224, 224)
    tt_image = ttnn.from_torch(
        image,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        device=device,
    )
    with torch.no_grad():
        reference_logits = reference(image).logits
    result = TtSegformerForImageClassification(config, parameters)(tt_image, parameters=parameters, model=reference)
    assert_with_pcc(reference_logits, ttnn.to_torch(result.logits), pcc=0.96)
