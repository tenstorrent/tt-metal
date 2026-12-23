# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""RT-DETR end to end on the Quasar copy: the reference, inputs and PCC checks of
tests/pcc.py::test_rtdetr_model and test_rtdetr_v2_model. RTDETR_NUM_LAYERS reduces both models."""

import pytest
import torch
from loguru import logger
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor, RTDetrV2ForObjectDetection
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.vision.detection.rtdetr.common.num_layers import (
    load_reference_model,
    log_layer_counts,
    num_layers_from_env,
)
from models.demos.vision.detection.rtdetr.common.preprocessing import custom_preprocessor
from models.demos.vision.detection.rtdetr.quasar.tt.model import TtRTDetrModel
from models.demos.vision.detection.rtdetr.tests.pcc import MODEL_NAME, V2_MODEL_NAME, load_coco_image
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def run_rtdetr_model_test(device, model_name, model_class):
    num_layers = num_layers_from_env()
    torch_rtdetr = load_reference_model(model_class, model_name, num_layers)
    torch_module = torch_rtdetr.model
    log_layer_counts(torch_rtdetr.config, num_layers)

    parameters = preprocess_model_parameters(
        initialize_model=lambda: torch_module,
        custom_preprocessor=custom_preprocessor,
    )

    image_processor = RTDetrImageProcessor.from_pretrained(model_name)
    image = load_coco_image()
    pixel_values = image_processor(images=image, return_tensors="pt").pixel_values
    _, _, input_height, input_width = pixel_values.shape

    with torch.no_grad():
        torch_outputs = torch_module(pixel_values=pixel_values)

    tt_pixel_values = ttnn.from_torch(
        pixel_values,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    tt_module = TtRTDetrModel(
        config=torch_rtdetr.config,
        parameters=parameters,
        device=device,
        dtype=ttnn.bfloat16,
        input_height=input_height,
        input_width=input_width,
    )
    (
        tt_last_hidden_state,
        tt_intermediate_hidden_states,
        tt_intermediate_logits,
        tt_intermediate_reference_points,
        logits,
        pred_boxes,
    ) = tt_module(tt_pixel_values)

    torch_scores = torch_outputs.enc_outputs_class.max(dim=-1).values
    torch_topk_ind = torch.topk(torch_scores, torch_rtdetr.config.num_queries, dim=1).indices
    tt_topk_ind = ttnn.to_torch(tt_module.topk_ind).long().reshape(torch_topk_ind.shape)

    tt_last_hidden_state = ttnn.to_torch(tt_last_hidden_state)
    tt_intermediate_hidden_states = ttnn.to_torch(tt_intermediate_hidden_states)
    tt_intermediate_logits = ttnn.to_torch(tt_intermediate_logits)
    tt_intermediate_reference_points = ttnn.to_torch(tt_intermediate_reference_points)

    # The model's outputs are the last decoder layer's.
    assert torch.equal(ttnn.to_torch(logits), tt_intermediate_logits[:, -1])
    assert torch.equal(ttnn.to_torch(pred_boxes), tt_intermediate_reference_points[:, -1])

    # Decoder queries are an unordered set. Align queries selected by both implementations.
    matches = torch_topk_ind[0, :, None] == tt_topk_ind[0, None, :]
    torch_positions, tt_positions = torch.nonzero(matches, as_tuple=True)
    logger.info(f"Shared top-k proposals: {len(torch_positions)}")
    # The PCC of no proposals is 1.0. Near-equal scores swap some of the last places, more with fewer layers.
    assert len(torch_positions) >= 0.9 * torch_rtdetr.config.num_queries

    _, last_hidden_state_pcc = assert_with_pcc(
        torch_outputs.last_hidden_state[:, torch_positions],
        tt_last_hidden_state[:, tt_positions],
        pcc=0.95,
    )
    logger.info(f"Aligned last hidden state: {last_hidden_state_pcc}")

    _, hidden_states_pcc = assert_with_pcc(
        torch_outputs.intermediate_hidden_states[:, :, torch_positions],
        tt_intermediate_hidden_states[:, :, tt_positions],
        pcc=0.95,
    )
    logger.info(f"Aligned intermediate hidden states: {hidden_states_pcc}")

    _, logits_pcc = assert_with_pcc(
        torch_outputs.intermediate_logits[:, :, torch_positions],
        tt_intermediate_logits[:, :, tt_positions],
        pcc=0.95,
    )
    logger.info(f"Aligned intermediate logits: {logits_pcc}")

    _, reference_points_pcc = assert_with_pcc(
        torch_outputs.intermediate_reference_points[:, :, torch_positions],
        tt_intermediate_reference_points[:, :, tt_positions],
        pcc=0.95,
    )
    logger.info(f"Aligned intermediate reference points: {reference_points_pcc}")


@pytest.mark.timeout(14400)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_rtdetr_model(device):
    run_rtdetr_model_test(device, MODEL_NAME, RTDetrForObjectDetection)


@pytest.mark.timeout(14400)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_rtdetr_v2_model(device):
    run_rtdetr_model_test(device, V2_MODEL_NAME, RTDetrV2ForObjectDetection)
