# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import pytest
import torch
import ttnn
from tqdm import tqdm
from models.demos.utils.common_demo_utils import get_batch, get_data_loader, load_imagenet_dataset
from models.experimental.swin_s.runner.performant_runner import SwinSPerformantRunner
from models.experimental.swin_s.common import SWIN_S_L1_SMALL_SIZE
from loguru import logger


def run_swin_s_demo(
    device,
    device_batch_size,
    act_dtype,
    weight_dtype,
    model_location_generator,
    resolution,
    iterations=100,
):
    batch_size = device_batch_size * device.get_num_devices()
    iterations = iterations // batch_size
    with torch.no_grad():
        swin_s_trace_2cq = SwinSPerformantRunner(
            device,
            device_batch_size,
            act_dtype,
            weight_dtype,
            resolution=resolution,
            model_location_generator=model_location_generator,
        )
        # The classifier's label of each of its outputs, from the Hugging Face model's config.
        class_labels = swin_s_trace_2cq.runner_infra.torch_model.config.id2label
        logger.info("Loading the validation images")
        input_loc = load_imagenet_dataset(model_location_generator)
        data_loader = get_data_loader(input_loc, batch_size, iterations)

        input_tensors_all = []
        input_labels_all = []
        for iter in tqdm(range(iterations), desc="Preparing images"):
            inputs, labels = get_batch(data_loader, resolution[0])
            input_tensors_all.append(inputs)
            input_labels_all.append(labels)
        logger.info("Loaded the validation images")

        logger.info("Starting inference")
        correct = 0
        total_inference_time = 0
        for iter in range(iterations):
            torch_input_tensor = input_tensors_all[iter]
            labels = input_labels_all[iter]
            output = swin_s_trace_2cq.run(torch_input_tensor)
            output = ttnn.to_torch(output, mesh_composer=swin_s_trace_2cq.runner_infra.mesh_composer).to(torch.float)
            prediction = output.argmax(dim=-1)
            for i in range(batch_size):
                predicted = prediction[i].item()
                logger.info(
                    f"Iter: {iter}  - Expected Label: {class_labels[labels[i]]} -- Predicted Label: {class_labels[predicted]}"
                )
                if predicted == labels[i]:
                    correct += 1
        swin_s_trace_2cq.release()
        accuracy = correct / (batch_size * iterations)
        logger.info(f"=============")
        logger.info(f"Accuracy for  batch size: {batch_size} over {iterations} iterations is: {accuracy}")


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": SWIN_S_L1_SMALL_SIZE, "trace_region_size": 16998400, "num_command_queues": 2}],
    indirect=True,
)
@pytest.mark.parametrize(
    "batch_size, act_dtype, weight_dtype",
    ((1, ttnn.bfloat16, ttnn.bfloat16),),
)
@pytest.mark.parametrize(
    "resolution",
    [
        (512, 512),
    ],
)
def test_swin_s_demo(
    device,
    batch_size,
    act_dtype,
    weight_dtype,
    model_location_generator,
    resolution,
    iterations=100,
):
    return run_swin_s_demo(
        device,
        batch_size,
        act_dtype,
        weight_dtype,
        model_location_generator,
        resolution,
    )


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": SWIN_S_L1_SMALL_SIZE, "trace_region_size": 16998400, "num_command_queues": 2}],
    indirect=True,
)
@pytest.mark.parametrize(
    "device_batch_size, act_dtype, weight_dtype",
    ((1, ttnn.bfloat16, ttnn.bfloat16),),
)
@pytest.mark.parametrize(
    "resolution",
    [
        (512, 512),
    ],
)
def test_swin_s_demo_dp(
    mesh_device,
    device_batch_size,
    act_dtype,
    weight_dtype,
    model_location_generator,
    resolution,
):
    return run_swin_s_demo(
        mesh_device,
        device_batch_size,
        act_dtype,
        weight_dtype,
        model_location_generator,
        resolution,
    )
