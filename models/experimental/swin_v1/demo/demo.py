# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import os
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger
from PIL import Image
from tqdm import tqdm

from models.demos.utils.common_demo_utils import InputExample
from models.experimental.swin_v1.common import SWIN_S_L1_SMALL_SIZE, get_batch
from models.experimental.swin_v1.runner.performant_runner import SwinSPerformantRunner

# A labelled image folder: one subfolder per class, named by the classifier's class index (0 to 999),
# holding that class's images. Without it, the demo runs on random images and reports no accuracy.
IMAGE_DIR_ENV = "SWIN_IMAGE_DIR"


def image_dir():
    """The labelled image folder from SWIN_IMAGE_DIR, or None."""
    value = os.environ.get(IMAGE_DIR_ENV)
    return Path(value) if value else None


def labelled_images(root):
    """(path, class index) pairs from a labelled image folder, taking one image of every class in turn, so
    that the first images spread over the classes."""
    per_class = {
        int(folder.name): sorted(path for path in folder.iterdir() if path.is_file())
        for folder in root.iterdir()
        if folder.is_dir() and folder.name.isdigit()
    }
    if not per_class:
        raise ValueError(f"{root}: expected one subfolder per class index")
    depth = max(len(paths) for paths in per_class.values())
    return [
        (path_list[index], label)
        for index in range(depth)
        for label, path_list in sorted(per_class.items())
        if index < len(path_list)
    ]


def available_iterations(batch_size, iterations):
    """The number of batches to run: iterations, capped by the full batches of the labelled folder."""
    root = image_dir()
    if root is None:
        return iterations
    full_batches = len(labelled_images(root)) // batch_size
    if full_batches == 0:
        raise ValueError(f"{IMAGE_DIR_ENV} holds fewer images than one batch of {batch_size}")
    return min(iterations, full_batches)


def get_data_loader(batch_size, iterations, resolution, seed=0):
    """iterations batches of InputExamples: the labelled images of SWIN_IMAGE_DIR when it is set, else random
    images without labels."""
    root = image_dir()
    if root is not None:
        images = labelled_images(root)
        for start in range(0, batch_size * iterations, batch_size):
            yield [
                InputExample(image=Image.open(path).convert("RGB"), label=label)
                for path, label in images[start : start + batch_size]
            ]
    else:
        generator = np.random.default_rng(seed)
        for _ in range(iterations):
            yield [
                InputExample(image=Image.fromarray(generator.integers(0, 256, (*resolution, 3), dtype=np.uint8)))
                for _ in range(batch_size)
            ]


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
    iterations = available_iterations(batch_size, iterations // batch_size)
    labelled = image_dir() is not None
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
        logger.info(
            f"Inputs: labelled images from {image_dir()}"
            if labelled
            else f"Inputs: random images ({IMAGE_DIR_ENV} unset)"
        )
        data_loader = get_data_loader(batch_size, iterations, resolution)
        input_tensors_all = []
        input_labels_all = []
        for _ in tqdm(range(iterations), desc="Preparing images"):
            inputs, labels = get_batch(data_loader, resolution[0])
            input_tensors_all.append(inputs)
            input_labels_all.append(labels)

        logger.info("Starting inference")
        correct = 0
        for index in range(iterations):
            output = swin_s_trace_2cq.run(input_tensors_all[index])
            output = ttnn.to_torch(output, mesh_composer=swin_s_trace_2cq.runner_infra.mesh_composer).to(torch.float)
            prediction = output.argmax(dim=-1)
            if labelled:
                labels = input_labels_all[index]
                for i in range(batch_size):
                    predicted = prediction[i].item()
                    logger.info(
                        f"Iter: {index}  - Expected Label: {class_labels[labels[i]]} -- Predicted Label: {class_labels[predicted]}"
                    )
                    correct += predicted == labels[i]
        swin_s_trace_2cq.release()
        if labelled:
            logger.info(f"=============")
            logger.info(f"Top-1 accuracy over {batch_size * iterations} images: {correct / (batch_size * iterations)}")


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
        (224, 224),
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
        (224, 224),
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
