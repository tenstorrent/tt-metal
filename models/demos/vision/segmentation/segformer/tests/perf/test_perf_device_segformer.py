# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import models.perf.device_perf_utils as perf_utils
from models.common.utility_functions import is_blackhole
from models.demos.vision.segmentation.segformer.common import variant_from_env

# Device kernel samples/s of each variant's semantic segmentation at batch 1, B5 at 640x640: (Blackhole P100,
# Wormhole N300 chip).
EXPECTED_PERF = {
    "b0": (407.34, 211),
    "b1": (167.16, 77.05),
    "b2": (85.01, 39.49),
    "b3": (55.93, 26.73),
    "b4": (41.45, 20.02),
    "b5": (17.30, 8.54),
}
# The profiler keeps device markers for this many ops: the semantic segmentation test of B5 runs about 6200 device
# ops, its parameter preparation included, more than the default budget.
OP_SUPPORT_COUNT = 8000


@pytest.mark.models_device_performance_bare_metal
@pytest.mark.parametrize("batch_size", [1])
def test_perf_device_segformer_segmentation(batch_size, model_location_generator):
    blackhole, wormhole = EXPECTED_PERF[variant_from_env()]
    expected_perf = blackhole if is_blackhole() else wormhole
    subdir = "segformer"
    num_iterations = 1
    margin = 0.05

    command = f"pytest models/demos/vision/segmentation/segformer/tests/pcc/test_segformer_for_semantic_segmentation.py::test_segformer_for_semantic_segmentation"
    cols = ["DEVICE FW", "DEVICE KERNEL", "DEVICE BRISC KERNEL"]

    inference_time_key = "AVG DEVICE KERNEL SAMPLES/S"
    expected_perf_cols = {inference_time_key: expected_perf}

    post_processed_results = perf_utils.run_device_perf(
        command, subdir, num_iterations, cols, batch_size, op_support_count=OP_SUPPORT_COUNT
    )
    expected_results = perf_utils.check_device_perf(
        post_processed_results, margin, expected_perf_cols, assert_on_fail=True
    )
    perf_utils.prep_device_perf_report(
        model_name=f"segformer_for_semantic_segmentation",
        batch_size=batch_size,
        post_processed_results=post_processed_results,
        expected_results=expected_results,
        comments=f"{num_iterations}_iterations",
    )
