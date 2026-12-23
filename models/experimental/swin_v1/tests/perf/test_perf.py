# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

from models.common.utility_functions import is_blackhole
from models.perf.device_perf_utils import check_device_perf, prep_device_perf_report, run_device_perf


@pytest.mark.parametrize(
    "batch_size, model_name, expected_perf",
    [
        # The default variant, small, on Blackhole P100 (11x10 grid) and Wormhole (8x8 grid).
        (1, "Swin_v1", 87.05 if is_blackhole() else 45.00),
    ],
)
@pytest.mark.models_device_performance_bare_metal
def test_perf_device_bare_metal_swin_v1(batch_size, model_name, expected_perf):
    subdir = model_name
    num_iterations = 1
    margin = 0.03

    command = f"pytest models/experimental/swin_v1/tests/pcc/test_ttnn_swin_transformer.py::test_swin_transformer[224x224-pretrained_weight_true-0]"

    cols = ["DEVICE FW", "DEVICE KERNEL", "DEVICE BRISC KERNEL"]

    inference_time_key = "AVG DEVICE KERNEL SAMPLES/S"
    expected_perf_cols = {inference_time_key: expected_perf}

    # One forward runs 1337 ops, more than the profiler's default op budget.
    post_processed_results = run_device_perf(command, subdir, num_iterations, cols, batch_size, op_support_count=2000)
    expected_results = check_device_perf(post_processed_results, margin, expected_perf_cols)
    prep_device_perf_report(
        model_name=f"ttnn_functional_{model_name}_{batch_size}",
        batch_size=batch_size,
        post_processed_results=post_processed_results,
        expected_results=expected_results,
        comments="",
    )
