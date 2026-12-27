# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
from models.common.utility_functions import is_blackhole
from models.perf.device_perf_utils import check_device_perf, prep_device_perf_report, run_device_perf

# Wormhole's figure is almost all the decoder's single-core top-k; Blackhole's top-k is multi-core.
EXPECTED_PERF = 29.1 if is_blackhole() else 0.36


@pytest.mark.parametrize(
    "batch_size, model_name, expected_perf",
    [
        (1, "ttnn_retinanet", EXPECTED_PERF),
    ],
)
@pytest.mark.models_device_performance_bare_metal
def test_perf_device_bare_metal_retinanet(batch_size, model_name, expected_perf):
    subdir = model_name
    num_iterations = 1
    margin = 0.1

    # Under the profiler the two forwards and their checks outlast the default 300 s timeout.
    command = "pytest --timeout 900 models/experimental/retinanet/tests/pcc/test_retinanet.py"

    cols = ["DEVICE FW", "DEVICE KERNEL", "DEVICE BRISC KERNEL"]

    inference_time_key = "AVG DEVICE KERNEL SAMPLES/S"
    expected_perf_cols = {inference_time_key: expected_perf}

    post_processed_results = run_device_perf(command, subdir, num_iterations, cols, batch_size, has_signposts=True)
    expected_results = check_device_perf(post_processed_results, margin, expected_perf_cols)
    prep_device_perf_report(
        model_name=f"ttnn_functional_{model_name}_{batch_size}",
        batch_size=batch_size,
        post_processed_results=post_processed_results,
        expected_results=expected_results,
        comments="",
    )
