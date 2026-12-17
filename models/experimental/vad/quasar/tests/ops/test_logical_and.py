# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``logical_and`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_logical_and.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:155 x4
    pytest.param(
        ["tt_point_sampling.py:155"],
        (
            T((1, 6, 400, 200), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((1, 6, 400, 200), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_point_sampling_155",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:344 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:344"],
        (
            T((1, 1, 6, 10000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((1, 1, 6, 10000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_344",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x6, models/experimental/vad/quasar/tt/tt_nms_free_coder.py:56 x4
    pytest.param(
        ["tt_nms_free_coder.py:55", "tt_nms_free_coder.py:56"],
        (
            T((1, 100, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            T((1, 100, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
        ),
        {},
        None,
        id="tt_nms_free_coder_55",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x8, models/experimental/vad/quasar/tt/tt_nms_free_coder.py:56 x6
    pytest.param(
        ["tt_nms_free_coder.py:55", "tt_nms_free_coder.py:56"],
        (
            T((1, 50, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            T((1, 50, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
        ),
        {},
        None,
        id="tt_nms_free_coder_55_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_logical_and(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "logical_and" in HOST_OPS or all(f"logical_and@{site}" in HOST_OPS for site in sites):
        pytest.skip("logical_and or all its call sites are in VAD_HOST_OPS")
    check_call("logical_and", device, args, kwargs, device_error)
