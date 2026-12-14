# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``split`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_split.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:217 x1
    pytest.param(
        ["decoder.py:217"],
        (
            T(
                (8, 8400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.078125,
                mean=-0.01572,
                std=0.3787,
            ),
            [6400, 1600, 400],
        ),
        {"dim": 1},
        None,
        id="decoder_217",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:236 x1
    pytest.param(
        ["decoder.py:236"],
        (
            T(
                (8, 300, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1892814636230469,
                high=1.1426277160644531,
                mean=-0.02161,
                std=0.5938,
            ),
            1,
        ),
        {"dim": 2},
        None,
        id="decoder_236",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:253 x1
    pytest.param(
        ["decoder.py:253"],
        (
            T(
                (8, 300, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07032,
            ),
            1,
        ),
        {"dim": 2},
        None,
        id="decoder_253",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_split(device, sites, args, kwargs, device_error):
    if "split" in HOST_OPS or any(f"split@{site}" in HOST_OPS for site in sites):
        pytest.skip("split or its call site is in RTDETR_HOST_OPS")
    check_call("split", device, args, kwargs, device_error)
