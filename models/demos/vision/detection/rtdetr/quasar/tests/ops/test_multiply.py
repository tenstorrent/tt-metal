# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``multiply`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_multiply.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:316 x1
    pytest.param(
        ["model.py:316"],
        (
            T((1, 8400, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7734375,
                high=2.015625,
                mean=-0.01043,
                std=0.2352,
            ),
        ),
        {},
        None,
        id="model_316",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:224 x1
    pytest.param(
        ["decoder.py:224"],
        (
            T(
                (1, 300, 8, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.09464073181152344,
                high=1.0713138580322266,
                mean=0.4892,
                std=0.2969,
            ),
            2.0,
        ),
        {},
        None,
        id="decoder_224",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:288 x3
    pytest.param(
        ["decoder.py:288"],
        (
            T(
                (8, 300, 4, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.671875,
                high=1.5,
                mean=-0.01947,
                std=0.3584,
            ),
            T(
                (8, 300, 4, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00848388671875,
                high=0.45703125,
                mean=0.1337,
                std=0.0774,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op MUL is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast COL_B",
        id="decoder_288",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_multiply(device, sites, args, kwargs, device_error):
    if "multiply" in HOST_OPS or any(f"multiply@{site}" in HOST_OPS for site in sites):
        pytest.skip("multiply or its call site is in RTDETR_HOST_OPS")
    check_call("multiply", device, args, kwargs, device_error)
