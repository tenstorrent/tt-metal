# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``multiply`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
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
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:308 x1
    pytest.param(
        ["model.py:308"],
        (
            T((1, 8400, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7734375,
                high=2.015625,
                mean=-0.01044,
                std=0.2352,
            ),
        ),
        {},
        None,
        id="model_308",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:225 x1
    pytest.param(
        ["decoder.py:225"],
        (
            T(
                (1, 300, 8, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0941009521484375,
                high=1.0711479187011719,
                mean=0.4879,
                std=0.2988,
            ),
            2.0,
        ),
        {},
        None,
        id="decoder_225",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:291 x3
    pytest.param(
        ["decoder.py:291"],
        (
            T(
                (8, 300, 4, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.65625,
                high=1.5,
                mean=-0.01931,
                std=0.358,
            ),
            T(
                (8, 300, 4, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00848388671875,
                high=0.45703125,
                mean=0.1337,
                std=0.07748,
            ),
        ),
        {},
        None,
        id="decoder_291",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_multiply(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "multiply" in HOST_OPS or all(f"multiply@{site}" in HOST_OPS for site in sites):
        pytest.skip("multiply or all its call sites are in RTDETR_HOST_OPS")
    check_call("multiply", device, args, kwargs, device_error)
