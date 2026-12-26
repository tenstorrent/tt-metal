# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``stack`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_stack.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:623 x1
    pytest.param(
        ["decoder.py:623"],
        (
            [
                T(
                    (1, 300, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-6.5625,
                    high=3.078125,
                    mean=-0.005921,
                    std=0.7969,
                )
            ],
        ),
        {"dim": 1},
        None,
        id="decoder_623",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:624 x1
    pytest.param(
        ["decoder.py:624"],
        (
            [
                T(
                    (1, 300, 80),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-10.6875,
                    high=-4.8125,
                    mean=-7.719,
                    std=0.8493,
                )
            ],
        ),
        {"dim": 1},
        None,
        id="decoder_624",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:625 x1
    pytest.param(
        ["decoder.py:625"],
        (
            [
                T(
                    (1, 300, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.012451171875,
                    high=0.984375,
                    mean=0.3099,
                    std=0.2799,
                )
            ],
        ),
        {"dim": 1},
        None,
        id="decoder_625",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_stack(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "stack" in HOST_OPS or all(f"stack@{site}" in HOST_OPS for site in sites):
        pytest.skip("stack or all its call sites are in RTDETR_HOST_OPS")
    check_call("stack", device, args, kwargs, device_error)
