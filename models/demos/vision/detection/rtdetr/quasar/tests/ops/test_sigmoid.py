# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``sigmoid`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_sigmoid.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:591 x1, models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:609 x1
    pytest.param(
        ["decoder.py:591", "decoder.py:609"],
        (
            T(
                (1, 300, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.0,
                mean=-1.127,
                std=1.778,
            ),
        ),
        {},
        None,
        id="decoder_591",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_sigmoid(device, sites, args, kwargs, device_error):
    if "sigmoid" in HOST_OPS or any(f"sigmoid@{site}" in HOST_OPS for site in sites):
        pytest.skip("sigmoid or its call site is in RTDETR_HOST_OPS")
    check_call("sigmoid", device, args, kwargs, device_error)
