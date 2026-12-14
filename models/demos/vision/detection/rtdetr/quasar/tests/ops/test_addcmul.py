# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``addcmul`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_addcmul.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:384 x1
    pytest.param(
        ["decoder.py:384"],
        (
            T(
                (1, 300, 1, 1, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0179443359375,
                high=0.98046875,
                mean=0.4895,
                std=0.2945,
            ),
            T(
                (1, 300, 8, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.328125,
                high=7.31640625,
                mean=-0.001731,
                std=2.314,
            ),
            T(
                (1, 300, 1, 1, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.306640625,
                mean=0.1217,
                std=0.07528,
            ),
        ),
        {"value": 0.125},
        None,
        id="decoder_384",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_addcmul(device, sites, args, kwargs, device_error):
    if "addcmul" in HOST_OPS or any(f"addcmul@{site}" in HOST_OPS for site in sites):
        pytest.skip("addcmul or its call site is in RTDETR_HOST_OPS")
    check_call("addcmul", device, args, kwargs, device_error)
