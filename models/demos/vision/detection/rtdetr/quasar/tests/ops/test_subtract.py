# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``subtract`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_subtract.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:224 x1
    pytest.param(
        ["decoder.py:224"],
        (
            T(
                (1, 300, 8, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.18928146362304688,
                high=2.142627716064453,
                mean=0.9784,
                std=0.5938,
            ),
            1.0,
        ),
        {},
        None,
        id="decoder_224",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_subtract(device, sites, args, kwargs, device_error):
    if "subtract" in HOST_OPS or any(f"subtract@{site}" in HOST_OPS for site in sites):
        pytest.skip("subtract or its call site is in RTDETR_HOST_OPS")
    check_call("subtract", device, args, kwargs, device_error)
