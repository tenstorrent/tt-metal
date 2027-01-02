# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``squeeze`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_squeeze.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:389 x1
    pytest.param(
        ["model.py:389"],
        (
            T(
                (1, 1, 300, 80),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.6875,
                high=-4.8125,
                mean=-7.719,
                std=0.8493,
            ),
            1,
        ),
        {},
        None,
        id="model_389",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:390 x1
    pytest.param(
        ["model.py:390"],
        (
            T(
                (1, 1, 300, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.012451171875,
                high=0.984375,
                mean=0.3099,
                std=0.2799,
            ),
            1,
        ),
        {},
        None,
        id="model_390",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_squeeze(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "squeeze" in HOST_OPS or all(f"squeeze@{site}" in HOST_OPS for site in sites):
        pytest.skip("squeeze or all its call sites are in RTDETR_HOST_OPS")
    check_call("squeeze", device, args, kwargs, device_error)
