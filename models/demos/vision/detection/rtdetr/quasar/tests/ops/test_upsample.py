# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``upsample`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_upsample.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:178 x1
    pytest.param(
        ["encoder.py:178"],
        (
            T(
                (1, 20, 20, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.5,
                mean=0.3088,
                std=0.6618,
            ),
        ),
        {"scale_factor": 2, "mode": "nearest", "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_178",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:178 x1
    pytest.param(
        ["encoder.py:178"],
        (
            T(
                (1, 40, 40, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.84375,
                mean=0.254,
                std=0.5992,
            ),
        ),
        {"scale_factor": 2, "mode": "nearest", "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_178_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_upsample(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "upsample" in HOST_OPS or all(f"upsample@{site}" in HOST_OPS for site in sites):
        pytest.skip("upsample or all its call sites are in RTDETR_HOST_OPS")
    check_call("upsample", device, args, kwargs, device_error)
