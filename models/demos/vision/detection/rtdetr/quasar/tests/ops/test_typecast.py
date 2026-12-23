# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``typecast`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_typecast.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:356 x1
    pytest.param(
        ["model.py:356"],
        (
            T(
                (1, 304),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=81,
                high=8362,
                unique=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="model_356",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:374 x1
    pytest.param(
        ["decoder.py:374"],
        (
            T(
                (1, 300, 1, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.98046875,
                mean=0.3051,
                std=0.2834,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="decoder_374",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_typecast(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "typecast" in HOST_OPS or all(f"typecast@{site}" in HOST_OPS for site in sites):
        pytest.skip("typecast or all its call sites are in RTDETR_HOST_OPS")
    check_call("typecast", device, args, kwargs, device_error)
