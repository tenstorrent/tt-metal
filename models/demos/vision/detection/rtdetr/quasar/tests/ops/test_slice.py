# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_slice.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:357 x1
    pytest.param(
        ["model.py:357"],
        (
            T(
                (1, 304),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=81,
                high=8362,
                unique=True,
            ),
            (
                0,
                0,
            ),
            (
                1,
                300,
            ),
        ),
        {},
        None,
        id="model_357",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:375 x1
    pytest.param(
        ["decoder.py:375"],
        (
            T(
                (1, 300, 1, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.98046875,
                mean=0.3051,
                std=0.2834,
            ),
            [0, 0, 0, 0],
            [1, 300, 1, 2],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="decoder_375",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:376 x1
    pytest.param(
        ["decoder.py:376"],
        (
            T(
                (1, 300, 1, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.98046875,
                mean=0.3051,
                std=0.2834,
            ),
            [0, 0, 0, 2],
            [1, 300, 1, 4],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="decoder_376",
    ),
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
            [0, 0, 0, 0],
            [1, 1, 300, 80],
            [1, 1, 1, 1],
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
            [0, 0, 0, 0],
            [1, 1, 300, 4],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="model_390",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "slice" in HOST_OPS or all(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or all its call sites are in RTDETR_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
