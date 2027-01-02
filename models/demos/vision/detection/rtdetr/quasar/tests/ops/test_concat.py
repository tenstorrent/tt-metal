# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``concat`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_concat.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:233 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:269 x1
    pytest.param(
        ["encoder.py:233", "encoder.py:269"],
        (
            [
                T(
                    (1, 1, 1600, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.279296875,
                    high=4.5,
                    mean=0.3088,
                    std=0.6617,
                ),
                T(
                    (1, 1, 1600, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-5.96875,
                    high=6.40625,
                    mean=0.08876,
                    std=1.238,
                ),
            ],
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_233",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:233 x1
    pytest.param(
        ["encoder.py:233"],
        (
            [
                T(
                    (1, 1, 6400, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.279296875,
                    high=4.84375,
                    mean=0.254,
                    std=0.5992,
                ),
                T(
                    (1, 1, 6400, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-6.3125,
                    high=6.09375,
                    mean=-0.02518,
                    std=0.8277,
                ),
            ],
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_233_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:269 x1
    pytest.param(
        ["encoder.py:269"],
        (
            [
                T(
                    (1, 1, 400, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.279296875,
                    high=2.484375,
                    mean=0.07223,
                    std=0.2568,
                ),
                T(
                    (1, 1, 400, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.279296875,
                    high=4.5,
                    mean=0.3088,
                    std=0.6618,
                ),
            ],
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_269",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:299 x1
    pytest.param(
        ["model.py:299"],
        (
            [
                T(
                    (1, 6400, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-1.7734375,
                    high=2.015625,
                    mean=-0.01094,
                    std=0.2467,
                ),
                T(
                    (1, 1600, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.83203125,
                    high=0.8046875,
                    mean=-0.01012,
                    std=0.1841,
                ),
                T(
                    (1, 400, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-1.1015625,
                    high=0.92578125,
                    mean=-0.003677,
                    std=0.2298,
                ),
            ],
        ),
        {"dim": 1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_299",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_concat(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "concat" in HOST_OPS or all(f"concat@{site}" in HOST_OPS for site in sites):
        pytest.skip("concat or all its call sites are in RTDETR_HOST_OPS")
    check_call("concat", device, args, kwargs, device_error)
