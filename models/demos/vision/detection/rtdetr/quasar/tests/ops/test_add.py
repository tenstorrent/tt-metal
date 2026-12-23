# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``add`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_add.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:468 x2
    pytest.param(
        ["backbone.py:468"],
        (
            T(
                (1, 1, 25600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.03125,
                high=5.0,
                mean=0.01618,
                std=0.245,
            ),
            T(
                (1, 1, 25600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.40625,
                high=4.03125,
                mean=-0.01337,
                std=0.34,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="backbone_468",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:468 x2
    pytest.param(
        ["backbone.py:468"],
        (
            T(
                (1, 1, 6400, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.828125,
                high=2.375,
                mean=0.01501,
                std=0.1482,
            ),
            T(
                (1, 1, 6400, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.0625,
                high=4.375,
                mean=-0.001284,
                std=0.3066,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="backbone_468_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:468 x2
    pytest.param(
        ["backbone.py:468"],
        (
            T(
                (1, 1, 1600, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.546875,
                high=2.359375,
                mean=-0.03581,
                std=0.1939,
            ),
            T(
                (1, 1, 1600, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.9609375,
                high=2.046875,
                mean=0.001277,
                std=0.2201,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="backbone_468_3",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:468 x2
    pytest.param(
        ["backbone.py:468"],
        (
            T(
                (1, 1, 400, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.40625,
                high=0.93359375,
                mean=0.01188,
                std=0.1571,
            ),
            T(
                (1, 1, 400, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5625,
                high=1.703125,
                mean=-0.3499,
                std=0.3237,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="backbone_468_4",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:701 x1
    pytest.param(
        ["encoder.py:701"],
        (
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.171875,
                high=1.9375,
                mean=-0.1093,
                std=0.4491,
            ),
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=1.0,
                mean=0.4416,
                std=0.5523,
            ),
        ),
        {},
        None,
        id="encoder_701",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:353 x2
    pytest.param(
        ["encoder.py:353"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.5625,
                high=5.0625,
                mean=-0.3502,
                std=1.171,
            ),
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.15625,
                high=4.90625,
                mean=-0.2454,
                std=0.9997,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_353",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:470 x2
    pytest.param(
        ["encoder.py:470"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.27734375,
                high=8.125,
                mean=0.2634,
                std=0.8586,
            ),
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=6.03125,
                mean=0.1921,
                std=0.6832,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_470",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:353 x1
    pytest.param(
        ["encoder.py:353"],
        (
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.125,
                high=5.4375,
                mean=-0.3647,
                std=0.7571,
            ),
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.34375,
                high=8.3125,
                mean=-0.2127,
                std=0.5225,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_353_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:470 x1
    pytest.param(
        ["encoder.py:470"],
        (
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.27734375,
                high=11.1875,
                mean=-0.02164,
                std=0.4074,
            ),
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=7.46875,
                mean=0.07333,
                std=0.3348,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_470_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:353 x1
    pytest.param(
        ["encoder.py:353"],
        (
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.25,
                high=2.953125,
                mean=0.02828,
                std=0.5788,
            ),
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.5625,
                high=1.265625,
                mean=-0.1325,
                std=0.3289,
            ),
        ),
        {"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)], "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_353_3",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:470 x1
    pytest.param(
        ["encoder.py:470"],
        (
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.27734375,
                high=2.953125,
                mean=0.0717,
                std=0.359,
            ),
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=2.78125,
                mean=0.2314,
                std=0.3522,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="encoder_470_3",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:345 x1
    pytest.param(
        ["model.py:345"],
        (
            T(
                (1, 8400, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.703125,
                high=23.0,
                mean=0.005249,
                std=0.974,
            ),
            T(
                (1, 8400, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.375,
                high=3.921875,
                mean=-1.369,
                std=1.795,
                specials=[3.3895313892515355e38],
                special_share=0.04702,
            ),
        ),
        {},
        None,
        id="model_345",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:325 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:701 x1
    pytest.param(
        ["decoder.py:325", "encoder.py:701"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.28125,
                high=4.28125,
                mean=-0.007879,
                std=0.7827,
            ),
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.90625,
                high=4.40625,
                mean=-0.02601,
                std=0.5144,
            ),
        ),
        {},
        None,
        id="decoder_325",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:298 x1
    pytest.param(
        ["decoder.py:298"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.2578125,
                high=1.2421875,
                mean=-0.01223,
                std=0.1983,
            ),
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.49609375,
                high=0.490234375,
                mean=-0.006016,
                std=0.09689,
            ),
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="decoder_298",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:298 x1
    pytest.param(
        ["decoder.py:298"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.2890625,
                high=1.2578125,
                mean=-0.01826,
                std=0.2317,
            ),
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5390625,
                high=0.703125,
                mean=0.01465,
                std=0.1024,
            ),
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="decoder_298_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:610 x1
    pytest.param(
        ["decoder.py:610"],
        (
            T(
                (1, 300, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.330078125,
                high=0.859375,
                mean=0.05432,
                std=0.1589,
            ),
            T(
                (1, 300, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.0,
                mean=-1.131,
                std=1.785,
            ),
        ),
        {},
        None,
        id="decoder_610",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_add(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "add" in HOST_OPS or all(f"add@{site}" in HOST_OPS for site in sites):
        pytest.skip("add or all its call sites are in RTDETR_HOST_OPS")
    check_call("add", device, args, kwargs, device_error)
