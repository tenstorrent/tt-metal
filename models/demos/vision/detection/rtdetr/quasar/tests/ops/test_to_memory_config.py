# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_memory_config`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_to_memory_config.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:299 x1
    pytest.param(
        ["backbone.py:299"],
        (
            T(
                (1, 1, 6400, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.5625,
                mean=0.125,
                std=0.2027,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="backbone_299",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:299 x1
    pytest.param(
        ["backbone.py:299"],
        (
            T(
                (1, 1, 1600, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.40625,
                mean=0.09238,
                std=0.1624,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="backbone_299_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:299 x1
    pytest.param(
        ["backbone.py:299"],
        (
            T(
                (1, 1, 400, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.75,
                mean=0.01312,
                std=0.06815,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="backbone_299_3",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:544 x1
    pytest.param(
        ["encoder.py:544"],
        (
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.171875,
                high=1.9375,
                mean=-0.1093,
                std=0.4491,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="encoder_544",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:174 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:266 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:268 x1
    pytest.param(
        ["encoder.py:174", "encoder.py:266", "encoder.py:268"],
        (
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="encoder_174",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:174 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:230 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:232 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:266 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:268 x1
    pytest.param(
        ["encoder.py:174", "encoder.py:230", "encoder.py:232", "encoder.py:266", "encoder.py:268"],
        (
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="encoder_174_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:230 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:232 x1
    pytest.param(
        ["encoder.py:230", "encoder.py:232"],
        (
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="encoder_230",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:221 x1
    pytest.param(
        ["decoder.py:221"],
        (
            T(
                (1, 300, 8, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0941009521484375,
                high=1.0711479187011719,
                mean=0.4879,
                std=0.2988,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="decoder_221",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:239 x1
    pytest.param(
        ["decoder.py:239"],
        (
            T(
                (1, 300, 8, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07035,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="decoder_239",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_memory_config(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "to_memory_config" in HOST_OPS or all(f"to_memory_config@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_memory_config or all its call sites are in RTDETR_HOST_OPS")
    check_call("to_memory_config", device, args, kwargs, device_error)
