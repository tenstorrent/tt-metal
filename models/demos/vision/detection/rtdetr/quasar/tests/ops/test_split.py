# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``split`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_split.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:218 x1
    pytest.param(
        ["decoder.py:218"],
        (
            T(
                (8, 8400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.0625,
                mean=-0.01572,
                std=0.3787,
            ),
            [6400, 1600, 400],
        ),
        {"dim": 1},
        None,
        id="decoder_218",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:237 x1
    pytest.param(
        ["decoder.py:237"],
        (
            T(
                (8, 300, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.188201904296875,
                high=1.1422958374023438,
                mean=-0.02411,
                std=0.5976,
            ),
            1,
        ),
        {"dim": 2},
        None,
        id="decoder_237",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:254 x1
    pytest.param(
        ["decoder.py:254"],
        (
            T(
                (8, 300, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07035,
            ),
            1,
        ),
        {"dim": 2},
        None,
        id="decoder_254",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_split(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "split" in HOST_OPS or all(f"split@{site}" in HOST_OPS for site in sites):
        pytest.skip("split or all its call sites are in RTDETR_HOST_OPS")
    check_call("split", device, args, kwargs, device_error)
