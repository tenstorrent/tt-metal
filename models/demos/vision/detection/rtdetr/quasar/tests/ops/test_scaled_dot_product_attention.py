# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``scaled_dot_product_attention`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_scaled_dot_product_attention.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:716 x1
    pytest.param(
        ["encoder.py:716"],
        (
            T(
                (1, 8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.65625,
                mean=0.07742,
                std=1.006,
            ),
            T(
                (1, 8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.375,
                high=4.3125,
                mean=-0.01565,
                std=1.059,
            ),
            T(
                (1, 8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.875,
                high=2.46875,
                mean=0.002112,
                std=0.5759,
            ),
        ),
        {"attn_mask": None, "is_causal": False, "scale": 0.1767766952966369},
        None,
        id="encoder_716",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:716 x1
    pytest.param(
        ["encoder.py:716"],
        (
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.84375,
                high=6.625,
                mean=0.07781,
                std=1.662,
            ),
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.75,
                high=5.84375,
                mean=0.02778,
                std=1.477,
            ),
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.375,
                mean=0.04173,
                std=1.177,
            ),
        ),
        {"attn_mask": None, "is_causal": False, "scale": 0.1767766952966369},
        None,
        id="encoder_716_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_scaled_dot_product_attention(device, sites, args, kwargs, device_error):
    if "scaled_dot_product_attention" in HOST_OPS or any(
        f"scaled_dot_product_attention@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("scaled_dot_product_attention or its call site is in RTDETR_HOST_OPS")
    check_call("scaled_dot_product_attention", device, args, kwargs, device_error)
