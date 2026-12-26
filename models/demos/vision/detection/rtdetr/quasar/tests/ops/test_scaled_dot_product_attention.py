# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``scaled_dot_product_attention`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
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
                std=1.005,
            ),
            T(
                (1, 8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.375,
                high=4.3125,
                mean=-0.01565,
                std=1.058,
            ),
            T(
                (1, 8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.875,
                high=2.484375,
                mean=0.002136,
                std=0.5758,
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
                low=-6.90625,
                high=6.625,
                mean=0.07799,
                std=1.662,
            ),
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.8125,
                high=5.84375,
                mean=0.02793,
                std=1.478,
            ),
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.375,
                mean=0.04196,
                std=1.176,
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
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "scaled_dot_product_attention" in HOST_OPS or all(
        f"scaled_dot_product_attention@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("scaled_dot_product_attention or all its call sites are in RTDETR_HOST_OPS")
    check_call("scaled_dot_product_attention", device, args, kwargs, device_error)
