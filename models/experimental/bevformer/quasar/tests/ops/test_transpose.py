# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``transpose`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_transpose.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:240 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:240"],
        (
            T((6, 1, 40000, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            -2,
            -1,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_240",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:1163 x12
    pytest.param(
        ["tt_resnet.py:1163"],
        (
            T(
                (1, 1, 3, 1484800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-81.5,
                high=83.5,
                mean=0.3357,
                std=19.42,
            ),
            2,
            3,
        ),
        {},
        None,
        id="tt_resnet_1163",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:231 x2
    pytest.param(
        ["tt_nms_free_coder.py:231"],
        (
            T(
                (1, 1, 1, 320),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
                specials=[float("-inf")],
                special_share=0.0625,
            ),
            -2,
            -1,
        ),
        {},
        None,
        id="tt_nms_free_coder_231",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:234 x2
    pytest.param(
        ["tt_nms_free_coder.py:234"],
        (
            T(
                (1, 1, 320, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=319.0,
                mean=159.5,
                std=92.52,
                integral=True,
            ),
            -2,
            -1,
        ),
        {},
        None,
        id="tt_nms_free_coder_234",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_transpose(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "transpose" in HOST_OPS or all(f"transpose@{site}" in HOST_OPS for site in sites):
        pytest.skip("transpose or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("transpose", device, args, kwargs, device_error)
