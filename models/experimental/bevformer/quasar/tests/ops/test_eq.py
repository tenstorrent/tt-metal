# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``eq`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_eq.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:359 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:359"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            0.0,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_359",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:359 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:359"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            1.0,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_359_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:232 x2
    pytest.param(
        ["tt_nms_free_coder.py:232"],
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
            T(
                (1, 1, 320, 1),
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
        ),
        {},
        "ttnn.experimental.quasar binary op EQ is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B",
        id="tt_nms_free_coder_232",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_eq(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "eq" in HOST_OPS or all(f"eq@{site}" in HOST_OPS for site in sites):
        pytest.skip("eq or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("eq", device, args, kwargs, device_error)
