# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``scatter`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_scatter.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:322 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:322"],
        (
            T((1, 1, 6, 10016), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[39999]),
            -1,
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=10015,
                unique=False,
            ),
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=39999,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_322",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:240 x2
    pytest.param(
        ["tt_nms_free_coder.py:240"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
            ),
            -1,
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=299,
                unique=True,
            ),
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_240",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:240 x2
    pytest.param(
        ["tt_nms_free_coder.py:240"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
            -1,
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=299,
                unique=True,
            ),
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_240_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_scatter(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "scatter" in HOST_OPS or all(f"scatter@{site}" in HOST_OPS for site in sites):
        pytest.skip("scatter or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("scatter", device, args, kwargs, device_error)
