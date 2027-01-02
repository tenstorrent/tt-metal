# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``gt`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_gt.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:231 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:231"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-70.95116424560547,
                high=70.95116424560547,
                mean=2.324e-08,
                std=29.56,
            ),
            1e-05,
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_231",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:236 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:236"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6721555.0,
                high=4977509.5,
                mean=-618600.0,
                std=1407000.0,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_236",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:241 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:241"],
        (
            T(
                (1, 6, 1250, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            1.5,
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_241",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:236 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:236"],
        (
            T(
                (6, 1, 40000, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0, 3.0, 4.0],
            ),
            0.0,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_236",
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
        "ttnn.experimental.quasar binary op GT is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B",
        id="tt_nms_free_coder_232",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_gt(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "gt" in HOST_OPS or all(f"gt@{site}" in HOST_OPS for site in sites):
        pytest.skip("gt or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("gt", device, args, kwargs, device_error)
