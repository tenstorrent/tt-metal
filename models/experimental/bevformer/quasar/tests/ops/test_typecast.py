# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``typecast`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_typecast.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:240 x2, models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:243 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:240", "tt_point_sampling_3d_2d.py:243"],
        (
            T((1, 6, 1250, 256), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            ttnn.DataType.BFLOAT16,
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_240",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:240 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:240"],
        (
            T((6, 1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_240",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:321 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:321"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=10015.0,
                mean=8845.0,
                std=2615.0,
                integral=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_321",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:323 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:323"],
        (
            T(
                (1, 1, 6, 10016),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=39999,
                unique=False,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_323",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:47 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:47"],
        (
            T(
                (1, 1, 6, 10016),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39999.0,
                mean=24650.0,
                std=13200.0,
                integral=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_47",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:47 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:47"],
        (
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=60095.0,
                mean=28220.0,
                std=16440.0,
                integral=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_47_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:367 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:367"],
        (
            T(
                (1, 6),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[6316.0, 7194.0, 7245.0, 7657.0, 7676.0, 9885.0],
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_367",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:190 x2, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:279 x2
    pytest.param(
        ["tt_nms_free_coder.py:190", "tt_nms_free_coder.py:279"],
        (
            T(
                (1, 1, 1, 9000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.330078125,
                high=1.2880859375,
                mean=0.1134,
                std=0.3983,
            ),
            ttnn.DataType.BFLOAT16,
        ),
        {},
        None,
        id="tt_nms_free_coder_190",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:191 x2
    pytest.param(
        ["tt_nms_free_coder.py:191"],
        (
            T((1, 1, 1, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.74609375]),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_191",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:282 x2
    pytest.param(
        ["tt_nms_free_coder.py:282"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.UINT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_282",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:83 x6
    pytest.param(
        ["tt_nms_free_coder.py:83"],
        (
            T(
                (1, 1, 9024, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.330078125,
                high=1.2880859375,
                mean=0.003533,
                std=0.07302,
            ),
            ttnn.DataType.BFLOAT16,
        ),
        {},
        None,
        id="tt_nms_free_coder_83",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:85 x4
    pytest.param(
        ["tt_nms_free_coder.py:85"],
        (
            T(
                (1, 1, 9024, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.328125,
                high=1.2890625,
                mean=0.003533,
                std=0.07301,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_85",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:89 x6
    pytest.param(
        ["tt_nms_free_coder.py:89"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.2890625,
                mean=0.02698,
                std=0.1513,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_89",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:234 x2
    pytest.param(
        ["tt_nms_free_coder.py:234"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=299.0,
                mean=149.5,
                std=86.75,
                integral=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_234",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:292 x2
    pytest.param(
        ["tt_nms_free_coder.py:292"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_292",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:293 x2
    pytest.param(
        ["tt_nms_free_coder.py:293"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1,
                high=899,
                unique=False,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_293",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:83 x6
    pytest.param(
        ["tt_nms_free_coder.py:83"],
        (
            T(
                (1, 1, 928, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.91508102416992,
                mean=-0.0725,
                std=6.607,
            ),
            ttnn.DataType.BFLOAT16,
        ),
        {},
        None,
        id="tt_nms_free_coder_83_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:85 x4
    pytest.param(
        ["tt_nms_free_coder.py:85"],
        (
            T(
                (1, 1, 928, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.5,
                high=50.0,
                mean=-0.07267,
                std=6.607,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_nms_free_coder_85_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_typecast(device, sites, args, kwargs, device_error):
    if "typecast" in HOST_OPS or any(f"typecast@{site}" in HOST_OPS for site in sites):
        pytest.skip("typecast or its call site is in BEVFORMER_HOST_OPS")
    check_call("typecast", device, args, kwargs, device_error)
