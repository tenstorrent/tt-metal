# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``embedding`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_embedding.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:344 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:344"],
        (
            T(
                (1, 1, 1, 60096),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=7799,
                high=239999,
                unique=False,
            ),
            T(
                (1, 1, 240000, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=-2.752,
                std=6.714,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_344",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:562 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:562"],
        (
            T(
                (1, 1, 1, 60096),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=39999,
                unique=False,
            ),
            T(
                (1, 1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-8.251e-06,
                std=0.9997,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_spatial_cross_attention_562",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:626 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:626"],
        (
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=60095,
                unique=True,
            ),
            T(
                (1, 1, 60096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.0625,
                high=7.5625,
                mean=0.03705,
                std=1.381,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_spatial_cross_attention_626",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:86 x6
    pytest.param(
        ["tt_nms_free_coder.py:86"],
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
            T(
                (1, 1, 9024, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.328125,
                high=1.2890625,
                mean=0.003533,
                std=0.07301,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_86",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:86 x6
    pytest.param(
        ["tt_nms_free_coder.py:86"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1,
                high=899,
                unique=False,
            ),
            T(
                (1, 1, 928, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.5,
                high=50.0,
                mean=-0.07267,
                std=6.607,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_86_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:187 x1
    pytest.param(
        ["tt_perception_transformer.py:187"],
        (
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=39991,
                unique=False,
            ),
            T(
                (1, 1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.625,
                high=4.5625,
                mean=-2.025e-06,
                std=0.9999,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_perception_transformer_187",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_embedding(device, sites, args, kwargs, device_error):
    if "embedding" in HOST_OPS or any(f"embedding@{site}" in HOST_OPS for site in sites):
        pytest.skip("embedding or its call site is in BEVFORMER_HOST_OPS")
    check_call("embedding", device, args, kwargs, device_error)
