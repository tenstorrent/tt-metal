# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``where`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_where.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:320 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:320"],
        (
            T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=9884.0,
                mean=3842.0,
                std=3229.0,
                integral=True,
            ),
            10015.0,
        ),
        {},
        "ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE",
        id="tt_spatial_cross_attention_320",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:360 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:360"],
        (
            T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-60096.0,
                high=47258.0,
                mean=-6172.0,
                std=24520.0,
                integral=True,
            ),
            0.0,
        ),
        {},
        "ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE",
        id="tt_spatial_cross_attention_360",
    ),
    # models/experimental/bevformer/quasar/tt/tt_head.py:106 x2
    pytest.param(
        ["tt_head.py:106"],
        (
            T((1, 1, 1, 10), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.91508102416992,
                mean=-0.1356,
                std=11.98,
            ),
            T(
                (1, 1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5625,
                high=2.4375,
                mean=-0.1002,
                std=0.6453,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_106",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:307 x2, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:308 x2
    pytest.param(
        ["tt_nms_free_coder.py:307", "tt_nms_free_coder.py:308"],
        (
            T((1, 1, 32), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=1.2789563304810526e-22,
                high=4.762601641940573e21,
                mean=2.309e18,
                std=8.541e19,
            ),
            T(
                (1, 300, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.91508102416992,
                mean=0.04336,
                std=6.652,
            ),
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="tt_nms_free_coder_307",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_where(device, sites, args, kwargs, device_error):
    if "where" in HOST_OPS or any(f"where@{site}" in HOST_OPS for site in sites):
        pytest.skip("where or its call site is in BEVFORMER_HOST_OPS")
    check_call("where", device, args, kwargs, device_error)
