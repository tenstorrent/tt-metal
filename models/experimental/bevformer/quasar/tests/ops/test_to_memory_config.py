# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_memory_config`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_to_memory_config.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x2, models/experimental/bevformer/quasar/tt/tt_resnet.py:911 x24
    pytest.param(
        ["tt_common.py:572", "tt_resnet.py:911"],
        (
            T((1, 1, 92800, 64), ttnn.DataType.BFLOAT16, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x2, models/experimental/bevformer/quasar/tt/tt_resnet.py:911 x24
    pytest.param(
        ["tt_common.py:572", "tt_resnet.py:911"],
        (
            T(
                (1, 1, 23200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0],
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x3
    pytest.param(
        ["tt_common.py:572"],
        (
            T((1, 1, 5800, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x2
    pytest.param(
        ["tt_common.py:572"],
        (
            T((1, 1, 1450, 512), ttnn.DataType.BFLOAT16, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x1
    pytest.param(
        ["tt_common.py:572"],
        (
            T((1, 1, 1484800, 8), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x1
    pytest.param(
        ["tt_common.py:572"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0],
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:572 x2
    pytest.param(
        ["tt_common.py:572"],
        (
            T((1, 1, 1450, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_572_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:1160 x12
    pytest.param(
        ["tt_resnet.py:1160"],
        (
            T(
                (1, 1, 3, 1484800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":0,"created_with_nd_shard_spec":false,"memory_layout":3,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[3,742400]}}'
                ),
                low=-81.5,
                high=83.5,
                mean=0.3357,
                std=19.42,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_resnet_1160",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x48, models/experimental/bevformer/quasar/tt/tt_resnet.py:904 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:904"],
        (
            T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.765625,
                mean=0.283,
                std=0.2823,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x12, models/experimental/bevformer/quasar/tt/tt_resnet.py:915 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:918 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:915", "tt_resnet.py:918"],
        (
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.375,
                high=2.390625,
                mean=-0.01541,
                std=0.3315,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24
    pytest.param(
        ["tt_common.py:605"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.169,
                std=0.2316,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:904 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:904"],
        (
            T(
                (1, 1, 23200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.9375,
                mean=0.1898,
                std=0.3165,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:915 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:918 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:915", "tt_resnet.py:918"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.296875,
                high=2.25,
                mean=0.01657,
                std=0.3476,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24
    pytest.param(
        ["tt_common.py:605"],
        (
            T(
                (1, 1, 5800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.09375,
                mean=0.1805,
                std=0.2344,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:904 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:911 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:904", "tt_resnet.py:911"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.140625,
                mean=0.25,
                std=0.4062,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:131 x24
    pytest.param(
        ["tt_resnet.py:131"],
        (
            T(
                (1, 1, 5800, 27),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[2912,27]}}'
                ),
                low=-2.671875,
                high=4.96875,
                mean=0.8579,
                std=1.386,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_resnet_131",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:915 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:918 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:915", "tt_resnet.py:918"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.8515625,
                high=2.1875,
                mean=-0.003599,
                std=0.3489,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24
    pytest.param(
        ["tt_common.py:605"],
        (
            T(
                (1, 1, 1450, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.265625,
                mean=0.1728,
                std=0.2295,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:904 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:911 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:904", "tt_resnet.py:911"],
        (
            T(
                (1, 1, 1450, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.109375,
                mean=0.2581,
                std=0.3906,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:131 x24
    pytest.param(
        ["tt_resnet.py:131"],
        (
            T(
                (1, 1, 1450, 27),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[736,27]}}'
                ),
                low=-3.140625,
                high=5.78125,
                mean=0.7324,
                std=1.802,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_resnet_131_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:605 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:915 x24, models/experimental/bevformer/quasar/tt/tt_resnet.py:918 x24
    pytest.param(
        ["tt_common.py:605", "tt_resnet.py:915", "tt_resnet.py:918"],
        (
            T(
                (1, 1, 1450, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.9765625,
                high=2.21875,
                mean=0.006897,
                std=0.3518,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_common_605_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:203 x12, models/experimental/bevformer/quasar/tt/tt_fpn.py:210 x12
    pytest.param(
        ["tt_fpn.py:203", "tt_fpn.py:210"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.828125,
                mean=0.01021,
                std=1.104,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_fpn_203",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:203 x12, models/experimental/bevformer/quasar/tt/tt_fpn.py:210 x12
    pytest.param(
        ["tt_fpn.py:203", "tt_fpn.py:210"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05639,
                std=1.236,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_fpn_203_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:210 x12
    pytest.param(
        ["tt_fpn.py:210"],
        (
            T(
                (1, 1, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.828125,
                mean=0.01021,
                std=1.104,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_fpn_210",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:22 x12
    pytest.param(
        ["tt_fpn.py:22"],
        (
            T(
                (1, 1, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[736,256]}}'
                ),
                low=-5.03125,
                high=4.78125,
                mean=-0.009021,
                std=1.474,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_fpn_22",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:22 x12
    pytest.param(
        ["tt_fpn.py:22"],
        (
            T(
                (1, 1, 375, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[192,256]}}'
                ),
                low=-6.84375,
                high=6.25,
                mean=-0.102,
                std=1.978,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_fpn_22_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:171 x4
    pytest.param(
        ["tt_decoder.py:171"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.65625,
                mean=-0.004986,
                std=0.9998,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_decoder_171",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:171 x2
    pytest.param(
        ["tt_decoder.py:171"],
        (
            T(
                (1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007540086749941111,
                high=0.9941136240959167,
                mean=0.5015,
                std=0.2611,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_decoder_171_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:47 x4
    pytest.param(
        ["tt_bevformer.py:47"],
        (
            T(
                (1, 1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.330078125,
                high=1.2880859375,
                mean=0.1134,
                std=0.3983,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bevformer_47",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:273 x4
    pytest.param(
        ["tt_nms_free_coder.py:273"],
        (
            T(
                (1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.330078125,
                high=1.2880859375,
                mean=0.1134,
                std=0.3983,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_nms_free_coder_273",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:47 x2
    pytest.param(
        ["tt_bevformer.py:47"],
        (
            T(
                (1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.678540050983429,
                high=0.7838230133056641,
                mean=0.7029,
                std=0.02038,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bevformer_47_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:47 x4
    pytest.param(
        ["tt_bevformer.py:47"],
        (
            T(
                (1, 300),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0, 1, 2, 3, 4, 5, 6, 9],
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bevformer_47_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:47 x2
    pytest.param(
        ["tt_bevformer.py:47"],
        (
            T(
                (1, 300, 9),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.91508102416992,
                mean=0.5234,
                std=12.57,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bevformer_47_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_bevformer.py:47 x2
    pytest.param(
        ["tt_bevformer.py:47"],
        (
            T((1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.L1_MEMORY_CONFIG, choices=[1.0]),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bevformer_47_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_memory_config(device, sites, args, kwargs, device_error):
    if "to_memory_config" in HOST_OPS or any(f"to_memory_config@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_memory_config or its call site is in BEVFORMER_HOST_OPS")
    check_call("to_memory_config", device, args, kwargs, device_error)
