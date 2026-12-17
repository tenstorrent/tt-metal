# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_memory_config`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_to_memory_config.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:237 x1
    pytest.param(
        ["tt_head.py:237"],
        (
            T(
                (1, 256, 100, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_head_237",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x3
    pytest.param(
        ["common.py:352"],
        (
            T(
                (1, 1, 1474560, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.03125,
                mean=-0.0001643,
                std=0.9997,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x288
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 3840, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.298828125,
                mean=0.05599,
                std=0.08299,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x6
    pytest.param(
        ["common.py:352"],
        (
            T(
                (1, 1, 92160, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.298828125,
                mean=0.05599,
                std=0.08299,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_2",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x108
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 2560, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[1280,64]}}'
                ),
                low=0.0,
                high=0.72265625,
                mean=0.09516,
                std=0.1566,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_2",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x12, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x6
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 92160, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.72265625,
                mean=0.09516,
                std=0.1566,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_3",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x216
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 2560, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0546875,
                mean=0.1296,
                std=0.2095,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_3",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x864
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 960, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[480,256]}}'
                ),
                low=-0.345703125,
                high=0.29296875,
                mean=-0.003891,
                std=0.1054,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_4",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x9, models/experimental/vad/quasar/tt/tt_backbone.py:119 x3, models/experimental/vad/quasar/tt/tt_bottleneck.py:66 x6, models/experimental/vad/quasar/tt/tt_bottleneck.py:70 x6
    pytest.param(
        ["common.py:352", "tt_backbone.py:119", "tt_bottleneck.py:66", "tt_bottleneck.py:70"],
        (
            T(
                (1, 1, 92160, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.345703125,
                high=0.29296875,
                mean=-0.003689,
                std=0.1051,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_4",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x288
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 960, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[480,64]}}'
                ),
                low=0.0,
                high=1.4921875,
                mean=0.1655,
                std=0.2699,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_5",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x432
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 640, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[320,128]}}'
                ),
                low=0.0,
                high=1.21875,
                mean=0.1464,
                std=0.2138,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_6",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x3, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x3
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 92160, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.21875,
                mean=0.146,
                std=0.212,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_5",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x144
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 480, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.1953125,
                mean=0.145,
                std=0.255,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_7",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x9, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x3
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 23040, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.3984375,
                mean=0.15,
                std=0.2636,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_6",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x288
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 480, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[256,512]}}'
                ),
                low=-0.306640625,
                high=0.310546875,
                mean=0.003453,
                std=0.1114,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_8",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x9, models/experimental/vad/quasar/tt/tt_bottleneck.py:66 x6, models/experimental/vad/quasar/tt/tt_bottleneck.py:70 x6
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:66", "tt_bottleneck.py:70"],
        (
            T(
                (1, 1, 23040, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.306640625,
                high=0.318359375,
                mean=0.003403,
                std=0.112,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_7",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x288
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 240, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6484375,
                high=1.2109375,
                mean=0.01215,
                std=0.2543,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_9",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x144
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 480, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[256,128]}}'
                ),
                low=0.0,
                high=2.203125,
                mean=0.2311,
                std=0.3865,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_10",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x54
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 1280, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.734375,
                mean=0.31,
                std=0.4561,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_11",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x216
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 320, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[160,256]}}'
                ),
                low=0.0,
                high=1.3828125,
                mean=0.2236,
                std=0.307,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_12",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x3, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x3
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 23040, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.3828125,
                mean=0.2266,
                std=0.309,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_8",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x864
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 40, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.578125,
                mean=0.1779,
                std=0.2986,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_13",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x9, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x3
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 5760, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.734375,
                mean=0.2127,
                std=0.328,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_9",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x216
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 160, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[96,1024]}}'
                ),
                low=-0.4609375,
                high=0.431640625,
                mean=-0.0004616,
                std=0.1195,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_14",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x9, models/experimental/vad/quasar/tt/tt_bottleneck.py:66 x6, models/experimental/vad/quasar/tt/tt_bottleneck.py:70 x6
    pytest.param(
        ["common.py:352", "tt_bottleneck.py:66", "tt_bottleneck.py:70"],
        (
            T(
                (1, 1, 5760, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.4609375,
                high=0.431640625,
                mean=-0.0007373,
                std=0.1204,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_10",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x144
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 120, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.9453125,
                high=1.6328125,
                mean=0.005021,
                std=0.2934,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_15",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x72
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[128,256]}}'
                ),
                low=0.0,
                high=2.234375,
                mean=0.2413,
                std=0.3856,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_16",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x432
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 40, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[32,512]}}'
                ),
                low=0.0,
                high=2.390625,
                mean=0.2388,
                std=0.3596,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_17",
    ),
    # models/experimental/vad/quasar/tt/common.py:314 x3, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x3
    pytest.param(
        ["common.py:314", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 5760, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.2418,
                std=0.3615,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_314",
    ),
    # models/experimental/vad/quasar/tt/common.py:314 x9, models/experimental/vad/quasar/tt/tt_bottleneck.py:63 x3
    pytest.param(
        ["common.py:314", "tt_bottleneck.py:63"],
        (
            T(
                (1, 1, 1440, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.671875,
                mean=0.2728,
                std=0.4251,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_314_2",
    ),
    # models/experimental/vad/quasar/tt/common.py:314 x3, models/experimental/vad/quasar/tt/common.py:352 x3, models/experimental/vad/quasar/tt/tt_bottleneck.py:66 x6, models/experimental/vad/quasar/tt/tt_bottleneck.py:70 x6
    pytest.param(
        ["common.py:314", "common.py:352", "tt_bottleneck.py:66", "tt_bottleneck.py:70"],
        (
            T(
                (1, 1, 1440, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.55078125,
                high=0.45703125,
                mean=-0.001291,
                std=0.1321,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_314_3",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x72
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 60, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3125,
                high=1.8828125,
                mean=-0.003593,
                std=0.308,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_18",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x108
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 40, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.MemoryConfig.from_json(
                    '{"buffer_type":1,"created_with_nd_shard_spec":false,"memory_layout":2,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":1,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[32,256]}}'
                ),
                low=-3.1875,
                high=2.578125,
                mean=-0.007125,
                std=1.056,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_19",
    ),
    # models/experimental/vad/quasar/tt/common.py:352 x3
    pytest.param(
        ["common.py:352"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.1875,
                high=2.578125,
                mean=-0.005054,
                std=1.075,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_352_11",
    ),
    # models/experimental/vad/quasar/tt/common.py:373 x18
    pytest.param(
        ["common.py:373"],
        (
            T(
                (1, 1, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="common_373_20",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_memory_config(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "to_memory_config" in HOST_OPS or all(f"to_memory_config@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_memory_config or all its call sites are in VAD_HOST_OPS")
    check_call("to_memory_config", device, args, kwargs, device_error)
