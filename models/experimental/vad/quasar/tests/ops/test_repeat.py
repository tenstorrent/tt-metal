# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``repeat`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_repeat.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:54 x1
    pytest.param(
        ["tt_head.py:54"],
        (
            T(
                (1, 100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-3.875,
                high=3.71875,
                mean=-0.004816,
                std=0.9979,
            ),
            (
                100,
                1,
                1,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_54",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:56 x1
    pytest.param(
        ["tt_head.py:56"],
        (
            T(
                (100, 1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.01428,
                std=1.005,
            ),
            (
                1,
                100,
                1,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_56",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:67 x1
    pytest.param(
        ["tt_head.py:67"],
        (
            T(
                (1, 256, 100, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            (
                1,
                1,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_67",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:230 x2
    pytest.param(
        ["tt_transformer.py:230"],
        (
            T(
                (10000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.78125,
                mean=0.0003394,
                std=1.0,
            ),
            (
                1,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_transformer_230",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:523 x2
    pytest.param(
        ["tt_head.py:523"],
        (
            T(
                (1, 300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.6171875,
                high=1.6953125,
                mean=0.03966,
                std=0.5136,
            ),
            (
                1,
                1,
                6,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_523",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:561 x2
    pytest.param(
        ["tt_head.py:561"],
        (
            T(
                (1, 300, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1344,
            ),
            (
                1,
                1,
                6,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_561",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:30 x12
    pytest.param(
        ["tt_lanenet.py:30"],
        (
            T(
                (1, 100, 1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.15625,
                mean=1.293,
                std=0.7661,
            ),
            (
                1,
                1,
                20,
                1,
            ),
        ),
        {},
        None,
        id="tt_lanenet_30",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:964 x2
    pytest.param(
        ["tt_head.py:964"],
        (
            T(
                (1, 1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.5256,
                std=0.6615,
            ),
            [1, 1800, 1, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_964",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:969 x2
    pytest.param(
        ["tt_head.py:969"],
        (
            T(
                (1, 1, 100, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.09814453125,
                high=0.8046875,
                mean=0.3432,
                std=0.1571,
            ),
            [1, 1800, 1, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_969",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:974 x2
    pytest.param(
        ["tt_head.py:974"],
        (
            T((1, 1, 100), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.L1_MEMORY_CONFIG, choices=[0.0, 1.0]),
            [1, 1800, 1],
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_974",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:164 x2
    pytest.param(
        ["tt_mha.py:164"],
        (
            T(
                (1800, 1, 1, 101),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-998244352.0, 0.0],
            ),
            (
                1,
                8,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_164",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:677 x2
    pytest.param(
        ["tt_head.py:677"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.59375,
                high=2.59375,
                mean=-0.0212,
                std=0.9867,
            ),
            (
                1,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_677",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:164 x2
    pytest.param(
        ["tt_mha.py:164"],
        (
            T((1, 1, 1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                1,
                8,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_164_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:164 x2
    pytest.param(
        ["tt_mha.py:164"],
        (
            T((1, 1, 1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                1,
                8,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_164_3",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:836 x2
    pytest.param(
        ["tt_head.py:836"],
        (
            T(
                (1, 1, 300, 6, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.322265625,
                high=0.263671875,
                mean=-0.01207,
                std=0.08393,
            ),
            (
                1,
                1,
                1,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_836",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:837 x2
    pytest.param(
        ["tt_head.py:837"],
        (
            T(
                (1, 1, 300, 6),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.4140625,
                high=0.296875,
                mean=-0.5091,
                std=0.2671,
            ),
            (
                1,
                1,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_837",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (100, 1),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
            (
                1,
                10,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_43",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (100, 1),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
            (
                1,
                72,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_43_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (50, 1),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=False,
            ),
            (
                1,
                4,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_43_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (50, 1),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=False,
            ),
            (
                1,
                40,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_43_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_repeat(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "repeat" in HOST_OPS or all(f"repeat@{site}" in HOST_OPS for site in sites):
        pytest.skip("repeat or all its call sites are in VAD_HOST_OPS")
    check_call("repeat", device, args, kwargs, device_error)
