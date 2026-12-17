# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``squeeze`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_squeeze.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_mha.py:51 x6
    pytest.param(
        ["tt_mha.py:51"],
        (
            T((1, 768), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            0,
        ),
        {},
        None,
        id="tt_mha_51",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:180 x3, models/experimental/vad/quasar/tt/tt_vad.py:319 x2
    pytest.param(
        ["tt_vad.py:180", "tt_vad.py:319"],
        (
            T(
                (1, 6, 3, 384, 640),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.03125,
                mean=-0.0001643,
                std=0.9997,
            ),
            0,
        ),
        {},
        None,
        id="tt_vad_180",
    ),
    # models/experimental/vad/quasar/tt/tt_fpn.py:33 x3
    pytest.param(
        ["tt_fpn.py:33"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            0,
        ),
        {},
        None,
        id="tt_fpn_33",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:377 x2, models/experimental/vad/quasar/tt/tt_head.py:398 x2, models/experimental/vad/quasar/tt/tt_head.py:506 x2
    pytest.param(
        ["tt_head.py:377", "tt_head.py:398", "tt_head.py:506"],
        (
            T(
                (1, 1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.984375,
                high=4.1875,
                mean=-3.112e-06,
                std=1.0,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_377",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:447 x2, models/experimental/vad/quasar/tt/tt_head.py:471 x2, models/experimental/vad/quasar/tt/tt_head.py:567 x2, models/experimental/vad/quasar/tt/tt_head.py:735 x2
    pytest.param(
        ["tt_head.py:447", "tt_head.py:471", "tt_head.py:567", "tt_head.py:735"],
        (
            T(
                (1, 1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.90625,
                high=4.71875,
                mean=-3.092e-06,
                std=0.9999,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_447",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:744 x2, models/experimental/vad/quasar/tt/tt_head.py:745 x2, models/experimental/vad/quasar/tt/tt_head.py:853 x2, models/experimental/vad/quasar/tt/tt_head.py:854 x2, models/experimental/vad/quasar/tt/tt_head.py:927 x2, models/experimental/vad/quasar/tt/tt_head.py:928 x2
    pytest.param(
        ["tt_head.py:744", "tt_head.py:745", "tt_head.py:853", "tt_head.py:854", "tt_head.py:927", "tt_head.py:928"],
        (
            T(
                (1, 100, 20, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1279296875,
                high=0.91015625,
                mean=0.5183,
                std=0.1568,
            ),
            3,
        ),
        {},
        None,
        id="tt_head_744",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:858 x2, models/experimental/vad/quasar/tt/tt_head.py:859 x2, models/experimental/vad/quasar/tt/tt_head.py:860 x2, models/experimental/vad/quasar/tt/tt_head.py:861 x2
    pytest.param(
        ["tt_head.py:858", "tt_head.py:859", "tt_head.py:860", "tt_head.py:861"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.55859375,
                mean=0.1239,
                std=0.07346,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_858",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:27 x12
    pytest.param(
        ["tt_lanenet.py:27"],
        (
            T(
                (1, 100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.15625,
                mean=1.293,
                std=0.7661,
            ),
            0,
        ),
        {},
        None,
        id="tt_lanenet_27",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:33 x4
    pytest.param(
        ["tt_lanenet.py:33"],
        (
            T(
                (1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.5256,
                std=0.6615,
            ),
            0,
        ),
        {},
        None,
        id="tt_lanenet_33",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:949 x2
    pytest.param(
        ["tt_head.py:949"],
        (
            T(
                (1, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.369140625,
                high=0.62109375,
                mean=0.5001,
                std=0.05348,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_949",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1000 x2, models/experimental/vad/quasar/tt/tt_head.py:1001 x2
    pytest.param(
        ["tt_head.py:1000", "tt_head.py:1001"],
        (
            T(
                (1, 1800, 100, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.71875,
                high=0.392578125,
                mean=-0.271,
                std=0.1644,
            ),
            3,
        ),
        {},
        None,
        id="tt_head_1000",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:659 x2
    pytest.param(
        ["tt_head.py:659"],
        (
            T(
                (1, 300, 6, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.4140625,
                high=0.296875,
                mean=-0.5091,
                std=0.2671,
            ),
            -1,
        ),
        {},
        None,
        id="tt_head_659",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:684 x2
    pytest.param(
        ["tt_head.py:684"],
        (
            T(
                (1, 1, 300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.296875,
                high=1.4296875,
                mean=0.1123,
                std=0.4455,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_684",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1045 x2
    pytest.param(
        ["tt_head.py:1045"],
        (
            T(
                (1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.58984375,
                high=0.80859375,
                mean=0.6881,
                std=0.04364,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_1045",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:740 x2
    pytest.param(
        ["tt_head.py:740"],
        (
            T(
                (1, 1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.09375,
                high=0.49609375,
                mean=-0.272,
                std=0.2997,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_740",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1045 x2
    pytest.param(
        ["tt_head.py:1045"],
        (
            T(
                (1, 100),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.369140625,
                high=0.62109375,
                mean=0.5001,
                std=0.05348,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_1045_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_squeeze(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "squeeze" in HOST_OPS or all(f"squeeze@{site}" in HOST_OPS for site in sites):
        pytest.skip("squeeze or all its call sites are in VAD_HOST_OPS")
    check_call("squeeze", device, args, kwargs, device_error)
