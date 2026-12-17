# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``stack`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_stack.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_decoder.py:122 x2
    pytest.param(
        ["tt_decoder.py:122"],
        (
            [
                T(
                    (300, 1, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-3.984375,
                    high=4.1875,
                    mean=-3.112e-06,
                    std=1.0,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_decoder_122",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:123 x2
    pytest.param(
        ["tt_decoder.py:123"],
        (
            [
                T(
                    (1, 300, 3),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.L1_MEMORY_CONFIG,
                    low=0.1650390625,
                    high=0.8359375,
                    mean=0.5107,
                    std=0.1332,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_decoder_123",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:232 x2
    pytest.param(
        ["tt_decoder.py:232"],
        (
            [
                T(
                    (2000, 1, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-4.90625,
                    high=4.71875,
                    mean=-3.092e-06,
                    std=0.9999,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_decoder_232",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:233 x2
    pytest.param(
        ["tt_decoder.py:233"],
        (
            [
                T(
                    (1, 2000, 2),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.L1_MEMORY_CONFIG,
                    low=0.037841796875,
                    high=0.96484375,
                    mean=0.5045,
                    std=0.1725,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_decoder_233",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:662 x2
    pytest.param(
        ["tt_head.py:662"],
        (
            [
                T(
                    (1, 100, 3),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.L1_MEMORY_CONFIG,
                    low=-1.09375,
                    high=0.49609375,
                    mean=-0.272,
                    std=0.2997,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_662",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:663 x2
    pytest.param(
        ["tt_head.py:663"],
        (
            [
                T(
                    (1, 100, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.234375,
                    high=0.79296875,
                    mean=0.4746,
                    std=0.1224,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_663",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:664 x2
    pytest.param(
        ["tt_head.py:664"],
        (
            [
                T(
                    (1, 100, 20, 2),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.037841796875,
                    high=0.96484375,
                    mean=0.5045,
                    std=0.1725,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_664",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:666 x2
    pytest.param(
        ["tt_head.py:666"],
        (
            [
                T(
                    (1, 300, 10),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.L1_MEMORY_CONFIG,
                    low=-1.296875,
                    high=1.4296875,
                    mean=0.1123,
                    std=0.4455,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_666",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:667 x2
    pytest.param(
        ["tt_head.py:667"],
        (
            [
                T(
                    (1, 300, 10),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-18.0,
                    high=19.0,
                    mean=0.1031,
                    std=2.839,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_667",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:668 x2
    pytest.param(
        ["tt_head.py:668"],
        (
            [
                T(
                    (1, 300, 6, 12),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.322265625,
                    high=0.263671875,
                    mean=-0.01207,
                    std=0.08393,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_668",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:669 x2
    pytest.param(
        ["tt_head.py:669"],
        (
            [
                T(
                    (1, 300, 6),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-1.4140625,
                    high=0.296875,
                    mean=-0.5091,
                    std=0.2671,
                )
            ],
        ),
        {"dim": 0},
        None,
        id="tt_head_669",
    ),
    # models/experimental/vad/quasar/tt/tt_encoder.py:180 x1
    pytest.param(
        ["tt_encoder.py:180"],
        (
            [
                T(
                    (1, 10000, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-4.28125,
                    high=5.03125,
                    mean=2.091e-06,
                    std=0.9656,
                ),
                T(
                    (1, 10000, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-5.625,
                    high=7.4375,
                    mean=0.001405,
                    std=1.415,
                ),
            ],
            1,
        ),
        {},
        None,
        id="tt_encoder_180",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_stack(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "stack" in HOST_OPS or all(f"stack@{site}" in HOST_OPS for site in sites):
        pytest.skip("stack or all its call sites are in VAD_HOST_OPS")
    check_call("stack", device, args, kwargs, device_error)
