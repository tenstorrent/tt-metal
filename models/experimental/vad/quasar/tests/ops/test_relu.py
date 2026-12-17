# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``relu`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_relu.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_bottleneck.py:73 x6
    pytest.param(
        ["tt_bottleneck.py:73"],
        (
            T(
                (1, 1, 92160, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6015625,
                high=0.65625,
                mean=-0.009282,
                std=0.2049,
            ),
        ),
        {},
        None,
        id="tt_bottleneck_73",
    ),
    # models/experimental/vad/quasar/tt/tt_bottleneck.py:73 x6
    pytest.param(
        ["tt_bottleneck.py:73"],
        (
            T(
                (1, 1, 23040, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.75,
                high=1.234375,
                mean=0.01578,
                std=0.2704,
            ),
        ),
        {},
        None,
        id="tt_bottleneck_73_2",
    ),
    # models/experimental/vad/quasar/tt/tt_bottleneck.py:73 x6
    pytest.param(
        ["tt_bottleneck.py:73"],
        (
            T(
                (1, 1, 5760, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.9765625,
                high=1.9296875,
                mean=0.004454,
                std=0.3195,
            ),
        ),
        {},
        None,
        id="tt_bottleneck_73_3",
    ),
    # models/experimental/vad/quasar/tt/tt_bottleneck.py:73 x6
    pytest.param(
        ["tt_bottleneck.py:73"],
        (
            T(
                (1, 1, 1440, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3359375,
                high=1.7734375,
                mean=-0.005182,
                std=0.3308,
            ),
        ),
        {},
        None,
        id="tt_bottleneck_73_4",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:251 x2
    pytest.param(
        ["tt_transformer.py:251"],
        (
            T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.359375,
                high=1.515625,
                mean=0.05714,
                std=0.5923,
            ),
        ),
        {},
        None,
        id="tt_transformer_251",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:253 x2
    pytest.param(
        ["tt_transformer.py:253"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.62109375,
                high=0.828125,
                mean=0.01462,
                std=0.2538,
            ),
        ),
        {},
        None,
        id="tt_transformer_253",
    ),
    # models/experimental/vad/quasar/tt/tt_ffn.py:28 x2
    pytest.param(
        ["tt_ffn.py:28"],
        (
            T(
                (1, 10000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.625,
                high=2.609375,
                mean=-0.03144,
                std=0.57,
            ),
        ),
        {},
        None,
        id="tt_ffn_28",
    ),
    # models/experimental/vad/quasar/tt/tt_ffn.py:28 x2
    pytest.param(
        ["tt_ffn.py:28"],
        (
            T(
                (300, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.796875,
                high=2.578125,
                mean=0.001206,
                std=0.5782,
            ),
        ),
        {},
        None,
        id="tt_ffn_28_2",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:96 x4
    pytest.param(
        ["tt_decoder.py:96"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-2.46875,
                high=2.484375,
                mean=-0.0002623,
                std=0.5808,
            ),
        ),
        {},
        None,
        id="tt_decoder_96",
    ),
    # models/experimental/vad/quasar/tt/tt_ffn.py:28 x2
    pytest.param(
        ["tt_ffn.py:28"],
        (
            T(
                (2000, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.984375,
                high=2.609375,
                mean=0.004853,
                std=0.5788,
            ),
        ),
        {},
        None,
        id="tt_ffn_28_3",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:211 x4, models/experimental/vad/quasar/tt/tt_head.py:480 x4
    pytest.param(
        ["tt_decoder.py:211", "tt_head.py:480"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.359375,
                mean=-0.002074,
                std=0.5807,
            ),
        ),
        {},
        None,
        id="tt_decoder_211",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:393 x4, models/experimental/vad/quasar/tt/tt_head.py:408 x4, models/experimental/vad/quasar/tt/tt_head.py:705 x2
    pytest.param(
        ["tt_head.py:393", "tt_head.py:408", "tt_head.py:705"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.5,
                mean=-1.21e-05,
                std=0.9998,
            ),
        ),
        {},
        None,
        id="tt_head_393",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:466 x4
    pytest.param(
        ["tt_head.py:466"],
        (
            T(
                (1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.890625,
                mean=1.07e-05,
                std=0.9997,
            ),
        ),
        {},
        None,
        id="tt_head_466",
    ),
    # models/experimental/vad/quasar/tt/tt_ffn.py:28 x2
    pytest.param(
        ["tt_ffn.py:28"],
        (
            T(
                (1800, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.65625,
                high=2.6875,
                mean=0.02578,
                std=0.5815,
            ),
        ),
        {},
        None,
        id="tt_ffn_28_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mlp.py:28 x12
    pytest.param(
        ["tt_mlp.py:28"],
        (
            T(
                (1, 100, 20, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.15625,
                mean=-5.483e-06,
                std=0.9999,
            ),
        ),
        {},
        None,
        id="tt_mlp_28",
    ),
    # models/experimental/vad/quasar/tt/tt_ffn.py:28 x2
    pytest.param(
        ["tt_ffn.py:28"],
        (
            T(
                (1, 1800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.703125,
                high=2.96875,
                mean=-0.02294,
                std=0.5835,
            ),
        ),
        {},
        None,
        id="tt_ffn_28_5",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:639 x4, models/experimental/vad/quasar/tt/tt_head.py:657 x4
    pytest.param(
        ["tt_head.py:639", "tt_head.py:657"],
        (
            T(
                (1, 300, 6, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.65625,
                mean=0.004532,
                std=0.5805,
            ),
        ),
        {},
        None,
        id="tt_head_639",
    ),
    # models/experimental/vad/quasar/tt/tt_ffn.py:28 x4
    pytest.param(
        ["tt_ffn.py:28"],
        (
            T(
                (1, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7578125,
                high=1.984375,
                mean=0.01252,
                std=0.5958,
            ),
        ),
        {},
        None,
        id="tt_ffn_28_6",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:827 x4
    pytest.param(
        ["tt_head.py:827"],
        (
            T(
                (1, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.8359375,
                high=1.3984375,
                mean=0.05561,
                std=0.5632,
            ),
        ),
        {},
        None,
        id="tt_head_827",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_relu(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "relu" in HOST_OPS or all(f"relu@{site}" in HOST_OPS for site in sites):
        pytest.skip("relu or all its call sites are in VAD_HOST_OPS")
    check_call("relu", device, args, kwargs, device_error)
