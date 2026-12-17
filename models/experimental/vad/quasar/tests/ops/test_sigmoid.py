# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``sigmoid`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_sigmoid.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_transformer.py:368 x2
    pytest.param(
        ["tt_transformer.py:368"],
        (
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7109375,
                high=1.7109375,
                mean=0.02272,
                std=0.5704,
            ),
        ),
        {},
        None,
        id="tt_transformer_368",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:486 x2, models/experimental/vad/quasar/tt/tt_transformer.py:382 x2
    pytest.param(
        ["tt_head.py:486", "tt_transformer.py:382"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.171875,
                high=3.328125,
                mean=0.09171,
                std=0.8016,
            ),
        ),
        {},
        None,
        id="tt_head_486",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:110 x2
    pytest.param(
        ["tt_decoder.py:110"],
        (
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.625,
                high=1.625,
                mean=0.04674,
                std=0.5713,
            ),
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="tt_decoder_110",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:222 x2
    pytest.param(
        ["tt_decoder.py:222"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-3.234375,
                high=3.296875,
                mean=0.01351,
                std=0.8005,
            ),
        ),
        {},
        None,
        id="tt_decoder_222",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:411 x2
    pytest.param(
        ["tt_head.py:411"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.6171875,
                high=1.5,
                mean=0.0458,
                std=0.5769,
            ),
        ),
        {},
        None,
        id="tt_head_411",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:413 x2
    pytest.param(
        ["tt_head.py:413"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.3515625,
                high=1.625,
                mean=0.04872,
                std=0.5608,
            ),
        ),
        {},
        None,
        id="tt_head_413",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:948 x2
    pytest.param(
        ["tt_head.py:948"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.09375,
                high=0.49609375,
                mean=-0.272,
                std=0.2997,
            ),
        ),
        {},
        None,
        id="tt_head_948",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1042 x2
    pytest.param(
        ["tt_head.py:1042"],
        (
            T(
                (1, 300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.296875,
                high=1.4296875,
                mean=0.1123,
                std=0.4455,
            ),
        ),
        {},
        None,
        id="tt_head_1042",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1042 x2
    pytest.param(
        ["tt_head.py:1042"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.09375,
                high=0.49609375,
                mean=-0.272,
                std=0.2997,
            ),
        ),
        {},
        None,
        id="tt_head_1042_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:26 x2
    pytest.param(
        ["tt_nms_free_coder.py:26"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.890625,
                high=1.4296875,
                mean=1.028,
                std=0.1223,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_26",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:26 x2
    pytest.param(
        ["tt_nms_free_coder.py:26"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.05908203125,
                high=0.49609375,
                mean=0.1962,
                std=0.1061,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_26_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_sigmoid(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "sigmoid" in HOST_OPS or all(f"sigmoid@{site}" in HOST_OPS for site in sites):
        pytest.skip("sigmoid or all its call sites are in VAD_HOST_OPS")
    check_call("sigmoid", device, args, kwargs, device_error)
