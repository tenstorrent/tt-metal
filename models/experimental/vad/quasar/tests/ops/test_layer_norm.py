# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``layer_norm`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_layer_norm.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_transformer.py:255 x2
    pytest.param(
        ["tt_transformer.py:255"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.828125,
                mean=0.1112,
                std=0.1535,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_transformer_255",
    ),
    # models/experimental/vad/quasar/tt/tt_encoder.py:334 x6
    pytest.param(
        ["tt_encoder.py:334"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.125,
                high=8.1875,
                mean=-0.007782,
                std=1.446,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_encoder_334",
    ),
    # models/experimental/vad/quasar/tt/tt_base_transformer_layer.py:168 x6
    pytest.param(
        ["tt_base_transformer_layer.py:168"],
        (
            T(
                (300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.5,
                mean=-0.004772,
                std=0.9991,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_base_transformer_layer_168",
    ),
    # models/experimental/vad/quasar/tt/tt_base_transformer_layer.py:168 x6
    pytest.param(
        ["tt_base_transformer_layer.py:168"],
        (
            T(
                (2000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.65625,
                high=6.75,
                mean=0.002622,
                std=1.418,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_base_transformer_layer_168_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:390 x4, models/experimental/vad/quasar/tt/tt_head.py:699 x2
    pytest.param(
        ["tt_head.py:390", "tt_head.py:699"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.34375,
                high=2.734375,
                mean=0.003262,
                std=0.5792,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_head_390",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:462 x4
    pytest.param(
        ["tt_head.py:462"],
        (
            T(
                (1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.703125,
                high=1.8203125,
                mean=0.004464,
                std=0.4313,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_head_462",
    ),
    # models/experimental/vad/quasar/tt/tt_base_transformer_layer.py:168 x4
    pytest.param(
        ["tt_base_transformer_layer.py:168"],
        (
            T(
                (1800, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.375,
                high=6.1875,
                mean=0.02256,
                std=1.449,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_base_transformer_layer_168_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mlp.py:22 x12
    pytest.param(
        ["tt_mlp.py:22"],
        (
            T(
                (1, 100, 20, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.671875,
                high=2.328125,
                mean=-0.005497,
                std=0.5694,
            ),
        ),
        {
            "weight": T((1, 128), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 128), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_mlp_22",
    ),
    # models/experimental/vad/quasar/tt/tt_base_transformer_layer.py:168 x4
    pytest.param(
        ["tt_base_transformer_layer.py:168"],
        (
            T(
                (1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5,
                high=4.84375,
                mean=0.009037,
                std=1.028,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_base_transformer_layer_168_4",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:653 x4
    pytest.param(
        ["tt_head.py:653"],
        (
            T(
                (1, 300, 6, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5625,
                high=2.71875,
                mean=0.009537,
                std=0.5715,
            ),
        ),
        {
            "weight": T((1, 512), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 512), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_head_653",
    ),
    # models/experimental/vad/quasar/tt/tt_base_transformer_layer.py:168 x8
    pytest.param(
        ["tt_base_transformer_layer.py:168"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.765625,
                high=2.6875,
                mean=-0.01194,
                std=1.012,
            ),
        ),
        {
            "weight": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            "bias": T((1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
        },
        None,
        id="tt_base_transformer_layer_168_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_layer_norm(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "layer_norm" in HOST_OPS or all(f"layer_norm@{site}" in HOST_OPS for site in sites):
        pytest.skip("layer_norm or all its call sites are in VAD_HOST_OPS")
    check_call("layer_norm", device, args, kwargs, device_error)
