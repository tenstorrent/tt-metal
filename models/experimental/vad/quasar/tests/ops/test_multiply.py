# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``multiply`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_multiply.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_temporal_self_attention.py:64 x1
    pytest.param(
        ["tt_temporal_self_attention.py:64"],
        (
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0001837,
                std=0.03612,
            ),
            0.5,
        ),
        {},
        None,
        id="tt_temporal_self_attention_64",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:290 x1
    pytest.param(
        ["tt_head.py:290"],
        (
            T(
                (100,),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=True,
            ),
            20,
        ),
        {},
        "ttnn.experimental.quasar binary op MUL is not supported for a DataType::UINT32 Layout::TILE, b a scalar, broadcast NONE",
        id="tt_head_290",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:146 x8, models/experimental/vad/quasar/tt/tt_point_sampling.py:147 x4
    pytest.param(
        ["tt_point_sampling.py:146", "tt_point_sampling.py:147"],
        (
            T(
                (1, 1, 400, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-14.850000381469727,
                high=14.850000381469727,
                mean=1.907e-08,
                std=8.66,
            ),
            T(
                (1, 6, 1, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-500.0,
                high=548.9168701171875,
                mean=19.3,
                std=308.0,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_point_sampling_146",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:262 x2
    pytest.param(
        ["tt_transformer.py:262"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.7265625,
                high=4.6875,
                mean=-0.000117,
                std=1.002,
            ),
            True,
        ),
        {},
        None,
        id="tt_transformer_262",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:145 x2
    pytest.param(
        ["tt_mha.py:145"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.25,
                mean=0.006766,
                std=0.9961,
            ),
            0.1767766952966369,
        ),
        {},
        None,
        id="tt_mha_145",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:145 x2
    pytest.param(
        ["tt_mha.py:145"],
        (
            T(
                (8, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.625,
                high=7.1875,
                mean=-0.008545,
                std=1.399,
            ),
            0.1767766952966369,
        ),
        {},
        None,
        id="tt_mha_145_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:420 x2
    pytest.param(
        ["tt_head.py:420"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5033,
                std=0.1368,
            ),
            30.0,
        ),
        {},
        None,
        id="tt_head_420",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:423 x2
    pytest.param(
        ["tt_head.py:423"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.201171875,
                high=0.81640625,
                mean=0.5181,
                std=0.1317,
            ),
            60.0,
        ),
        {},
        None,
        id="tt_head_423",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:425 x2
    pytest.param(
        ["tt_head.py:425"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.2060546875,
                high=0.8359375,
                mean=0.5108,
                std=0.1309,
            ),
            4.0,
        ),
        {},
        None,
        id="tt_head_425",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:145 x2
    pytest.param(
        ["tt_mha.py:145"],
        (
            T(
                (8, 1800, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.25,
                mean=-0.05067,
                std=1.071,
            ),
            0.1767766952966369,
        ),
        {},
        None,
        id="tt_mha_145_3",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:751 x2, models/experimental/vad/quasar/tt/tt_head.py:934 x2
    pytest.param(
        ["tt_head.py:751", "tt_head.py:934"],
        (
            T(
                (1, 100, 20),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.26171875,
                high=1.25,
                mean=0.7351,
                std=0.1653,
            ),
            -1,
        ),
        {},
        None,
        id="tt_head_751",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:145 x2
    pytest.param(
        ["tt_mha.py:145"],
        (
            T(
                (14400, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.40625,
                high=3.28125,
                mean=-0.009474,
                std=0.7735,
            ),
            0.1767766952966369,
        ),
        {},
        None,
        id="tt_mha_145_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:163 x2
    pytest.param(
        ["tt_mha.py:163"],
        (
            T((1, 181800), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            -1000000000.0,
        ),
        {},
        None,
        id="tt_mha_163",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:145 x4
    pytest.param(
        ["tt_mha.py:145"],
        (
            T(
                (8, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.21875,
                high=2.15625,
                mean=0.04526,
                std=0.7107,
            ),
            0.1767766952966369,
        ),
        {},
        None,
        id="tt_mha_145_5",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:163 x2
    pytest.param(
        ["tt_mha.py:163"],
        (
            T((1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            -1000000000.0,
        ),
        {},
        None,
        id="tt_mha_163_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:163 x2
    pytest.param(
        ["tt_mha.py:163"],
        (
            T((1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            -1000000000.0,
        ),
        {},
        None,
        id="tt_mha_163_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:91 x2
    pytest.param(
        ["tt_nms_free_coder.py:91"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.9198946952819824,
                high=1.3456470966339111,
                mean=1.113,
                std=0.06795,
            ),
            0.5,
        ),
        {},
        None,
        id="tt_nms_free_coder_91",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:123 x4
    pytest.param(
        ["tt_nms_free_coder.py:123"],
        (
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.447265625,
                high=0.65625,
                mean=0.6077,
                std=0.04685,
            ),
            0.5,
        ),
        {},
        None,
        id="tt_nms_free_coder_123",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:130 x4
    pytest.param(
        ["tt_nms_free_coder.py:130"],
        (
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0400390625,
                high=0.26953125,
                mean=0.1233,
                std=0.04813,
            ),
            30.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_130",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:130 x4
    pytest.param(
        ["tt_nms_free_coder.py:130"],
        (
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1279296875,
                high=0.580078125,
                mean=0.3268,
                std=0.111,
            ),
            60.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_130_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:138 x2
    pytest.param(
        ["tt_nms_free_coder.py:138"],
        (
            T(
                (1, 50, 20, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.88671875,
                mean=0.5024,
                std=0.1724,
            ),
            30.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_138",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:139 x2
    pytest.param(
        ["tt_nms_free_coder.py:139"],
        (
            T(
                (1, 50, 20, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1279296875,
                high=0.87109375,
                mean=0.4869,
                std=0.1547,
            ),
            60.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_139",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:210 x1
    pytest.param(
        ["tt_transformer.py:210"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=5.03125,
                mean=2.606e-06,
                std=0.9999,
            ),
            T((1, 10000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_transformer_210",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_multiply(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "multiply" in HOST_OPS or all(f"multiply@{site}" in HOST_OPS for site in sites):
        pytest.skip("multiply or all its call sites are in VAD_HOST_OPS")
    check_call("multiply", device, args, kwargs, device_error)
