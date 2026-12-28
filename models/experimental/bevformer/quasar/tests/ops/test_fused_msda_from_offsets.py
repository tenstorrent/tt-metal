# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``fused_msda_from_offsets`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_fused_msda_from_offsets.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:259 x1
    pytest.param(
        ["tt_ms_deformable_attention.py:259"],
        (
            T(
                (1, 8, 2500, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.25,
                high=6.875,
                mean=0.1021,
                std=1.449,
            ),
            T(
                (1, 40000, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0024999999441206455,
                high=0.9975000023841858,
                mean=0.5,
                std=0.2887,
            ),
            T(
                (1, 40000, 8, 16),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.375,
                high=7.59375,
                mean=0.04333,
                std=2.457,
            ),
            T(
                (1, 40000, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.2931877790833823e-12,
                high=1.0,
                mean=0.25,
                std=0.3565,
            ),
            [
                (
                    200,
                    200,
                ),
                (
                    200,
                    200,
                ),
            ],
        ),
        {
            "reference_mode": "pillar",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries": None,
            "num_valid_queries_tensor": T(
                (1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[40000]
            ),
            "value_layout": "head_major",
        },
        "fused_msda: num_valid_queries tensor must be UINT32, got DataType::INT32",
        id="tt_ms_deformable_attention_259",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:259 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:259"],
        (
            T(
                (6, 8, 964, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.25,
                high=10.3125,
                mean=0.1238,
                std=2.415,
            ),
            T(
                (6, 10016, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=8.5,
                mean=-0.3737,
                std=3.013,
            ),
            T(
                (6, 10016, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-14.4375,
                high=14.375,
                mean=-0.02778,
                std=4.612,
            ),
            T(
                (6, 10016, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=9.350478649139404e-07,
                high=0.96875,
                mean=0.03125,
                std=0.07102,
            ),
            [
                (
                    116,
                    200,
                ),
                (
                    58,
                    100,
                ),
                (
                    29,
                    50,
                ),
                (
                    15,
                    25,
                ),
            ],
        ),
        {
            "reference_mode": "pillar",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries": None,
            "num_valid_queries_tensor": T(
                (6,),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[6316, 7194, 7245, 7657, 7676, 9885],
            ),
            "value_layout": "head_major",
        },
        "fused_msda: num_valid_queries tensor must be UINT32, got DataType::INT32",
        id="tt_ms_deformable_attention_259_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:259 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:259"],
        (
            T(
                (1, 8, 1250, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.625,
                high=4.90625,
                mean=0.05484,
                std=0.9885,
            ),
            T(
                (1, 900, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007540086749941111,
                high=0.9877384901046753,
                mean=0.4968,
                std=0.2613,
            ),
            T(
                (1, 900, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.3125,
                high=20.0,
                mean=0.02531,
                std=2.743,
            ),
            T(
                (1, 900, 8, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2.4199485778808594e-05,
                high=0.9140625,
                mean=0.25,
                std=0.1437,
            ),
            [
                (
                    200,
                    200,
                )
            ],
        ),
        {
            "reference_mode": "pillar",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries": None,
            "num_valid_queries_tensor": T(
                (1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[900]
            ),
            "value_layout": "head_major",
        },
        "fused_msda: num_valid_queries tensor must be UINT32, got DataType::INT32",
        id="tt_ms_deformable_attention_259_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:259 x1
    pytest.param(
        ["tt_ms_deformable_attention.py:259"],
        (
            T(
                (1, 8, 2500, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.9375,
                high=6.59375,
                mean=-0.03686,
                std=1.246,
            ),
            T(
                (1, 40000, 2, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0024999999441206455,
                high=1.0139186382293701,
                mean=0.5077,
                std=0.2888,
            ),
            T(
                (1, 40000, 8, 16),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.03125,
                high=7.125,
                mean=0.03809,
                std=2.536,
            ),
            T(
                (1, 40000, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.4779288903810084e-11,
                high=1.0,
                mean=0.25,
                std=0.3406,
            ),
            [
                (
                    200,
                    200,
                ),
                (
                    200,
                    200,
                ),
            ],
        ),
        {
            "reference_mode": "level",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries": None,
            "num_valid_queries_tensor": T(
                (1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[40000]
            ),
            "value_layout": "head_major",
        },
        "fused_msda: num_valid_queries tensor must be UINT32, got DataType::INT32",
        id="tt_ms_deformable_attention_259_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_fused_msda_from_offsets(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "fused_msda_from_offsets" in HOST_OPS or all(f"fused_msda_from_offsets@{site}" in HOST_OPS for site in sites):
        pytest.skip("fused_msda_from_offsets or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("fused_msda_from_offsets", device, args, kwargs, device_error)
