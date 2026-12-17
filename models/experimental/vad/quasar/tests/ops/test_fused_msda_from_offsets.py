# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``fused_msda_from_offsets`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_fused_msda_from_offsets.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_utils.py:77 x2
    pytest.param(
        ["tt_utils.py:77"],
        (
            T(
                (1, 20000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=3.6875,
                mean=-0.08385,
                std=0.8255,
            ),
            T(
                (1, 10000, 2, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.004999999888241291,
                high=0.9950000047683716,
                mean=0.5,
                std=0.2887,
            ),
            T(
                (1, 10000, 8, 16),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.03125,
                mean=-0.05744,
                std=2.569,
            ),
            T(
                (1, 10000, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00151824951171875,
                high=0.97265625,
                mean=0.25,
                std=0.1661,
            ),
            [
                (
                    100,
                    100,
                ),
                (
                    100,
                    100,
                ),
            ],
        ),
        {
            "reference_mode": "level",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries_tensor": T(
                (1,), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[10000]
            ),
        },
        None,
        id="tt_utils_77",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:77 x2
    pytest.param(
        ["tt_utils.py:77"],
        (
            T(
                (6, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.71875,
                high=4.75,
                mean=0.07297,
                std=1.329,
            ),
            T(
                (6, 3072, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.2365,
                std=3.946,
            ),
            T(
                (6, 3072, 8, 16),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.01528,
                std=4.428,
            ),
            T(
                (6, 3072, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.69921875,
                mean=0.125,
                std=0.06498,
            ),
            [
                (
                    12,
                    20,
                )
            ],
        ),
        {
            "reference_mode": "pillar",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries_tensor": T(
                (6,), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[954, 1439, 3040]
            ),
        },
        None,
        id="tt_utils_77_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:77 x2
    pytest.param(
        ["tt_utils.py:77"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5,
                high=2.828125,
                mean=-0.01422,
                std=0.5707,
            ),
            T(
                (1, 300, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
            T(
                (1, 300, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.78125,
                high=6.96875,
                mean=-0.007251,
                std=2.504,
            ),
            T(
                (1, 300, 8, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0059814453125,
                high=0.94921875,
                mean=0.25,
                std=0.16,
            ),
            [
                (
                    100,
                    100,
                )
            ],
        ),
        {
            "reference_mode": "level",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries_tensor": T(
                (1,), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[300]
            ),
        },
        None,
        id="tt_utils_77_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:77 x2
    pytest.param(
        ["tt_utils.py:77"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5,
                high=2.65625,
                mean=0.005487,
                std=0.5662,
            ),
            T(
                (1, 2000, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
            T(
                (1, 2000, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.46875,
                mean=-0.01748,
                std=2.608,
            ),
            T(
                (1, 2000, 8, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0010833740234375,
                high=0.984375,
                mean=0.25,
                std=0.1863,
            ),
            [
                (
                    100,
                    100,
                )
            ],
        ),
        {
            "reference_mode": "level",
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "num_valid_queries_tensor": T(
                (1,), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[2000]
            ),
        },
        None,
        id="tt_utils_77_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_fused_msda_from_offsets(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "fused_msda_from_offsets" in HOST_OPS or all(f"fused_msda_from_offsets@{site}" in HOST_OPS for site in sites):
        pytest.skip("fused_msda_from_offsets or all its call sites are in VAD_HOST_OPS")
    check_call("fused_msda_from_offsets", device, args, kwargs, device_error)
