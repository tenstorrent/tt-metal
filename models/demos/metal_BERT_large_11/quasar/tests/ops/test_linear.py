# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/custom_matmuls.py:65 x2
    pytest.param(
        ["custom_matmuls.py:65"],
        (
            T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.421875,
                high=5.4375,
                mean=-0.04122,
                std=0.5071,
            ),
            T(
                (1, 1, 1024, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.625,
                high=0.71484375,
                mean=9.61e-06,
                std=0.03232,
            ),
        ),
        {
            "bias": T(
                (1, 1, 1, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.66796875,
                high=0.703125,
                mean=-0.001192,
                std=0.1034,
            ),
            "program_config": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
        },
        None,
        id="custom_matmuls_65",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/custom_matmuls.py:175 x2
    pytest.param(
        ["custom_matmuls.py:175"],
        (
            T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.34375,
                high=2.765625,
                mean=0.0001316,
                std=0.1269,
            ),
            T(
                (1, 1, 1024, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=0.578125,
                mean=-1.123e-05,
                std=0.02519,
            ),
        ),
        {
            "bias": T(
                (1, 1, 1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.51953125,
                high=0.70703125,
                mean=-0.003476,
                std=0.05269,
            ),
            "program_config": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
        },
        None,
        id="custom_matmuls_175",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/custom_matmuls.py:111 x2
    pytest.param(
        ["custom_matmuls.py:111"],
        (
            T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.875,
                high=113.5,
                mean=-0.004293,
                std=1.254,
            ),
            T(
                (1, 1, 1024, 4096),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.390625,
                high=0.41015625,
                mean=6.191e-05,
                std=0.03484,
            ),
        ),
        {
            "bias": T(
                (1, 1, 1, 4096),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2119140625,
                high=0.1923828125,
                mean=-0.06976,
                std=0.02101,
            ),
            "program_config": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
        },
        None,
        id="custom_matmuls_111",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/custom_matmuls.py:146 x2
    pytest.param(
        ["custom_matmuls.py:146"],
        (
            T(
                (7, 1, 384, 4096),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.166015625,
                high=10.0,
                mean=0.01965,
                std=0.2741,
            ),
            T(
                (1, 1, 4096, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.65234375,
                high=2.8125,
                mean=-1.589e-05,
                std=0.03204,
            ),
        ),
        {
            "bias": T(
                (1, 1, 1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.146484375,
                high=0.099609375,
                mean=-0.0007934,
                std=0.02673,
            ),
            "program_config": None,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
        },
        None,
        id="custom_matmuls_146",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in BERT_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
