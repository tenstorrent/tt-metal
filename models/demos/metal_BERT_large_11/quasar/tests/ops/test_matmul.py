# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``matmul`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_matmul.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/custom_matmuls.py:203 x2
    pytest.param(
        ["custom_matmuls.py:203"],
        (
            T(
                (7, 16, 384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.03125,
                high=8.5625,
                mean=-0.02186,
                std=0.9433,
            ),
            T(
                (7, 16, 64, 384),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.5,
                high=8.125,
                mean=7.082e-05,
                std=0.967,
            ),
        ),
        {"program_config": None, "memory_config": ttnn.DRAM_MEMORY_CONFIG, "dtype": ttnn.DataType.BFLOAT16},
        None,
        id="custom_matmuls_203",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/custom_matmuls.py:230 x2
    pytest.param(
        ["custom_matmuls.py:230"],
        (
            T(
                (7, 16, 384, 384),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0,
                mean=0.002603,
                std=0.01977,
            ),
            T(
                (7, 16, 384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.0625,
                high=3.640625,
                mean=-0.005508,
                std=0.4382,
            ),
        ),
        {"program_config": None, "memory_config": ttnn.DRAM_MEMORY_CONFIG, "dtype": ttnn.DataType.BFLOAT16},
        None,
        id="custom_matmuls_230",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/bert_model.py:84 x2
    pytest.param(
        ["bert_model.py:84"],
        (
            T(
                (7, 1, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.09375,
                high=12.5625,
                mean=0.03068,
                std=0.6685,
            ),
            T(
                (1, 1, 1024, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06982421875,
                high=0.07275390625,
                mean=-1.824e-05,
                std=0.005293,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="bert_model_84",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_matmul(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "matmul" in HOST_OPS or all(f"matmul@{site}" in HOST_OPS for site in sites):
        pytest.skip("matmul or all its call sites are in BERT_HOST_OPS")
    check_call("matmul", device, args, kwargs, device_error)
