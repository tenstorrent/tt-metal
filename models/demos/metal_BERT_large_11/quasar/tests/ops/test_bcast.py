# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``bcast`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_bcast.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/bert_model.py:85 x2
    pytest.param(
        ["bert_model.py:85"],
        (
            T(
                (7, 1, 384, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.21875,
                high=1.375,
                mean=-0.0152,
                std=0.1024,
            ),
            T(
                (1, 1, 32, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 0.000644683837890625, 0.000896453857421875],
            ),
            ttnn.BcastOpMath.ADD,
            ttnn.BcastOpDim.H,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="bert_model_85",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_bcast(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "bcast" in HOST_OPS or all(f"bcast@{site}" in HOST_OPS for site in sites):
        pytest.skip("bcast or all its call sites are in BERT_HOST_OPS")
    check_call("bcast", device, args, kwargs, device_error)
