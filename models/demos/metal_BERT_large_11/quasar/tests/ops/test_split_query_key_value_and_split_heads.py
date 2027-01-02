# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``split_query_key_value_and_split_heads`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_split_query_key_value_and_split_heads.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/mha.py:57 x2
    pytest.param(
        ["mha.py:57"],
        (
            T(
                (7, 384, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.5,
                high=8.5625,
                mean=-0.0091,
                std=0.82,
            ),
        ),
        {"num_heads": 16, "transpose_key": True, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="mha_57",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_split_query_key_value_and_split_heads(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "split_query_key_value_and_split_heads" in HOST_OPS or all(
        f"split_query_key_value_and_split_heads@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("split_query_key_value_and_split_heads or all its call sites are in BERT_HOST_OPS")
    check_call("split_query_key_value_and_split_heads", device, args, kwargs, device_error)
