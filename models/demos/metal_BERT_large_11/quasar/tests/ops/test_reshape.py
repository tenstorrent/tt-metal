# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_reshape.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:173 x2, models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:202 x2, models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:211 x2
    pytest.param(
        ["embeddings.py:173", "embeddings.py:202", "embeddings.py:211"],
        (
            T(
                (7, 384, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.49609375,
                high=1.046875,
                mean=-0.01348,
                std=0.03429,
            ),
            [7, 1, 384, 1024],
        ),
        {},
        None,
        id="embeddings_173",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/mha.py:58 x2
    pytest.param(
        ["mha.py:58"],
        (
            T(
                (7, 1, 384, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.5,
                high=8.5625,
                mean=-0.0091,
                std=0.82,
            ),
            (
                7,
                384,
                3072,
            ),
        ),
        {},
        None,
        id="mha_58",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/mha.py:105 x2
    pytest.param(
        ["mha.py:105"],
        (
            T(
                (7, 16, 384, 384),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-142.0,
                high=96.0,
                mean=-2.233,
                std=15.82,
            ),
            (
                7,
                1,
                6144,
                384,
            ),
        ),
        {},
        None,
        id="mha_105",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/mha.py:109 x2
    pytest.param(
        ["mha.py:109"],
        (
            T(
                (7, 1, 6144, 384),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0,
                mean=0.002603,
                std=0.01977,
            ),
            ttnn.Shape([7, 16, 384, 384]),
        ),
        {},
        None,
        id="mha_109",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "reshape" in HOST_OPS or all(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or all its call sites are in BERT_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
