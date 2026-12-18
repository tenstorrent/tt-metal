# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``embedding`` call of BERT-Large (batch 7, BERT_NUM_LAYERS=1, 2 cores (BFLOAT8_B-SHARDED, which runs the DRAM plan there)), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/metal_BERT_large_11/quasar/tests/ops/test_embedding.py
"""

import pytest

import ttnn
from models.demos.metal_BERT_large_11.quasar.tests.ops.op_check import T, check_call
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:165 x2
    pytest.param(
        ["embeddings.py:165"],
        (
            T(
                (7, 1, 1, 384),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=23830,
                unique=False,
            ),
            T(
                (30522, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.58984375,
                high=1.140625,
                mean=-0.01944,
                std=0.04153,
            ),
        ),
        {
            "layout": ttnn.Layout.TILE,
            "embeddings_type": ttnn.EmbeddingsType.PADDED,
            "padding_idx": 0,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="embeddings_165",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:178 x2
    pytest.param(
        ["embeddings.py:178"],
        (
            T((7, 1, 1, 384), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0, 1]),
            T(
                (2, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=0.29296875,
                mean=-0.0008024,
                std=0.03837,
            ),
        ),
        {
            "layout": ttnn.Layout.TILE,
            "embeddings_type": ttnn.EmbeddingsType.BINARY,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="embeddings_178",
    ),
    # models/demos/metal_BERT_large_11/quasar/tt/embeddings.py:195 x2
    pytest.param(
        ["embeddings.py:195"],
        (
            T(
                (7, 1, 1, 384),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=383,
                unique=False,
            ),
            T(
                (512, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.4921875,
                high=1.0625,
                mean=1.987e-05,
                std=0.01662,
            ),
        ),
        {
            "layout": ttnn.Layout.TILE,
            "embeddings_type": ttnn.EmbeddingsType.GENERIC,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="embeddings_195",
    ),
]


@pytest.mark.parametrize("device_params", [{}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_embedding(device, sites, args, kwargs, device_error):
    # A call with a site not in BERT_HOST_OPS still runs on the device in the model.
    if "embedding" in HOST_OPS or all(f"embedding@{site}" in HOST_OPS for site in sites):
        pytest.skip("embedding or all its call sites are in BERT_HOST_OPS")
    check_call("embedding", device, args, kwargs, device_error)
