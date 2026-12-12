# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.split_query_key_value_and_split_heads`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 19 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.split_query_key_value_and_split_heads"

CASES = [
    {
        "op": "ttnn.transformer.split_query_key_value_and_split_heads",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 384],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 1},
            "transpose_key": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": "",
        "id": "00_1x32x384_bf16_i-dram_7a3958",
        "kernel_key": ["NlpCreateHeadsDeviceOperation::Interleaved", "fused", "noT", "head_parallel@8x4"],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/blocks/attention.py:278"],
        },
    },
    {
        "op": "ttnn.transformer.split_query_key_value_and_split_heads",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1024, 384],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 1},
            "transpose_key": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": "",
        "id": "01_1x1024x384_bf16_i-dram_9f2904",
        "kernel_key": ["NlpCreateHeadsDeviceOperation::Interleaved", "fused", "noT", "seq_parallel@8x4"],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 11,
            "sources": ["models/tt_dit/blocks/attention.py:265", "models/tt_dit/models/vae/vae_wan2_1.py:234"],
        },
    },
    {
        "op": "ttnn.transformer.split_query_key_value_and_split_heads",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"num_heads": {"k": "lit", "v": 1}, "transpose_key": {"k": "lit", "v": True}},
        "outs": [],
        "notes": "",
        "id": "02_1x32x192_bf16_i-dram_0ce6f5",
        "kernel_key": ["NlpCreateHeadsDeviceOperation::Interleaved", "fused", "transposeK", "seq_parallel@8x4"],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 6,
            "sources": ["models/tt_dit/encoders/t5/model_t5.py:431"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_split_query_key_value_and_split_heads(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
