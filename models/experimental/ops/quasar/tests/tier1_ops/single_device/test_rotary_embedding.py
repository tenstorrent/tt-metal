# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.rotary_embedding`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 23 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.rotary_embedding"

CASES = [
    {
        "op": "ttnn.experimental.rotary_embedding",
        "models": ["gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {"memory_config": {"k": "lit", "v": None}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "test_layer_forward_decode rope path (rope_presliced? token_index) not fully reso"
            "lved; decode rotary pads dim2 to 32 then reshape+slice"
        ),
        "id": "00_1x1x2x256_bf16_i-dram_59c0d0",
        "kernel_key": ["RotaryEmbeddingProgramFactory", "multi_tile", "decode(token_idx)", "inI", "outI"],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 3,
            "sources": ["models/demos/gemma4/tt/attention/operations.py:235"],
        },
    },
    {
        "op": "ttnn.experimental.rotary_embedding",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": None},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("cos/sin precomputed host tables [1,1,128,128] replicated; token_index None (pref" "ill)"),
        "id": "01_1x1x64x128_bf16_i-dram_6c4b52",
        "kernel_key": ["RotaryEmbeddingProgramFactory", "multi_tile", "prefill", "inI", "outI"],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "z-image-turbo"],
            "merged_calls": 20,
            "sources": [
                "models/demos/gemma4/tt/attention/operations.py:235",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:408",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:455",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rotary_embedding(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
