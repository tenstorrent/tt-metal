# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.rotary_embedding_hf`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 60 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, llama3.1-8b, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v,
qwen3.6-27b, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.rotary_embedding_hf"

CASES = [
    {
        "op": "ttnn.experimental.rotary_embedding_hf",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_decode_mode": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "00_1x1x1x64_bf16_i-dram_ddff33",
        "kernel_key": ["RotaryEmbeddingHfMultiCore", "inI", "outI"],
        "covers": {
            "models": [
                "llama3.1-8b",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 44,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/rope_tp.py",
                "models/tt_dit/encoders/gemma/model_gemma.py:253",
                "models/ttt_compat/tt/attention.py:847",
                "models/ttt_compat/tt/attention.py:857",
            ],
        },
    },
    {
        "op": "ttnn.experimental.rotary_embedding_hf",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 1}},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 1}},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 1}},
            },
        ],
        "kwargs": {"is_decode_mode": {"k": "lit", "v": True}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 1}},
            }
        ],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row) | shrink: no smaller config found that prese"
            "rves the key; kept original (fits 8x4)"
        ),
        "id": "01_1x1x2x32_bf16_hs-l1_11743e",
        "kernel_key": ["RotaryEmbeddingHfMultiCoreSharded", "inSh", "outSh"],
        "covers": {
            "models": ["dit-encoders", "llama3.1-8b"],
            "merged_calls": 16,
            "sources": [
                "models/tt_dit/encoders/transformer.py:1140",
                "models/ttt_compat/tt/attention.py:810",
                "models/ttt_compat/tt/attention.py:816",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rotary_embedding_hf(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
