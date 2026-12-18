# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.sharded_to_interleaved`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 49 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.sharded_to_interleaved"

CASES = [
    {
        "op": "ttnn.sharded_to_interleaved",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x64x64_bf16_i-dram_8972c3",
        "kernel_key": ["ttnn.sharded_to_interleaved", "FATAL", "s2i_input_not_L1_legacy"],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 2,
            "sources": ["models/demos/blackhole/qwen36/tt/attention/tp.py"],
        },
    },
    {
        "op": "ttnn.sharded_to_interleaved",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("k heads to interleaved L1 | shrink: shapes reduced, key-preserving (outs dropped" "; recompute)"),
        "id": "01_1x1x33x64_bf16_hs-l1_03a2d5",
        "kernel_key": ["ttnn.sharded_to_interleaved", "ShardedToInterleaved", "HS-L1", "TILE", ""],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b", "whisper"],
            "merged_calls": 18,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:895",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:919",
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
            ],
        },
    },
    {
        "op": "ttnn.sharded_to_interleaved",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [33, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "02_33x64_bf16_ws-l1_b24e1b",
        "kernel_key": ["ttnn.sharded_to_interleaved", "ShardedToInterleaved", "WS-L1", "TILE", ""],
        "covers": {
            "models": [
                "deepseek-v3",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 29,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:156",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:374",
                "models/demos/gemma4/tt/attention/operations.py:917",
                "models/demos/gemma4/tt/rms_norm.py:167",
                "models/demos/llama3_70b_galaxy/tt/lm_head.py:190",
                "... +4 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sharded_to_interleaved(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
