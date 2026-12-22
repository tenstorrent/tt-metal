# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.nlp_create_qkv_heads_decode`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 34 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.nlp_create_qkv_heads_decode"

CASES = [
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads_decode",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 2},
            "num_kv_heads": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 2}},
            },
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 2}},
            },
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, 32], "cores": 2}},
            },
        ],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row) | shrink: users->2, output HEIGHT_SHARDED on"
            " 2 cores (USE_ALIGNED_PATH depends on Quasar DRAM alignment)"
        ),
        "id": "00_1x1x2x128_bf16_i-dram_37d865",
        "kernel_key": ["NLPCreateQKVHeadsDecodeInterleavedProgramFactory", "dram", "elem2"],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/encoders/transformer.py:1124"],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads_decode",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 768],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 4},
            "num_kv_heads": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 4, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": None},
            },
        ],
        "notes": (
            "WH: L1_HEIGHT_SHARDED default spec; BH: HEIGHT (32,128) on CoreGrid 4x8 | shrink"
            ": users->2, output HEIGHT_SHARDED on 2 cores (USE_ALIGNED_PATH depends on Quasar"
            " DRAM alignment)"
        ),
        "id": "01_1x1x2x768_bf16_i-l1_b5dd98",
        "kernel_key": ["NLPCreateQKVHeadsDecodeInterleavedProgramFactory", "l1", "elem2"],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 23,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/gemma4/tt/attention/operations.py:120",
                "models/ttt_compat/tt/attention.py:950",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:777",
            ],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads_decode",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 640],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 8},
            "num_kv_heads": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 7, 7]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 7, 7]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 7, 7]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "notes": ("memory_config = create_sharded_memory_config((32, head_dim), CoreGrid(8,8), HEIG" "HT, ROW_MAJOR)"),
        "id": "02_1x1x2x640_bf16_ws-l1_83fb1a",
        "kernel_key": ["NLPCreateQKVHeadsDecodeShardedProgramFactory", "overlap_qk", "no_batch_offset"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b"],
            "merged_calls": 5,
            "sources": ["models/demos/gpt_oss/tt/attention/decode.py:148", "models/ttt_compat/tt/attention.py:950"],
        },
    },
    {
        "op": "ttnn.experimental.nlp_create_qkv_heads_decode",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1280],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0]], "shape": [32, 1280], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "num_heads": {"k": "lit", "v": 8},
            "num_kv_heads": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "batch_offset": {
                "k": "t",
                "shape": [1, 1],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "slice_size": {"k": "lit", "v": 2},
        },
        "outs": [],
        "notes": (
            "hand-authored: fused QKV for 32 users (8 q + 1 kv heads x 128) width-sharded on "
            "ONE core at (1,0) (bbox not at (0,0) -> subcoregrid factory); batch_offset [1,1]"
            " + slice_size 2 picks 2 users -> output height-sharded on 2 cores || original: B"
            "H unfused: batch_offset tensor [4,1] int32 sharded per column -> [1,1] | shrink:"
            " no smaller config found that preserves the key; kept original (fits 8x4)"
        ),
        "id": "03_1x1x32x1280_bf16_ws-l1_4fdcb0",
        "kernel_key": ["NLPCreateQKVHeadsDecodeShardedSubcoregridProgramFactory", "overlap_qk", "batch_offset"],
        "covers": {
            "models": ["qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:705"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_nlp_create_qkv_heads_decode(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
