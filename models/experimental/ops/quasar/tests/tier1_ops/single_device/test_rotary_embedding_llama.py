# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.rotary_embedding_llama`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 190 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-encoders, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3,
ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, tt-
transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.rotary_embedding_llama"

CASES = [
    {
        "op": "ttnn.experimental.rotary_embedding_llama",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"is_decode_mode": {"k": "lit", "v": False}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("prefill transformation matrix: get_rot_transformation_mat always dhead=32 -> [1," "1,32,32] DRAM"),
        "id": "00_1x2x32x64_bf16_i-dram_e9c9f3",
        "kernel_key": ["RotaryEmbeddingLlamaMultiCore", "noreload@8x4", "bcast_heads"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 56,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1657",
                "models/demos/gpt_oss/tt/attention/operations.py:90",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "models/demos/minimax_m3/tt/attention/operations.py:98",
                "models/demos/minimax_m3/tt/vision/attention.py:179",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.rotary_embedding_llama",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 9, 288, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 288, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 288, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"is_decode_mode": {"k": "lit", "v": False}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 640, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "cos/sin per-row SP-resharded [1,1,s_local,64] by the test",
        "id": "01_1x9x288x64_bf16_i-dram_5c569c",
        "kernel_key": ["RotaryEmbeddingLlamaMultiCore", "reload@8x4", "bcast_heads"],
        "covers": {
            "models": [
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "tt-transformers-common",
            ],
            "merged_calls": 39,
            "sources": [
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/gpt_oss/tt/attention/operations.py:90",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "models/demos/minimax_m3/tt/attention/operations.py:98",
                "models/demos/minimax_m3/tt/vision/attention.py:179",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.rotary_embedding_llama",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"is_decode_mode": {"k": "lit", "v": False}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "k rope; trans_matrix = transformation_mat_prefill [1,1,32,32] DRAM",
        "id": "02_1x1x32x64_bf16_i-dram_3bb11b",
        "kernel_key": ["RotaryEmbeddingLlamaMultiCore", "reload@8x4", "freq_per_head"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 60,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2085",
                "models/demos/gpt_oss/tt/attention/operations.py:90",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "models/demos/minimax_m3/tt/attention/operations.py:98",
                "models/tt_dit/encoders/gemma/embeddings_connector.py:187",
                "... +6 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.rotary_embedding_llama",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {"is_decode_mode": {"k": "lit", "v": True}},
        "outs": [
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
            }
        ],
        "notes": "",
        "id": "03_1x2x1x64_bf16_hs-l1_c7d4b1",
        "kernel_key": ["RotaryEmbeddingLlamaMultiCoreSharded"],
        "covers": {
            "models": ["deepseek-v3-tg", "gpt-oss-120b", "llama3.1-8b", "qwen3-32b-galaxy", "tt-transformers-common"],
            "merged_calls": 35,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2296",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2489",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1131",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1279",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1926",
                "... +8 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rotary_embedding_llama(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
