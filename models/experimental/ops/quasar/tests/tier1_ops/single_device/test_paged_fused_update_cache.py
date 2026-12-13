# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.paged_fused_update_cache`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 18 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-12b, gemma-4-31b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.paged_fused_update_cache"

CASES = [
    {
        "op": "ttnn.experimental.paged_fused_update_cache",
        "models": ["llama3.1-8b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 128, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 8, 128, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        },
        "outs": [],
        "notes": (
            "use_qk_fused=True (not multimodal, mllama rope, no prefetcher); KV cache bf8 (KV"
            "_CACHE=BFP8); non-paged cache [B,8,256,128] | shrink: 1 user; input1 on core (0,"
            "0), input2 on core (1,0)"
        ),
        "id": "00_1x8x128x128_mxfp8_i-dram_d3c6a7",
        "kernel_key": [
            "PagedTiledFusedUpdateCacheProgramFactory",
            ["idxT", "dram"],
            "unpaged",
            "single_row",
            "non_fp32_cache",
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-31b", "llama3.1-8b"],
            "merged_calls": 5,
            "sources": ["models/demos/gemma4/tt/attention/decode.py:931", "models/ttt_compat/tt/attention.py:991"],
        },
    },
    {
        "op": "ttnn.experimental.paged_fused_update_cache",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [4, 1, 32, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [4, 1, 32, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table": {
                "k": "t",
                "shape": [1, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1024, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1024, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "paged KV cache [max_num_blocks=1024, kv_heads/TP, block 32, 128] bf8; V uses sam"
            "e spec as K | shrink: 1 user; input1 on core (0,0), input2 on core (1,0) | merge"
            ": leftover block-float -> BFLOAT16"
        ),
        "id": "01_4x1x32x128_mxfp8_i-dram_d03517",
        "kernel_key": [
            "PagedTiledFusedUpdateCacheProgramFactory",
            ["idxT", "dram"],
            ["paged", "dram"],
            "single_row",
            "non_fp32_cache",
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy", "llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 8,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:824",
                "models/ttt_compat/tt/attention.py:991",
            ],
        },
    },
    {
        "op": "ttnn.experimental.paged_fused_update_cache",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [2, 1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 1], "orientation": "ROW_MAJOR"},
                },
            },
            "page_table": {"k": "lit", "v": None},
        },
        "outs": [],
        "notes": (
            "hand-authored: 1 user: K input on core (0,0), V input on core (1,0); update_idxs"
            " [cores, users] L1-sharded on both cores; unpaged cache [1 user,1 kv head,128,12"
            "8] in MXFP8_E4M3 (bf8 cache -> MX) || original: KV cache update; test_llama_mode"
            "l quick: non-paged KV cache [32 users x 1 kv-head x 256] (per-device user slice "
            "approximate) | KV cache update; test_llama_model quick: non-paged KV cache [32 u"
            "sers x 1 kv-head x 256] (per-device user slice approximate) (Qwen3-32B dims; der"
            "ived from qwen_model_config.py) | shrink: no smaller config found that preserves"
            " the key; kept original (fits 8x4)"
        ),
        "id": "02_1x1x128x128_mxfp8_i-dram_71da93",
        "kernel_key": [
            "PagedTiledFusedUpdateCacheProgramFactory",
            ["idxT", "l1"],
            "unpaged",
            "single_row",
            "non_fp32_cache",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:824"],
        },
    },
    {
        "op": "ttnn.experimental.paged_fused_update_cache",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [8, 1, 64, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [8, 1, 64, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [2, 1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 1], "orientation": "ROW_MAJOR"},
                },
            },
            "page_table": {
                "k": "t",
                "shape": [2, 8],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 8], "orientation": "ROW_MAJOR"},
                },
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 1 user: K input on core (0,0), V input on core (1,0); update_idxs"
            " [cores, users] and page table [cores*users, 8 blocks] L1-sharded on both cores;"
            " paged cache 8 blocks of 64 in MXFP8_E4M3 (bf8 cache -> MX, accepted for cache t"
            "ensors) || original: KV cache update; unit test paged (block 64, 4096 blocks), s"
            "harded cur_pos/page_table | KV cache update; unit test paged (block 64, 4096 blo"
            "cks), sharded cur_pos/page_table (Qwen3-32B dims; derived from qwen_model_config"
            ".py) | shrink: no smaller config found that preserves the key; kept original (fi"
            "ts 8x4)"
        ),
        "id": "03_8x1x64x128_mxfp8_i-dram_260eef",
        "kernel_key": [
            "PagedTiledFusedUpdateCacheProgramFactory",
            ["idxT", "l1"],
            ["paged", "l1"],
            "single_row",
            "non_fp32_cache",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:824"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_paged_fused_update_cache(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
