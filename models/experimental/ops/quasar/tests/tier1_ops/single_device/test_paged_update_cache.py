# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.paged_update_cache`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 42 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-encoders, gemma-4-26b-a4b, glm53-flash, gpt-oss-120b, llama3.1-8b, tt-transformers-common,
whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.paged_update_cache"

CASES = [
    {
        "op": "ttnn.experimental.paged_update_cache",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [8, 1, 32, 576],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 1, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 576], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table": {
                "k": "t",
                "shape": [2, 4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "mesh_coords": {"k": "lit", "v": "all 32 mesh coords"},
        },
        "outs": [],
        "notes": (
            "alias mask all-False (distinct base page-table rows) -> single update; positions"
            " from_torch ShardTensorToMesh(dim0) [32]->[1]/device int32 RM"
        ),
        "id": "00_8x1x32x576_mxfp8_i-dram_ab6996",
        "kernel_key": ["PagedUpdateCacheMeshWorkloadFactory", "idxT", ["paged", "pt_i32"], "non_fp32_cache"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2354"],
        },
    },
    {
        "op": "ttnn.experimental.paged_update_cache",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [2],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        },
        "outs": [],
        "notes": (
            " | fix: nlp_create_qkv_heads_decode default HEIGHT shard spelled out ([round_up("
            "heads,32), head_dim] per batch row)"
        ),
        "id": "01_2x1x128x32_bf16_i-dram_d9af9c",
        "kernel_key": ["PagedUpdateCacheProgramFactory", "idxT", "unpaged", "non_fp32_cache"],
        "covers": {
            "models": ["dit-encoders", "gpt-oss-120b", "llama3.1-8b", "tt-transformers-common", "whisper"],
            "merged_calls": 19,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:541",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:544",
                "models/demos/gpt_oss/tt/attention/decode.py:175",
                "models/demos/gpt_oss/tt/attention/decode.py:181",
                "models/tt_dit/encoders/transformer.py:1398",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.paged_update_cache",
        "models": ["glm53-flash"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 4, 1, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 4, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "update_idxs_tensor": {
                "k": "t",
                "shape": [4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "page_table": {
                "k": "t",
                "shape": [4, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); latent cache"
            " append per step (also indexer ring/pool caches indexer.py:377/390) | shrink: no"
            " smaller config found that preserves the key; kept original (fits 8x4)"
        ),
        "id": "02_1x4x1x512_bf16_i-dram_9189be",
        "kernel_key": ["PagedUpdateCacheProgramFactory", "idxT", ["paged", "pt_i32"], "non_fp32_cache"],
        "covers": {
            "models": ["gemma-4-26b-a4b", "glm53-flash", "gpt-oss-120b", "llama3.1-8b", "tt-transformers-common"],
            "merged_calls": 21,
            "sources": [
                "models/demos/gemma4/tt/attention/decode.py:938/947",
                "models/demos/glm53_flash/tt/dsa.py:794",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1426",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1480",
                "models/demos/gpt_oss/tests/unit/test_rope.py:1959",
                "... +6 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_paged_update_cache(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
