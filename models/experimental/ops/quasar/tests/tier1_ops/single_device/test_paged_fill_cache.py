# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.paged_fill_cache`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 50 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-
galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.paged_fill_cache"

CASES = [
    {
        "op": "ttnn.experimental.paged_fill_cache",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [16, 1, 32, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "page_table": {
                "k": "t",
                "shape": [2, 8],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "batch_idx": {"k": "lit", "v": 0},
            "mesh_coords": {"k": "lit", "v": "{MeshCoordinate(row,col)} single target device"},
        },
        "outs": [],
        "notes": (
            "non-row-batched prefill; batch_idx = user_id%8//... local idx in 0..0; kvpe_cach"
            "e per device [max_num_blocks=64,1,32,576] bf8 | shrink: block-float -> BFLOAT16 "
            "(op rejects MX on Quasar; MXFP8_E4M3 only for paged cache tensors)"
        ),
        "id": "00_16x1x32x576_bf16_i-dram_efbe1c",
        "kernel_key": ["PagedFillCacheMeshWorkloadFactory", "batch_idx_lit", "full_seq"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2144"],
        },
    },
    {
        "op": "ttnn.experimental.paged_fill_cache",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [16, 1, 64, 64],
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
                "shape": [2, 8],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "batch_idx_tensor": {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        },
        "outs": [],
        "notes": (
            "batched paged fill (fill_batch_idx 0..B-1) | shrink: block-float -> BFLOAT16 (op"
            " rejects MX on Quasar; MXFP8_E4M3 only for paged cache tensors)"
        ),
        "id": "01_16x1x64x64_bf16_i-dram_ef60c5",
        "kernel_key": ["PagedFillCacheProgramFactory", "batch_idx_T", "full_seq"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": [
                "models/demos/gpt_oss/tt/attention/prefill.py:157",
                "models/demos/gpt_oss/tt/attention/prefill.py:158",
            ],
        },
    },
    {
        "op": "ttnn.experimental.paged_fill_cache",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [16, 1, 64, 64],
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
                "shape": [2, 8],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"batch_idx": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": (
            " | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for" " paged cache tensors)"
        ),
        "id": "02_16x1x64x64_bf16_i-dram_f45c83",
        "kernel_key": ["PagedFillCacheProgramFactory", "batch_idx_lit", "full_seq"],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 47,
            "sources": [
                (
                    "models/demos/gemma4/tt/attention/operations.py:963 (_paged_fill_cache via attent"
                    "ion/prefill.py:1762/1804)"
                ),
                "models/demos/glm53_flash/tt/dsa.py:781",
                "models/demos/gpt_oss/tt/attention/prefill.py:165",
                "models/demos/gpt_oss/tt/attention/prefill.py:166",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "... +5 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_paged_fill_cache(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
