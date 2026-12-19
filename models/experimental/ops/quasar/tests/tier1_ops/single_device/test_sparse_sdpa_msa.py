# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.sparse_sdpa_msa`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 16 statically extracted call(s) made by the tier-1 model tests of:
minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.sparse_sdpa_msa"

CASES = [
    {
        "op": "ttnn.transformer.sparse_sdpa_msa",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 2048, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 2048, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 16],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "block_size": {"k": "lit", "v": 128},
            "chunk_start_idx": {"k": "lit", "v": 0},
            "cluster_axis": {"k": "lit", "v": 0},
            "block_cyclic_sp_axis": {"k": "lit", "v": 0},
            "block_cyclic_chunk_local": {"k": "lit", "v": 128},
            "enable_kv_block_cache": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "block-sparse MSA SDPA, per-device causality from mesh coord (no CCL inside); blo"
            "ck-cyclic cache read over persistent worst-case buffer | runtime scalars collaps"
            "ed (lit shows first value; values seen: chunk_start_idx=[0, 1024]) | shrink: onl"
            "y query rows reduced; split-K / KV-staging plans (L1-footprint driven) not model"
            "ed | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only f"
            "or paged cache tensors)"
        ),
        "id": "00_1x16x32x128_bf16_i-dram_3804a6",
        "kernel_key": ["SparseSDPAMsaProgramFactory", "causal", "block_cyclic", "kv_block_cache", "q=BFLOAT16"],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 11,
            "sources": ["models/demos/minimax_m3/tt/attention/msa.py:204"],
        },
    },
    {
        "op": "ttnn.transformer.sparse_sdpa_msa",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 2048, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 2048, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 16],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "block_size": {"k": "lit", "v": 128},
            "chunk_start_idx": {"k": "lit", "v": 0},
            "cluster_axis": {"k": "lit", "v": 0},
            "block_cyclic_sp_axis": {"k": "lit", "v": None},
            "block_cyclic_chunk_local": {"k": "lit", "v": None},
            "enable_kv_block_cache": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "block-sparse MSA SDPA, per-device causality from mesh coord (no CCL inside) | sh"
            "rink: only query rows reduced; split-K / KV-staging plans (L1-footprint driven) "
            "not modeled"
        ),
        "id": "01_1x16x32x128_bf16_i-dram_1ea065",
        "kernel_key": ["SparseSDPAMsaProgramFactory", "causal", "dense_cache", "kv_block_cache", "q=BFLOAT16"],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 4,
            "sources": ["models/demos/minimax_m3/tt/attention/msa.py:204"],
        },
    },
    {
        "op": "ttnn.transformer.sparse_sdpa_msa",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 5120, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 5120, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 16],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"scale": {"k": "lit", "v": 0.08838834764831845}, "block_size": {"k": "lit", "v": 128}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 640, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "q ROW_MAJOR bf16, block ids host top-16 uint32 RM; output layout/head padding no"
            "t derivable (test slices [:, :16]) | shrink: only query rows reduced; split-K / "
            "KV-staging plans (L1-footprint driven) not modeled"
        ),
        "id": "02_1x16x32x128_bf16_i-dram_5e9a4f",
        "kernel_key": ["SparseSDPAMsaProgramFactory", "noncausal", "dense_cache", "no_block_cache", "q=BFLOAT16"],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/minimax_m3/tests/unit/test_msa_prefill_vs_ref.py:75"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sparse_sdpa_msa(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
