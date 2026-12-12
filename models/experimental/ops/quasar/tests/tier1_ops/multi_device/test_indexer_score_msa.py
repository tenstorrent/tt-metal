# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.indexer_score_msa`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 19 statically extracted call(s) made by the tier-1 model tests of:
minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.indexer_score_msa"

CASES = [
    {
        "op": "ttnn.experimental.indexer_score_msa",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 2], "skus": ["bh_galaxy"]},
        "multi_device": True,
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
                "shape": [1, 1, 512, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "chunk_start_idx": {"k": "lit", "v": 0},
            "scale": {"k": "lit", "v": 0.08838834764831845},
            "num_groups": {"k": "lit", "v": 1},
            "block_size": {"k": "lit", "v": 32},
            "program_config": {
                "k": "cfg",
                "kind": "IndexerScoreProgramConfig",
                "fields": {"q_chunk_size": 32, "k_chunk_size": 256, "head_group_size": 0},
            },
            "seq_shard_axes": {"k": "lit", "v": [1]},
            "block_cyclic_sp_axis": {"k": "lit", "v": 1},
            "block_cyclic_chunk_local": {"k": "lit", "v": 64},
            "kv_len": {"k": "lit", "v": 512},
        },
        "outs": [],
        "notes": (
            "block scores [1,groups,S_local,T/128] (dtype assumed bf16); block-cyclic cache r"
            "ead over persistent worst-case buffer | runtime scalars collapsed (lit shows fir"
            "st value; values seen: chunk_start_idx=[0, 1024]; kv_len=[1024, 2048]) | audit: "
            "multi_device (block_cyclic_sp_axis 0 has 8 devices: the block-cyclic layout exis"
            "ts only for sp > 1, indexer_score_device_operation.cpp:1016/:1077; on 1x1 it col"
            "lapses to the identity) | mesh normalized from [8, 4] (axis 0) | dtype: ['BFLOAT"
            "8_B'] -> BFLOAT16 (no MX format accepted by this op's validate) | shrink: Hi 1->"
            "1 Sq 128->64 T 2048->512 q/k_chunk 32/256 block 32 mesh [1, 2] -> 4 core(s) on 8"
            "x4 | outs cleared (shapes changed) | merge: leftover block-float -> BFLOAT16"
        ),
        "id": "00_1x1x64x128_bf16_i-dram_mesh1x2_367738",
        "kernel_key": [
            "IndexerScoreProgramFactory",
            ["flavour", "MSA"],
            ["G>1", False],
            ["block_pool", True],
            ["bpu<=8", True],
            ["fuse_single", True],
            ["fused_stream_k", False],
            ["stream_heads", False],
            ["qk_col_batch>1", True],
            ["k_mcast@8x4", True],
            ["q_mcast@8x4", True],
            ["block_cyclic", True],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 19,
            "sources": ["models/demos/minimax_m3/tt/attention/msa.py:176"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_indexer_score_msa(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
