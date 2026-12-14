# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.rotary_embedding_indexed`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 4 statically extracted call(s) made by the tier-1 model tests of:
minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.rotary_embedding_indexed"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.rotary_embedding_indexed",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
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
        "kwargs": {"kv_actual_global": {"k": "lit", "v": 0}, "cluster_axis": {"k": "lit", "v": 0}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "indexed on-device RoPE: whole-cache block-cyclic SP-sharded cos/sin [1,1,cap/sp,"
            "64] | shrink: input [1,2,32,64], cos/sin seq=32 (single device: sp_factor=1, kv_"
            "actual_global must be 0); RELOAD_IMPL evaluated on the 8x4 Quasar grid"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op> (mainline is Metal 2.0 too)"
        ),
        "id": "00_1x2x32x64_bf16_i-dram_660db2",
        "kernel_key": ["MeshWorkloadFactory", "RELOAD_IMPL=0", "ROW_MAJOR_OUTPUT=0", "scalar_kv", "no_copy"],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 2,
            "sources": ["models/demos/minimax_m3/tt/attention/operations.py:90"],
        },
    },
    {
        "op": "ttnn.experimental.deepseek_prefill.rotary_embedding_indexed",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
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
        "kwargs": {"kv_actual_global": {"k": "lit", "v": 0}, "cluster_axis": {"k": "lit", "v": 0}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "indexed on-device RoPE: whole-cache block-cyclic SP-sharded cos/sin [1,1,cap/sp,"
            "64] | shrink: input [1,1,32,64], cos/sin seq=32 (single device: sp_factor=1, kv_"
            "actual_global must be 0); RELOAD_IMPL evaluated on the 8x4 Quasar grid"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op> (mainline is Metal 2.0 too)"
        ),
        "id": "01_1x1x32x64_bf16_i-dram_f8329b",
        "kernel_key": ["MeshWorkloadFactory", "RELOAD_IMPL=1", "ROW_MAJOR_OUTPUT=0", "scalar_kv", "no_copy"],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 2,
            "sources": ["models/demos/minimax_m3/tt/attention/operations.py:90"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_rotary_embedding_indexed(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
