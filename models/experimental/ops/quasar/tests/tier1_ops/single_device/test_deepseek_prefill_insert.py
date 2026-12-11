# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.insert`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 5 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.insert"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.insert",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 4],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"local_expert_id": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": (
            "hand-authored: global [64,64] + local expert slab [32,64] (bf8 -> BF16), start/c"
            "ounts [1,128] UINT32 RM, global_expert_idx_table [1,4] | shrink: global [64,64],"
            " local [32,64]; index tensors as for extract"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op>"
        ),
        "id": "00_64x64_bf16_i-dram_88ea0d",
        "kernel_key": ["InsertProgramFactory"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 5,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/prefill.py:433"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_insert(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
