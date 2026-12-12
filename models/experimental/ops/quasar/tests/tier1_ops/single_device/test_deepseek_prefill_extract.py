# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.extract`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 5 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.extract"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.extract",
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
        "kwargs": {"local_expert_id": {"k": "lit", "v": 0}, "max_dispatched_tokens_per_expert": {"k": "lit", "v": 32}},
        "outs": [],
        "notes": (
            "hand-authored: global dispatch buffer [64,64] (2 tile rows; bf8 -> BF16), start/"
            "counts [1,128] UINT32 RM (E=128), global_expert_idx_table [1,4] (4 experts/chip)"
            ", max 32 tokens/expert; generate start[e]+ceil32(counts[e]) <= 64 | shrink: glob"
            "al [64,64] (2 tile rows), max_dispatched_tokens_per_expert=32; start/counts/glob"
            "al_expert_idx_table are UINT32 RM DRAM [1,E] / [1,experts_per_chip]: generate wi"
            "th start[e]+ceil32(counts[e]) <= 64 rows and counts <= 32"
        ),
        "quasar_status": (
            "PORTED: Quasar copy is Metal 2.0 (ProgramSpec/DFB) -> call ttnn.experimental.qua"
            "sar.deepseek_prefill.<op>"
        ),
        "id": "00_64x64_bf16_i-dram_cff082",
        "kernel_key": ["ExtractProgramFactory"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 5,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/prefill.py:374"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_extract(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
