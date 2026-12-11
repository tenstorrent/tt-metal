# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.summarize_chunk_recurrence`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.summarize_chunk_recurrence"

CASES = [
    {
        "op": "ttnn.experimental.kda.summarize_chunk_recurrence",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "groups_per_head": {"k": "lit", "v": 1},
            "actual_start": {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sequence_parallel_axis": {"k": "lit", "v": 0},
        },
        "outs": [],
        "notes": (
            "hand-authored: SP path with one group per head (recurrence.py:467): 2 heads x 1 "
            "chunk of 32 rows, K=V=128 fp32 prepare outputs, actual_start [1] UINT32, no actu"
            "al_end/tail/emit (init default) || original: text_demo questions_8-4users: max_s"
            "eq_len 1024, 4 users/row x 8 rows; prefill T_pad=256 -> 32 rows per mesh row (se"
            "quence-parallel over DP axis 0), TP=4 over cols (axis 1); decode B=4 users per m"
            "esh row (padded to 32-row tile); SP recurrence across the 8 mesh rows (prefix su"
            "mmaries gathered over DP axis) | shrink: BH 2->1 (=groups_per_head), chunks 1->1"
            ", V 128->64 (2 core(s) on 8x4) | mesh [8, 4] -> [1, 1] (single-device op; per-de"
            "vice shapes kept)"
        ),
        "id": "00_1x1x32x64_f32_i-dram_3f3003",
        "kernel_key": [
            "RecurrentChunkScanProgramFactory",
            ["mode", "SUMMARY"],
            ["tail", False],
            ["init", True],
            ["emit_outputs", False],
            ["mcast_shared@8x4", True],
            ["late_on_writer@8x4", False],
            ["actual_end", False],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:188"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_summarize_chunk_recurrence(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
