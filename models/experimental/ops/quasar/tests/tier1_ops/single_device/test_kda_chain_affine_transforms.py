# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.kda.chain_affine_transforms`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/linear_attn.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.kda.chain_affine_transforms"

CASES = [
    {
        "op": "ttnn.experimental.kda.chain_affine_transforms",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [8, 1, 128, 192],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "actual_start": {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "local_rows": {"k": "lit", "v": 32},
            "sequence_parallel_axis": {"k": "lit", "v": 0},
        },
        "outs": [],
        "notes": (
            "hand-authored: distributed_prefix chain over the 8 SP ranks: gathered packed [E|"
            "B] transforms [8 ranks, 2 heads, K=128, K+V=256] fp32, initial state [2,128,128]"
            ", local_rows 32 || original: text_demo questions_8-4users: max_seq_len 1024, 4 u"
            "sers/row x 8 rows; prefill T_pad=256 -> 32 rows per mesh row (sequence-parallel "
            "over DP axis 0), TP=4 over cols (axis 1); decode B=4 users per mesh row (padded "
            "to 32-row tile); SP recurrence across the 8 mesh rows (prefix summaries gathered"
            " over DP axis) | shrink: BH 2->1, V 128->64 (2 core(s) on 8x4) | mesh [8, 4] -> "
            "[1, 1] (single-device op; per-device shapes kept)"
        ),
        "id": "00_8x1x128x192_f32_i-dram_1cd2d2",
        "kernel_key": ["ChainAffineTransformsProgramFactory", ["mcast_shared@8x4", True]],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/ttkda/recurrence.py:341"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_kda_chain_affine_transforms(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
