# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.clamped_silu_glu`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 5 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.clamped_silu_glu"

CASES = [
    {
        "op": "ttnn.clamped_silu_glu",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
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
            {"k": "lit", "v": 10.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); shared exper"
            "t (2048/4 TP) and dense MLP layers 0-2 (12288/4=3072) | shrink: shrunk"
        ),
        "id": "00_1x1x32x32_bf16_i-dram_707f7d",
        "kernel_key": [
            "LOWER:multiply(acts)",
            "BinaryNgDeviceOperation::ProgramFactory",
            "MUL",
            "TT",
            "NONE",
            "TILE",
            "SFPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            ["MINIMUM", "SILU"],
            ["CLAMP_TSS"],
            [],
            [],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 5,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:swiglu_prefill",
                "models/demos/glm53_flash/tt/mlp.py:93",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_clamped_silu_glu(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
