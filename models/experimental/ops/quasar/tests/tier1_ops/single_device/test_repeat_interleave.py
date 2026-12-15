# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.repeat_interleave`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 9 statically extracted call(s) made by the tier-1 model tests of:
ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, qwen3.6-27b, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.repeat_interleave"

CASES = [
    {
        "op": "ttnn.repeat_interleave",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 4, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": 2},
            {"k": "lit", "v": 1},
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("q/k head expand Nk->Nv | shrink: shapes reduced, key-preserving (outs dropped; r" "ecompute)"),
        "id": "00_1x4x32_bf16_i-l1_384bda",
        "kernel_key": [
            "ttnn.repeat_interleave",
            "to_RM>unsqueeze>ConcatProgramFactory>reshape>to_layout",
            "TILE",
            "dimH",
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 8,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    },
    {
        "op": "ttnn.repeat_interleave",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {"dim": {"k": "lit", "v": 1}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x1x32x32_bf16_i-dram_26fd1c",
        "kernel_key": [
            "ttnn.repeat_interleave",
            "to_RM>unsqueeze>ConcatProgramFactory>reshape>to_layout",
            "TILE",
            "dimOuter",
        ],
        "covers": {
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/encoders/gemma/model_gemma.py:261"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_repeat_interleave(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
