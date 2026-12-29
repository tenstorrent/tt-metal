# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.zeros_like`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 23 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-26b-a4b, gpt-oss-120b, minimax-m3, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.zeros_like"

CASES = [
    {
        "op": "ttnn.zeros_like",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x32_bf16_i-dram_3e374d",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "full_like_fill",
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b", "minimax-m3", "qwen3.6-35b-a3b"],
            "merged_calls": 16,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "models/demos/gemma4/tt/router.py:237",
                "models/demos/gpt_oss/tt/topk.py:34",
                "models/demos/minimax_m3/tt/attention/prefill.py:135",
            ],
        },
    },
    {
        "op": "ttnn.zeros_like",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x32_bf16_i-l1_0928af",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "BFLOAT16",
            "TILE",
            "I:L1",
            "full_like_fill",
        ],
        "covers": {"models": ["gpt-oss-120b"], "merged_calls": 7, "sources": ["models/demos/gpt_oss/tt/topk.py:34"]},
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_zeros_like(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
