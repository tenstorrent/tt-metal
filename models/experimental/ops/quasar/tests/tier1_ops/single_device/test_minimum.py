# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.minimum`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 10 statically extracted call(s) made by the tier-1 model tests of:
kimi-k3.1, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.minimum"

CASES = [
    {
        "op": "ttnn.minimum",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1025.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x32_f32_i-dram_bd04d2",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["MINIMUM"]],
            "FLOAT32",
            "FLOAT32",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 7,
            "sources": ["models/demos/minimax_m3/tt/parallel_embedding.py:221"],
        },
    },
    {
        "models": ["kimi-k3.1"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "op": "ttnn.minimum",
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 127},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "clamp token ids to vocab-1 (cases text-only and one-chunk, VOCAB=128 HIDDEN=96) " "| shrink: shrunk"
        ),
        "id": "01_1x1x32_u32_i-dram_630b5a",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["MINIMUM"]],
            "UINT32",
            "UINT32",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["kimi-k3.1"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3_d_p/tt/tt_parallel_embedding.py:243"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_minimum(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
