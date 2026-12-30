# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.mac`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 8 statically extracted call(s) made by the tier-1 model tests of:
qwen3.6-27b, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.mac"

CASES = [
    {
        "op": "ttnn.mac",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": "conv taps 1..3 | shrink: shrunk",
        "id": "00_1x1x32_bf16_i-dram_5fc62f",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "MAC",
            "TTT",
            "NONE",
            ["BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:L1"],
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 2,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    },
    {
        "op": "ttnn.mac",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": "conv taps 1..3 | shrink: shrunk",
        "id": "01_1x2x32_bf16_i-dram_dac06e",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "MAC",
            "TTT",
            "ROW_BCAST",
            ["BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:L1"],
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 6,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_mac(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
