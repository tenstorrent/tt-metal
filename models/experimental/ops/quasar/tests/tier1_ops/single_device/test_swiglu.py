# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.swiglu`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 8 statically extracted call(s) made by the tier-1 model tests of:
qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.swiglu"

CASES = [
    {
        "op": "ttnn.swiglu",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x2x1x64_bf16_i-dram_72239f",
        "kernel_key": [
            "COMPOSITE:swiglu=split(slice x2)+silu+multiply",
            "split_dim_is_W",
            "half_tile_aligned",
            [
                "UnaryDeviceOperation::ProgramFactory",
                [["SILU"]],
                "BFLOAT16",
                "BFLOAT16",
                "TILE",
                "I:DRAM",
                "I:DRAM",
                "",
                "",
                "eltwise_sfpu (generic chain)",
                [],
            ],
            [
                "BinaryNgDeviceOperation::ProgramFactory",
                "MUL",
                "TT",
                "NONE",
                "TILE",
                "SFPU",
                ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
                ["I:DRAM", "I:DRAM", "I:DRAM"],
                "interleaved",
                [],
                [],
                [],
                [],
            ],
        ],
        "covers": {
            "models": ["qwen3.6-35b-a3b"],
            "merged_calls": 8,
            "sources": ["models/demos/blackhole/qwen36/tt/moe/experts.py"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_swiglu(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
