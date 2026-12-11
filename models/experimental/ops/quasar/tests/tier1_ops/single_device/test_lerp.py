# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.lerp`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 10 statically extracted call(s) made by the tier-1 model tests of:
ideogram-4, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.lerp"

CASES = [
    {
        "op": "ttnn.lerp",
        "models": ["ideogram-4"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": "cfg_blend (guidance weight as device tensor) | shrink: shrunk",
        "id": "00_1x32x32_bf16_i-dram_1e9c0a",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "LERP",
            "TTT",
            "SCALAR_BCAST",
            ["BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["ideogram-4"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/pipelines/ideogram4/pipeline_ideogram4.py:97"],
        },
    },
    {
        "op": "ttnn.lerp",
        "models": ["wan-2.2-t2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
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
                "shape": [1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("CFG combine (combined_step); guidance_scale as 1-element device tensor | shrink:" " shrunk"),
        "id": "01_1x1x32x32_f32_i-dram_d15199",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "LERP",
            "TTT",
            "SCALAR_BCAST",
            ["FLOAT32"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/models/transformers/wan2_2/transformer_wan.py:702"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_lerp(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
