# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.multiply_`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 10 statically extracted call(s) made by the tier-1 model tests of:
ltx-2.3-fast-i2v, ltx-2.3-fast-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.multiply_"

CASES = [
    {
        "op": "ttnn.multiply_",
        "models": ["ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v"],
        "phase": "denoise",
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
            {"k": "lit", "v": "dt"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x32x32_bf16_i-dram_03b4f0",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "MUL",
            "TS",
            "NONE",
            "TILE",
            "SFPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "-", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v"],
            "merged_calls": 5,
            "sources": ["models/tt_dit/pipelines/ltx/pipeline_ltx_distilled.py:559"],
        },
    },
    {
        "op": "ttnn.multiply_",
        "models": ["ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v"],
        "phase": "denoise",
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
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": "velocity * SP pad mask (in place) | shrink: shrunk",
        "id": "01_1x1x32x32_bf16_i-dram_4ddd81",
        "kernel_key": [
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
        "covers": {
            "models": ["ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v"],
            "merged_calls": 5,
            "sources": [
                "models/tt_dit/pipelines/ltx/pipeline_ltx_distilled.py:549",
                "models/tt_dit/pipelines/ltx/pipeline_ltx_distilled.py:561",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_multiply_inplace(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
