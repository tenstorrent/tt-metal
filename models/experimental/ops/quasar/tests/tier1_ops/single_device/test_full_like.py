# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.full_like`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
ltx-2.3-fast-i2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.full_like"

CASES = [
    {
        "op": "ttnn.full_like",
        "models": ["ltx-2.3-fast-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"fill_value": {"k": "lit", "v": 1.0}, "dtype": {"k": "dtype", "v": "BFLOAT16"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x32x1_bf16_i-dram_3e374d",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "full_like_fill",
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/pipelines/ltx/pipeline_ltx_distilled.py:67"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_full_like(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
