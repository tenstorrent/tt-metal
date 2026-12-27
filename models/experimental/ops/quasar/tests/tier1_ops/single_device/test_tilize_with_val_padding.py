# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.tilize_with_val_padding`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.tilize_with_val_padding"

CASES = [
    {
        "op": "ttnn.tilize_with_val_padding",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 8],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 64, 32]},
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x64x8_bf16_i-dram_0a65c0",
        "kernel_key": ["ttnn.tilize_with_val_padding", "TilizeWithValPaddingMultiCoreDefault", "I", "I", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_tilize.py:79"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_tilize_with_val_padding(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
