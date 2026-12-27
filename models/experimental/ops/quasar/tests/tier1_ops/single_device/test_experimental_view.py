# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.view`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.view"

CASES = [
    {
        "op": "ttnn.experimental.view",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [16, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": [1, 1, 32, 32]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x32x32_bf16_hs-l1_fa338b",
        "kernel_key": ["ttnn.experimental.view", "NO_DEVICE_OP", "view", "ROW_MAJOR"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2463",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2578",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_experimental_view(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
