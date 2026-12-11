# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.reshard`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 4 statically extracted call(s) made by the tier-1 model tests of:
resnet50.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.reshard"

CASES = [
    {
        "op": "ttnn.reshard",
        "models": ["resnet50"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "pipeline input DRAM HEIGHT_SHARDED (WH dram grid 12x1, shard [divup(16*3*224,12)"
            "=896,224]) -> L1 HEIGHT_SHARDED CoreGrid(y=8,x=6) shard [224,224]; trace compile"
            " / 2CQ paths. Non-trace 1CQ path uses to_device(L1 mem) instead (not recorded). "
            "| shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x2x64_bf16_hs-dram_13f2bd",
        "kernel_key": ["ttnn.reshard", "ReshardSameWidth<L1>", "HS-DRAM", "HS-L1", "ROW_MAJOR"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 4,
            "sources": [
                "models/tt_cnn/tt/executor.py:224",
                "models/tt_cnn/tt/executor.py:242",
                "models/tt_cnn/tt/executor.py:352",
                "models/tt_cnn/tt/executor.py:371",
                "models/tt_cnn/tt/executor.py:479",
                "... +1 more",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_reshard(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
