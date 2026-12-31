# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.space_to_depth`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
resnet50.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.space_to_depth"

CASES = [
    {
        "op": "ttnn.space_to_depth",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 3, 4, 8],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [6, 8], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": 2},
            {"k": "lit", "v": 2},
        ],
        "kwargs": {
            "use_transpose_as_fold": {"k": "lit", "v": True},
            "padding": {"k": "lit", "v": [3, 3, 3, 3, 0, 1]},
            "grid_size": {"k": "lit", "v": "CoreRangeSet{(0,0)-(1,0)}"},
            "override_memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 16], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [],
        "notes": (
            "stride 2x2, pad h/w by kernel_size=3, C 3->4 (pad_c=1); override mem: HEIGHT_SHA"
            "RDED full WH 8x8 grid, shard [ceil(115*115*16/64)=3307, 16] | shrink: shrunk (ke"
            "y preserved)"
        ),
        "id": "00_1x3x4x8_bf16_hs-l1_b00bad",
        "kernel_key": [
            "qsr::fold_with_transpose_sharded",
            ["pad", "transpose(2,3)", "pad", "transpose(1,2)", "transpose(2,3)", "transpose(1,2)", "slice"],
            "HEIGHT_SHARDED",
            "ROW_MAJOR",
            ["pad", True],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 2,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:609"
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_fold(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
