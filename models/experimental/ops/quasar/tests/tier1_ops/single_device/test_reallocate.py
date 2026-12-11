# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.reallocate`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 14 statically extracted call(s) made by the tier-1 model tests of:
resnet50.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.reallocate"

CASES = [
    {
        "op": "ttnn.reallocate",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [2, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x2x64_bf16_bs-l1_d25c5b",
        "kernel_key": ["ttnn.reallocate", "MoveSharded", "BS", "ROW_MAJOR"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 4,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:222"
            ],
        },
    },
    {
        "op": "ttnn.reallocate",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shapes reduced, key-preserving (outs dropped; recompute) | shrink: block-float"
            " -> MXFP8_E4M3"
        ),
        "id": "01_1x1x64x64_mxfp8_bs-l1_e087d6",
        "kernel_key": ["ttnn.reallocate", "MoveSharded", "BS", "TILE"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 2,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:159"
            ],
        },
    },
    {
        "op": "ttnn.reallocate",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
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
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "02_1x1x2x64_bf16_hs-l1_e9299d",
        "kernel_key": ["ttnn.reallocate", "MoveSharded", "HS", "ROW_MAJOR"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 5,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:222"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:274"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:586"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:864"),
            ],
        },
    },
    {
        "op": "ttnn.reallocate",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shapes reduced, key-preserving (outs dropped; recompute) | shrink: block-float"
            " -> MXFP8_E4M3"
        ),
        "id": "03_1x1x64x64_mxfp8_hs-l1_9591b8",
        "kernel_key": ["ttnn.reallocate", "MoveSharded", "HS", "TILE"],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 3,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:159"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:579"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:857"),
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_reallocate(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
