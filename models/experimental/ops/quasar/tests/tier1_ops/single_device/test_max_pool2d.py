# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.max_pool2d`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
resnet50.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.max_pool2d"

CASES = [
    {
        "op": "ttnn.max_pool2d",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 9, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [5, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "batch_size": {"k": "lit", "v": 1},
            "input_h": {"k": "lit", "v": 3},
            "input_w": {"k": "lit", "v": 3},
            "channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3]},
            "stride": {"k": "lit", "v": [2, 2]},
            "padding": {"k": "lit", "v": [1, 1]},
            "dilation": {"k": "lit", "v": [1, 1]},
        },
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shrunk (key preserved)"
        ),
        "id": "00_1x1x9x32_bf16_hs-l1_afefb6",
        "kernel_key": [
            "qsr::Pool2D::MultiCore",
            ["halo[RM,HS,pad]", "qsr::Pool2D::MultiCore"],
            ["pool", "max"],
            ["scheme", "HEIGHT_SHARDED"],
            ["in_tiled", False],
            ["out_tiled", False],
            ["large_kernel", False],
            ["last_tile_partial", False],
            ["wide_reduction", False],
            ["one_scalar_per_core", True],
            ["return_indices", False],
            ["zero_pages", False],
            ["cfg_dram", False],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 1,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:589"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:867"),
            ],
        },
    },
    {
        "op": "ttnn.max_pool2d",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 9, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "batch_size": {"k": "lit", "v": 1},
            "input_h": {"k": "lit", "v": 3},
            "input_w": {"k": "lit", "v": 3},
            "channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3]},
            "stride": {"k": "lit", "v": [2, 2]},
            "padding": {"k": "lit", "v": [1, 1]},
            "dilation": {"k": "lit", "v": [1, 1]},
        },
        "outs": [],
        "notes": (
            "output defaults: bf16 ROW_MAJOR, sharding follows input HS grid (shard shape inf"
            "erred 50176/64) | shrink: shrunk (key preserved)"
        ),
        "id": "01_1x1x9x32_bf16_hs-l1_8ff618",
        "kernel_key": [
            "qsr::Pool2D::MultiCore",
            ["halo[TILE,HS,pad]", "qsr::Pool2D::MultiCore"],
            ["pool", "max"],
            ["scheme", "HEIGHT_SHARDED"],
            ["in_tiled", True],
            ["out_tiled", False],
            ["large_kernel", False],
            ["last_tile_partial", False],
            ["wide_reduction", False],
            ["one_scalar_per_core", True],
            ["return_indices", False],
            ["zero_pages", False],
            ["cfg_dram", False],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 2,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:652"
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_max_pool2d(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
