# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.untilize_with_unpadding`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 6 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, resnet50.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.untilize_with_unpadding"

CASES = [
    {
        "op": "ttnn.untilize_with_unpadding",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 4],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 63, 3]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x64x4_u16_i-l1_51d3de",
        "kernel_key": [
            "ttnn.untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreInterleaved",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_untilize.py:81"],
        },
    },
    {
        "op": "ttnn.untilize_with_unpadding",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 8],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "output_tensor_end": {"k": "lit", "v": [0, 0, 0, 7]},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "test_resnet_50 runs model 3x: run1=first_run (ops_parallel_config empty), runs 2"
            "-3=optimized_run. Shard grids of the large model are auto-selected by conv (HS 6"
            "4 cores for layer1/2, BLOCK 8x8 for layer3/4) - inferred, not computed. | shrink"
            ": shapes reduced, key-preserving (outs dropped; recompute) | shrink: block-float"
            " -> MXFP8_E4M3"
        ),
        "id": "01_1x1x1x8_mxfp8_ws-l1_5c48c5",
        "kernel_key": [
            "ttnn.untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreSharded",
            "WS-L1",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 3,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:924"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:787"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:964"),
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_untilize_with_unpadding(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
