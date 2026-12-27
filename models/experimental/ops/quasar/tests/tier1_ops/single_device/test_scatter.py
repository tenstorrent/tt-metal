# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.scatter`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 26 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, gemma-4-26b-a4b, gpt-oss-120b, qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.scatter"

CASES = [
    {
        "op": "ttnn.scatter",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 8],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 3},
            {
                "k": "t",
                "shape": [1, 1, 32, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh" "runk"),
        "id": "00_1x1x32x8_bf16_i-dram_9d9e83",
        "kernel_key": ["ScatterProgramFactory", None, "BFLOAT16", "UINT16", ""],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_scatter.py:88"],
        },
    },
    {
        "op": "ttnn.scatter",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
            "index": {
                "k": "t",
                "shape": [1, 1, 1, 8],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "src": {
                "k": "t",
                "shape": [1, 1, 1, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x1x1x32_bf16_i-dram_77e29a",
        "kernel_key": ["ScatterProgramFactory", None, "BFLOAT16", "UINT16", "to_RM"],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b", "qwen3.6-35b-a3b"],
            "merged_calls": 25,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "models/demos/gemma4/tt/router.py:236",
                "models/demos/gpt_oss/tt/topk.py:52",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_scatter(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
