# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_moe_post_combine_tilize`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 8 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_moe_post_combine_tilize"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_moe_post_combine_tilize",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "output_memory_config": {
                "layout": "ND_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "single `device`; MemoryConfig(L1, NdShardSpec) -> ND_SHARDED; output layout TILE"
            " assumed (op tilizes) | shrink: [1,1,32,64] -> 2 output shards [32,32] on 2 core"
            "s"
        ),
        "quasar_status": "Metal 2.0 (KernelSpec/DFB, fast_tilize has a Quasar path) -> buildable",
        "id": "00_1x1x32x64_bf16_i-dram_6222d7",
        "kernel_key": ["DeepseekMoEPostCombineTilizeProgramFactory"],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 8,
            "sources": ["models/demos/deepseek_v3/tests/unit/test_deepseek_moe_post_combine_tilize.py:149"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_moe_post_combine_tilize(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
