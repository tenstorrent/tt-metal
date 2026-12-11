# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek_prefill.moe_grouped_topk`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek_prefill.moe_grouped_topk"

CASES = [
    {
        "op": "ttnn.experimental.deepseek_prefill.moe_grouped_topk",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "n_groups": {"k": "lit", "v": 1},
            "summed_experts_per_group": {"k": "lit", "v": 1},
            "topk_groups": {"k": "lit", "v": 1},
            "n_activated_experts": {"k": "lit", "v": 4},
            "route_scale": {"k": "lit", "v": 2.0},
            "stable_sort": {"k": "lit", "v": True},
            "epsilon": {"k": "lit", "v": 1e-20},
            "padding_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [128, 4],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [128, 4],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "sigmoid+bias top-4; returns (weights bf16 TILE, indices uint16 TILE); chunks=Non"
            "e -> padding_config None | shrink: 64 tokens (2 cores); experts / top-k kept (gr"
            "ouped path is validated for exactly 256/8/4/8)"
        ),
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673)"
        ),
        "id": "00_64x128_f32_i-l1_ad1ea2",
        "kernel_key": ["ProgramFactory", "single_group", "stable", "sigmoid", "weights_TILE", "no_dump"],
        "covers": {"models": ["minimax-m3"], "merged_calls": 1, "sources": ["models/demos/minimax_m3/tt/topk.py:70"]},
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_prefill_moe_grouped_topk(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
