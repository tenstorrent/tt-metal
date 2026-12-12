# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.deepseek.moe.deepseek_moe_gate`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.deepseek.moe.deepseek_moe_gate"

CASES = [
    {
        "op": "ttnn.experimental.deepseek.moe.deepseek_moe_gate",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 16, 16],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "bias_tensor": {
                "k": "t",
                "shape": [2, 16, 16],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "input_indices_tensor": {
                "k": "t",
                "shape": [2, 16, 16],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "output_tensor": {
                "k": "t",
                "shape": [2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "output_indices_tensor": {
                "k": "t",
                "shape": [2, 32, 32],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "eps": {"k": "lit", "v": 1e-20},
            "scaling_factor": {"k": "lit", "v": 2.5},
            "enable_sigmoid": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [32, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 6, 3], [0, 4, 3, 4]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [32, 32, 32],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 6, 3], [0, 4, 3, 4]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "notes": (
            "decode tokens per device = 32; MoEGate; num_iters=1 (B<=70 cores), batch_size_pe"
            "r_iter=32, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(32, 7x10);"
            " grouped top-k routing (n_group 8 = 16x16 tile, topk_group 4, top8, sigmoid, rou"
            "ted_scaling_factor 2.5); writes into preallocated output tensors | shrink: batch"
            " 2 -> 2 cores (one [32,32] shard each)"
        ),
        "quasar_status": (
            "HOST OK (Metal 2.0) but compute JIT FAILS: custom LLK headers only for BLACKHOLE"
            " / else WORMHOLE_B0 (device/kernel_includes/tt_metal/include/compute_kernel_api/"
            "deepseek_moe_gate.h:11-18)"
        ),
        "id": "00_2x16x16_bf16_hs-l1_8c5c22",
        "kernel_key": ["DeepseekMoeGateProgramFactory", "sigmoid"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/deepseek_moe_gate/op.py:73"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_deepseek_moe_deepseek_moe_gate(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
