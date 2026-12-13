# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.selective_reduce_combine`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.selective_reduce_combine"

CASES = [
    {
        "op": "ttnn.experimental.selective_reduce_combine",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy", "wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": None, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 384],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [4, 132],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 4],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {
            "hidden_size": {"k": "lit", "v": 64},
            "batch_size": {"k": "lit", "v": 32},
            "seq_size": {"k": "lit", "v": 1},
            "select_experts_k": {"k": "lit", "v": 4},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "num_links": {"k": "lit", "v": 2},
            "token_parallel_core_dim": {"k": "lit", "v": 1},
            "data_parallel_core_dim": {"k": "lit", "v": 1},
            "worker_cores": {"k": "lit", "v": [[0, 0, 0, 0]]},
            "mux_core_range_set": {"k": "lit", "v": [[1, 0, 2, 0]]},
            "output_tensor": {
                "k": "t",
                "shape": [4, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": (
            "hand-authored: 4-device ring kept; 32 tokens over the axis (8/device), K=4, 4 ex"
            "perts/device, hidden 64 -> 1 data-parallel x 1 token-parallel worker core (0,0) "
            "holding the dense [E*T, H]=[128,64] height shard, 2 mux cores (1,0)-(2,0), 1 lin"
            "k; activations [1, T*12] (2E+1=9 uint32 padded to 16 B), token maps [E, (T+1)*4]"
            " (row 528 B, 16 B aligned), counts [1,E]; output [K, T/D, H] = [4,8,64] || origi"
            "nal: optional_cross_device_semaphore omitted | shrink: mesh [8, 4]->[1, 4] ring "
            "4->4; MoE shapes rescaled (experts/device kept; regenerate index values < E'); p"
            "er-device shapes kept (coupled op)"
        ),
        "id": "00_1x1x4x32x64_bf16_hs-l1_mesh1x4_8db0f6",
        "kernel_key": ["UnifiedSelectReduce", "ccl_mux_path", "Ring", "ring_even", "axis1"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:174"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_selective_reduce_combine(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
