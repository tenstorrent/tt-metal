# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.llama_rs_create_heads`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.llama_rs_create_heads"

CASES = [
    {
        "op": "ttnn.experimental.llama_rs_create_heads",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 1280],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [
                            [0, 0, 0, 0],
                            [4, 0, 4, 0],
                            [1, 0, 2, 0],
                            [7, 0, 7, 0],
                            [0, 1, 0, 1],
                            [4, 1, 4, 1],
                            [7, 1, 7, 1],
                            [5, 0, 6, 0],
                            [0, 2, 0, 2],
                            [3, 2, 3, 2],
                            [5, 1, 6, 1],
                            [4, 2, 4, 2],
                            [7, 2, 7, 2],
                            [0, 3, 1, 3],
                            [5, 2, 6, 2],
                            [2, 3, 4, 3],
                            [7, 3, 7, 3],
                        ],
                        "shape": [32, 64],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            "intermediate_packet_buffer": {
                "k": "t",
                "shape": [1, 1, 32, 2560],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 3, 0], [1, 1, 2, 1]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            },
            "dim": {"k": "lit", "v": 3},
            "cross_device_semaphore": {"k": "lit", "v": "global_semaphore"},
            "subdevice_id": {"k": "lit", "v": "worker"},
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "topology": {"k": "lit", "v": "Ring"},
            "num_links": {"k": "lit", "v": 2},
            "num_heads": {"k": "lit", "v": 8},
            "num_kv_heads": {"k": "lit", "v": 1},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {
                    "grid": [[1, 0, 3, 0], [1, 1, 3, 1], [1, 2, 2, 2]],
                    "shape": [32, 128],
                    "orientation": "ROW_MAJOR",
                },
                "k": "mem",
            },
            "qkv_memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {
                    "grid": [[1, 0, 3, 0], [1, 1, 3, 1], [1, 2, 2, 2]],
                    "shape": [32, 128],
                    "orientation": "ROW_MAJOR",
                },
                "k": "mem",
            },
            "use_noc1_only": {"k": "lit", "v": False},
            "use_optimal_ccl_for_llama": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[1, 0, 3, 0], [1, 1, 3, 1], [1, 2, 2, 2]],
                        "shape": [32, 128],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            {
                "k": "t",
                "shape": [1, 8, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[1, 0, 3, 0], [1, 1, 3, 1], [1, 2, 2, 2]],
                        "shape": [32, 128],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            {
                "k": "t",
                "shape": [1, 8, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[1, 0, 3, 0], [1, 1, 3, 1], [1, 2, 2, 2]],
                        "shape": [32, 128],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
        ],
        "notes": (
            "fused reduce-scatter over the 4 columns (K split) + create q/k/v heads; each col"
            "umn keeps 8 users | fused reduce-scatter over the 4 columns (K split) + create q"
            "/k/v heads; each column keeps 8 users (Qwen3-32B dims; derived from qwen_model_c"
            "onfig.py) | shrink: mesh [8, 4]->[1, 4] ring 4->4; per-device shapes kept (coupl"
            "ed op) | shrink: core grids remapped into 8x4 (shard counts/shapes kept)"
        ),
        "id": "00_1x1x32x1280_bf16_ws-l1_mesh1x4_d357eb",
        "kernel_key": [
            "LlamaReduceScatterCreateHeadsProgramFactory",
            "llama_cores",
            "DEVICE_ORDER:Ring",
            "n4",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1200"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_llama_rs_create_heads(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
