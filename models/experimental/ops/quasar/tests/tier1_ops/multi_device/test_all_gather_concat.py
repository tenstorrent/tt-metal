# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_gather_concat`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_gather_concat"

CASES = [
    {
        "op": "ttnn.experimental.all_gather_concat",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 1, "ring_size": 4, "wraps": True},
        "args": [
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
                "shape": [1, 32, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [
                            [1, 0, 3, 4],
                            [6, 6, 6, 7],
                            [6, 9, 6, 9],
                            [6, 0, 6, 2],
                            [6, 4, 6, 5],
                            [5, 5, 5, 7],
                            [5, 9, 5, 9],
                            [5, 0, 5, 2],
                            [5, 4, 5, 4],
                            [1, 5, 1, 5],
                        ],
                        "shape": [32, 128],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "topology": {"k": "lit", "v": "Ring"},
            "multi_device_global_semaphore": {"k": "lit", "v": "global_semaphore"},
            "num_links": {"k": "lit", "v": 2},
            "num_heads": {"k": "lit", "v": 8},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {
                    "grid": [
                        [6, 6, 6, 6],
                        [6, 7, 6, 7],
                        [6, 9, 6, 9],
                        [6, 0, 6, 0],
                        [6, 1, 6, 1],
                        [6, 2, 6, 2],
                        [6, 4, 6, 4],
                        [6, 5, 6, 5],
                        [5, 5, 5, 5],
                        [5, 6, 5, 6],
                        [5, 7, 5, 7],
                        [5, 9, 5, 9],
                        [5, 0, 5, 0],
                        [5, 1, 5, 1],
                        [5, 2, 5, 2],
                        [5, 4, 5, 4],
                        [1, 4, 1, 4],
                        [1, 5, 1, 5],
                        [1, 9, 1, 9],
                        [1, 0, 1, 0],
                        [2, 0, 2, 0],
                        [2, 4, 2, 4],
                        [2, 5, 2, 5],
                        [2, 9, 2, 9],
                    ],
                    "shape": [32, 64],
                    "orientation": "ROW_MAJOR",
                },
                "k": "mem",
            },
            "subdevice_id": {"k": "lit", "v": "worker"},
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [
                            [6, 6, 6, 6],
                            [6, 7, 6, 7],
                            [6, 9, 6, 9],
                            [6, 0, 6, 0],
                            [6, 1, 6, 1],
                            [6, 2, 6, 2],
                            [6, 4, 6, 4],
                            [6, 5, 6, 5],
                            [5, 5, 5, 5],
                            [5, 6, 5, 6],
                            [5, 7, 5, 7],
                            [5, 9, 5, 9],
                            [5, 0, 5, 0],
                            [5, 1, 5, 1],
                            [5, 2, 5, 2],
                            [5, 4, 5, 4],
                            [1, 4, 1, 4],
                            [1, 5, 1, 5],
                            [1, 9, 1, 9],
                            [1, 0, 1, 0],
                            [2, 0, 2, 0],
                            [2, 4, 2, 4],
                            [2, 5, 2, 5],
                            [2, 9, 2, 9],
                        ],
                        "shape": [32, 64],
                        "orientation": "ROW_MAJOR",
                    },
                },
            }
        ],
        "notes": (
            "gather 4 columns' users (8 each) + concat heads -> [1,1,32,1024] on the WO ring "
            "input | gather 4 columns' users (8 each) + concat heads -> [1,1,32,1024] on the "
            "WO ring input (Qwen3-32B dims; derived from qwen_model_config.py) | shrink: mesh"
            " [8, 4]->[1, 4] ring 4->4; per-device shapes kept (coupled op) | shrink: cannot "
            "fit 8x4: op hard-codes galaxy cores up to row 9 (semaphore mcast ranges, fixed i"
            "nput grid)"
        ),
        "id": "00_1x8x8x128_bf16_hs-l1_mesh1x4_17eb0d",
        "kernel_key": ["AllGatherConcatProgramFactory", "Ring", "n4", "axis1"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1685"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_gather_concat(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
