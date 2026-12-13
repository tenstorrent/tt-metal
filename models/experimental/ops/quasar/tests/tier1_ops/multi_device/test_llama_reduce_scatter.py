# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.llama_reduce_scatter`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.llama_reduce_scatter"

CASES = [
    {
        "op": "ttnn.experimental.llama_reduce_scatter",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 640],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[0, 0, 0, 0], [4, 0, 4, 0], [1, 0, 2, 0]],
                        "shape": [32, 160],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 2560],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[1, 1, 3, 1], [1, 2, 3, 2], [1, 3, 2, 3]],
                        "shape": [32, 512],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            {"k": "lit", "v": 3},
            {"k": "lit", "v": "global_semaphore"},
            {"k": "lit", "v": "worker SubDeviceId"},
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[1, 0, 3, 0], [1, 1, 2, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "topology": {"k": "lit", "v": "Ring"},
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 160],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 3, 0], [1, 1, 2, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "FF3 reduce-scatter (persistent interim buffer REDUCE_SCATTER_INTERIM_MEMCFG) (Qw"
            "en3-32B dims; derived from qwen_model_config.py) | shrink: mesh [8, 4]->[1, 4] r"
            "ing 4->4; bfp->MXFP8_E4M3 (MX acceptance of this op not verified on device); per"
            "-device shapes kept (coupled op) | shrink: sharded widths cut to a few cores per"
            " device, grids remapped into 8x4 (_shape_llama_rs)"
        ),
        "id": "00_1x1x32x640_mxfp8_ws-l1_mesh1x4_4496ab",
        "kernel_key": [
            "LlamaReduceScatterDeviceOperation::LlamaReduceScatterAdd",
            "-",
            "DEVICE_ORDER:Ring",
            "n4",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1342"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_llama_reduce_scatter(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
