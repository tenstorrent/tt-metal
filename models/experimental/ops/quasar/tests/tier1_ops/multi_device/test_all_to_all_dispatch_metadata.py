# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_to_all_dispatch_metadata`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_to_all_dispatch_metadata"

CASES = [
    {
        "op": "ttnn.experimental.all_to_all_dispatch_metadata",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy", "wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [32, 1, 1, 2880],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 1, 1, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 1, 1, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 128],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 2},
            "output_tensors": {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 128, 2880],
                        "dtype": "BFLOAT16",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 128, 4],
                        "dtype": "UINT16",
                        "layout": "ROW_MAJOR",
                        "mem": {
                            "layout": "HEIGHT_SHARDED",
                            "buffer": "L1",
                            "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 4], "orientation": "ROW_MAJOR"},
                        },
                    },
                    {
                        "k": "t",
                        "shape": [1, 128, 4],
                        "dtype": "BFLOAT16",
                        "layout": "ROW_MAJOR",
                        "mem": {
                            "layout": "HEIGHT_SHARDED",
                            "buffer": "L1",
                            "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 4], "orientation": "ROW_MAJOR"},
                        },
                    },
                ],
            },
            "dispatch_algorithm": {"k": "lit", "v": "DispatchAlgorithm.SPARSE_UNICAST"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 128, 2880],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 128, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 4], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 128, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 4], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "notes": (
            "cross_device_semaphore omitted; metadata shard core = bottom-right compute core "
            "(grid.x-1, grid.y-1), (6,9) assumed for a 7x10 Galaxy WH grid | mesh normalized "
            "from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; MoE shapes rescale"
            "d (experts/device kept; regenerate index values < E'); per-device shapes kept (c"
            "oupled op) | shrink: core grids remapped into 8x4 (shard counts/shapes kept)"
        ),
        "ccl": {"cluster_axis": 1, "topology": None, "num_links": 2, "dim": None, "ring_size": 4, "wraps": True},
        "id": "00_32x1x1x2880_bf16_i-l1_mesh1x4_b8e98f",
        "kernel_key": [
            "AllToAllDispatchMetadataSparse",
            "DISPATCH_ALGORITHM:DispatchAlgorithm.SPARSE_UNICAST",
            "-",
            "-",
            "Ring",
            "ring_even",
            "axis1",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:134"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_to_all_dispatch_metadata(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
