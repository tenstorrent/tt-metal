# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.avg_pool2d`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
resnet50.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.avg_pool2d"

CASES = [
    {
        "op": "ttnn.avg_pool2d",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 49, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            "batch_size": {"k": "lit", "v": 1},
            "input_h": {"k": "lit", "v": 7},
            "input_w": {"k": "lit", "v": 7},
            "channels": {"k": "lit", "v": 64},
            "kernel_size": {"k": "lit", "v": [7, 7]},
            "stride": {"k": "lit", "v": [1, 1]},
            "padding": {"k": "lit", "v": [0, 0, 0, 0]},
            "output_layout": {"k": "layout", "v": "TILE"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                    "dst_full_sync_en": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "global 7x7 average pool; output mem follows input WIDTH sharding (inferred) | bf"
            "p-only path unreachable on Quasar: key ('qsr::Pool2D::MultiCore', ('halo[TILE,WS"
            ",nopad]', 'qsr::Pool2D::MultiCore'), ('pool', 'avg'), ('scheme', 'WIDTH_SHARDED'"
            "), ('in_tiled', True), ('out_tiled', True), ('large_kernel', True), ('last_tile_"
            "partial', False), ('wide_reduction', False), ('one_scalar_per_core', True), ('re"
            "turn_indices', False), ('zero_pages', True), ('cfg_dram', False)) -> ('qsr::Pool"
            "2D::MultiCore', ('halo[TILE,WS,nopad]', 'qsr::Pool2D::MultiCore'), ('pool', 'avg"
            "'), ('scheme', 'WIDTH_SHARDED'), ('in_tiled', True), ('out_tiled', True), ('larg"
            "e_kernel', True), ('last_tile_partial', False), ('wide_reduction', False), ('one"
            "_scalar_per_core', True), ('return_indices', False), ('zero_pages', False), ('cf"
            "g_dram', False)) | shrink: shrunk (key preserved)"
        ),
        "shrunk": {"key_changed_by_dtype": True},
        "key_changed_by_dtype": True,
        "id": "00_1x1x49x64_bf16_ws-l1_ee21a9",
        "kernel_key": [
            "qsr::Pool2D::MultiCore",
            ["halo[TILE,WS,nopad]", "qsr::Pool2D::MultiCore"],
            ["pool", "avg"],
            ["scheme", "WIDTH_SHARDED"],
            ["in_tiled", True],
            ["out_tiled", True],
            ["large_kernel", True],
            ["last_tile_partial", False],
            ["wide_reduction", False],
            ["one_scalar_per_core", True],
            ["return_indices", False],
            ["zero_pages", True],
            ["cfg_dram", False],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 3,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:894"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:760"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:937"),
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_avg_pool2d(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
