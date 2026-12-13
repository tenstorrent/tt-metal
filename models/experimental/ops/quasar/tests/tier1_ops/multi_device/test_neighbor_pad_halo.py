# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.neighbor_pad_halo`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 65 statically extracted call(s) made by the tier-1 model tests of:
ltx-2.3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.neighbor_pad_halo"

CASES = [
    {
        "op": "ttnn.experimental.neighbor_pad_halo",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [3, 3], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 4},
        "args": [
            {
                "k": "t",
                "shape": [1, 3, 8, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [108, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "np_padding_h": {"k": "lit", "v": 1},
            "np_padding_w": {"k": "lit", "v": 1},
            "np_cluster_axis": {"k": "lit", "v": 0},
            "np_num_links": {"k": "lit", "v": 2},
            "np_topology": {"k": "lit", "v": "Linear"},
            "np_pad_dim2": {"k": "lit", "v": 3},
            "np_pad2_left": {"k": "lit", "v": 1},
            "np_pad2_right": {"k": "lit", "v": 1},
            "np_pad2_cluster_axis": {"k": "lit", "v": 1},
            "np_pad2_num_links": {"k": "lit", "v": 2},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "input_pad_h": {"k": "lit", "v": 0},
            "input_pad_w": {"k": "lit", "v": 0},
            "padded_output": {
                "k": "t",
                "shape": [1, 3, 10, 10, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": (
            "H+W halo exchange into compact ping-pong buffer [T*(2*W_dev + 2*(H_dev+2)), C]; "
            "fused interior copy into padded_output | mesh normalized from [4, 8] (axis 0) | "
            "shrink: shrunk (key preserved)"
        ),
        "id": "00_1x3x8x8x64_bf16_i-dram_mesh3x3_c0fe29",
        "kernel_key": [
            "NpHaloProgramFactory",
            ["NpHaloProgramFactory"],
            ["padding_mode", "zeros"],
            ["padded_input", False],
            ["fused_interior_copy", True],
            ["h_line", "line3+"],
            ["w_line", "line3+"],
        ],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 42,
            "sources": [
                (
                    "models/tt_dit/parallel/manager.py:641 (neighbor_pad_halo_only via models/tt_dit/"
                    "models/vae/vae_ltx.py:323)"
                )
            ],
        },
    },
    {
        "op": "ttnn.experimental.neighbor_pad_halo",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [3, 3], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 4},
        "args": [
            {
                "k": "t",
                "shape": [1, 3, 6, 6, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [60, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "np_padding_h": {"k": "lit", "v": 1},
            "np_padding_w": {"k": "lit", "v": 1},
            "np_cluster_axis": {"k": "lit", "v": 0},
            "np_num_links": {"k": "lit", "v": 2},
            "np_topology": {"k": "lit", "v": "Linear"},
            "np_pad_dim2": {"k": "lit", "v": 3},
            "np_pad2_left": {"k": "lit", "v": 1},
            "np_pad2_right": {"k": "lit", "v": 1},
            "np_pad2_cluster_axis": {"k": "lit", "v": 1},
            "np_pad2_num_links": {"k": "lit", "v": 2},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "input_pad_h": {"k": "lit", "v": 1},
            "input_pad_w": {"k": "lit", "v": 1},
        },
        "outs": [],
        "notes": (
            "H+W halo exchange into compact ping-pong buffer [T*(2*W_dev + 2*(H_dev+2)), C]; "
            "border-only (input already padded) | mesh normalized from [4, 8] (axis 0) | shri"
            "nk: shrunk (key preserved)"
        ),
        "id": "01_1x3x6x6x256_bf16_i-dram_mesh3x3_7632a1",
        "kernel_key": [
            "NpHaloProgramFactory",
            ["NpHaloProgramFactory"],
            ["padding_mode", "zeros"],
            ["padded_input", True],
            ["fused_interior_copy", False],
            ["h_line", "line3+"],
            ["w_line", "line3+"],
        ],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 23,
            "sources": [
                (
                    "models/tt_dit/parallel/manager.py:641 (neighbor_pad_halo_only via models/tt_dit/"
                    "models/vae/vae_ltx.py:323)"
                )
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_neighbor_pad_halo(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
