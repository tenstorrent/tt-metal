# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.neighbor_pad_async`` (multi-device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 598 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.neighbor_pad_async"

CASES = [
    {
        "op": "ttnn.experimental.neighbor_pad_async",
        "models": ["flux.2-dev"],
        "phase": "unit_vae/vae",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2]},
            {"k": "lit", "v": [1]},
            {"k": "lit", "v": [1]},
            {"k": "lit", "v": "zeros"},
            {"k": "lit", "v": [1]},
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": [1]},
            "topology": {"k": "lit", "v": "Linear"},
            "logical_h": {"k": "lit", "v": 0},
            "t_front_pad": {"k": "lit", "v": 0},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 18, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "VaeConv2d SP H-halo; num_links=min(prod(dims above H)=1, ccl.num_links) | shrink"
            ": mesh [4, 8]->[1, 2] ring 8->2; per-device shapes kept (coupled op)"
        ),
        "id": "00_1x1x16x128x32_bf16_i-dram_mesh1x2_611dba",
        "kernel_key": ["NeighborPadAsyncMeshWorkloadFactory", "one_pad_dim", "line2+", "axis1", "mode:zeros", "-"],
        "covers": {
            "models": ["flux.2-dev", "wan-2.2-t2v"],
            "merged_calls": 81,
            "sources": [
                "models/tt_dit/models/vae/vae.py:390 -> models/tt_dit/parallel/manager.py:842",
                ("models/tt_dit/parallel/manager.py:842 (models/tt_dit/models/vae/vae_wan2_1.py:46" "3)"),
                ("models/tt_dit/parallel/manager.py:842 (models/tt_dit/models/vae/vae_wan2_1.py:87" "6)"),
            ],
        },
    },
    {
        "op": "ttnn.experimental.neighbor_pad_async",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 15, 104, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2]},
            {"k": "lit", "v": [1]},
            {"k": "lit", "v": [1]},
            {"k": "lit", "v": "zeros"},
            {"k": "lit", "v": [1]},
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": [1]},
            "topology": {"k": "lit", "v": "Linear"},
            "persistent_output_buffer": {"k": "lit", "v": "np ping-pong persistent (zero-filled)"},
            "logical_h": {"k": "lit", "v": 0},
            "t_front_pad": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 3, 17, 104, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "halo exchange dims=[2] axes=[1] (2-phase H then W) | shrink: mesh [1, 4]->[1, 2]"
            " ring 4->2; per-device shapes kept (coupled op)"
        ),
        "id": "01_1x1x15x104x32_bf16_i-dram_mesh1x2_f5a035",
        "kernel_key": [
            "NeighborPadAsyncMeshWorkloadFactory",
            "one_pad_dim",
            "line2+",
            "axis1",
            "mode:zeros",
            "t_front_pad",
        ],
        "covers": {
            "models": ["wan-2.2-t2v"],
            "merged_calls": 46,
            "sources": ["models/tt_dit/parallel/manager.py:842 (models/tt_dit/models/vae/vae_wan2_1.py:46" "3)"],
        },
    },
    {
        "op": "ttnn.experimental.neighbor_pad_async",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "unit_vae/vae",
        "mesh": {"shape": [2, 2], "skus": ["wh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 3, 15, 13, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2, 3]},
            {"k": "lit", "v": [1, 1]},
            {"k": "lit", "v": [1, 1]},
            {"k": "lit", "v": "zeros"},
            {"k": "lit", "v": [0, 1]},
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Linear"},
            "persistent_output_buffer": {"k": "lit", "v": "np ping-pong persistent (zero-filled)"},
            "logical_h": {"k": "lit", "v": 0},
            "t_front_pad": {"k": "lit", "v": 0},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 3, 17, 15, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "halo exchange dims=[2, 3] axes=[0, 1] (2-phase H then W) | mesh normalized from "
            "[4, 8] (axis 0) | shrink: mesh [8, 4]->[2, 2] ring 4->2; per-device shapes kept "
            "(coupled op)"
        ),
        "id": "02_1x3x15x13x32_bf16_i-dram_mesh2x2_a8dd64",
        "kernel_key": ["NeighborPadAsyncMeshWorkloadFactory", "two_pad_dims", "line2+", "axis1", "mode:zeros", "-"],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 226,
            "sources": [
                ("models/tt_dit/parallel/manager.py:842 (models/tt_dit/models/vae/vae_wan2_1.py:46" "3)"),
                ("models/tt_dit/parallel/manager.py:842 (models/tt_dit/models/vae/vae_wan2_1.py:87" "6)"),
            ],
        },
    },
    {
        "op": "ttnn.experimental.neighbor_pad_async",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "unit_vae/vae",
        "mesh": {"shape": [2, 2], "skus": ["wh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 2, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 15, 13, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2, 3]},
            {"k": "lit", "v": [1, 1]},
            {"k": "lit", "v": [1, 1]},
            {"k": "lit", "v": "zeros"},
            {"k": "lit", "v": [0, 1]},
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": [1, 4]},
            "topology": {"k": "lit", "v": "Linear"},
            "persistent_output_buffer": {"k": "lit", "v": "np ping-pong persistent (zero-filled)"},
            "logical_h": {"k": "lit", "v": 0},
            "t_front_pad": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 3, 17, 15, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "halo exchange dims=[2, 3] axes=[0, 1] (2-phase H then W) | mesh normalized from "
            "[4, 8] (axis 0) | shrink: mesh [8, 4]->[2, 2] ring 4->2; per-device shapes kept "
            "(coupled op)"
        ),
        "id": "03_1x1x15x13x32_bf16_i-dram_mesh2x2_2911f4",
        "kernel_key": [
            "NeighborPadAsyncMeshWorkloadFactory",
            "two_pad_dims",
            "line2+",
            "axis1",
            "mode:zeros",
            "t_front_pad",
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 245,
            "sources": ["models/tt_dit/parallel/manager.py:842 (models/tt_dit/models/vae/vae_wan2_1.py:46" "3)"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_neighbor_pad_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
