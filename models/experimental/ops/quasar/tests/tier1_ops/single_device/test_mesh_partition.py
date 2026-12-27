# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.mesh_partition`` (single device).

6 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 80 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v,
wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.mesh_partition"

CASES = [
    {
        "op": "ttnn.mesh_partition",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 3}, "cluster_axis": {"k": "lit", "v": 0}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh kept (axis)",
        "id": "00_1x1x1x1x32_bf16_i-dram_24cf7f",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis0", "ROW_MAJOR", "il"],
        "covers": {
            "models": ["dit-common", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 31,
            "sources": [
                "models/tt_dit/models/vae/vae_wan2_1.py:281",
                "models/tt_dit/models/vae/vae_wan2_1.py:285",
                "models/tt_dit/tests/unit/test_planar_concat.py:208",
            ],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 1}, "cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [2, 2]->[2, 1] ring 2->2 | mesh normalized from [2, 1] (axis None)",
        "ccl": {"ring_size": 2, "wraps": False},
        "id": "01_1x64_f32_i-dram_7a6f2a",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis0", "TILE", "il"],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/encoders/transformer.py:1477", "models/tt_dit/encoders/transformer.py:530"],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 4}, "cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "mesh normalized from [2, 1] (axis None) | shrink: mesh kept (axis)",
        "ccl": {"ring_size": 2, "wraps": False},
        "id": "02_1x1x1x1x64_bf16_i-dram_2d56ff",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis1", "ROW_MAJOR", "il"],
        "covers": {
            "models": ["dit-common", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 37,
            "sources": [
                "models/tt_dit/models/vae/vae_wan2_1.py:224",
                "models/tt_dit/models/vae/vae_wan2_1.py:281",
                "models/tt_dit/models/vae/vae_wan2_1.py:285",
                "models/tt_dit/tests/unit/test_planar_concat.py:209",
            ],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}, "cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [4, 8]->[1, 2] ring 8->2",
        "ccl": {"ring_size": 2, "wraps": False},
        "id": "03_1x32x64_bf16_i-dram_4c1707",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis1", "TILE", "il"],
        "covers": {
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 2,
            "sources": [
                "models/tt_dit/encoders/gemma/embeddings_connector.py:166",
                "models/tt_dit/encoders/gemma/embeddings_connector.py:167",
            ],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 3]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [3, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 0}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("mesh_partition over all devices (no cluster_axis) | shrink: mesh [1, 4]->[1, 3] " "ring 4->3"),
        "ccl": {"ring_size": 3, "wraps": True},
        "id": "04_3x1x32_bf16_i-dram_29f87e",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis_none_1d", "ROW_MAJOR", "il"],
        "covers": {
            "models": ["wan-2.2-t2v"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/models/vae/vae_wan2_1.py:226"],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "unit_vae/vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [3, 3]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [9, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 0}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("mesh_partition over all devices (no cluster_axis) | shrink: mesh [4, 8]->[3, 3] " "ring 32->9"),
        "ccl": {"ring_size": 9, "wraps": True},
        "id": "05_9x1x32_bf16_i-dram_26d7a2",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis_none_2d", "ROW_MAJOR", "il"],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/models/vae/vae_wan2_1.py:226"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_mesh_partition(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
