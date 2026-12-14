# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.high_bw_all_gather`` (multi-device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 31 statically extracted call(s) made by the tier-1 model tests of:
kimi-k2.7-rmsnorm, minimax-m3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.high_bw_all_gather"

CASES = [
    {
        "op": "ttnn.experimental.high_bw_all_gather",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "output_tensor": {
                "k": "t",
                "shape": [1, 1, 96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 2},
            "input_batch_index": {"k": "lit", "v": None},
            "gathered_dim_size": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "persistent output buffer = CCLManager.get_high_bw_gather_buffer (ttnn.zeros DRAM"
            "); msa_sp_attention_nocache k gather (exact size) | persistent output buffer = C"
            "CLManager.get_high_bw_gather_buffer (ttnn.zeros DRAM); msa_sp_attention_nocache "
            "v gather (exact size) | persistent output buffer = CCLManager.get_high_bw_gather"
            "_buffer (ttnn.zeros DRAM); msa_sp_attention_nocache index_k gather (exact size) "
            "| mesh normalized from [8, 4] (axis 0) | shrink: mesh [4, 8]->[1, 3] ring 8->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "id": "00_1x1x32x32_bf16_i-dram_mesh1x3_cbdf71",
        "kernel_key": ["HighBwAllGatherFabricFactory", "axis_line", "axis1", "interleaved_in", "TILE", []],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 10,
            "sources": ["models/demos/minimax_m3/tt/attention/msa.py:54"],
        },
    },
    {
        "op": "ttnn.experimental.high_bw_all_gather",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "output_tensor": {
                "k": "t",
                "shape": [1, 1, 192, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 2},
            "input_batch_index": {"k": "lit", "v": 1},
            "gathered_dim_size": {"k": "lit", "v": 96},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 192, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "persistent output buffer = CCLManager.get_high_bw_gather_buffer (ttnn.zeros DRAM"
            "); TP-dedup index_k: TP-inner gather (FABRIC_1D route) | shrink: mesh [8, 4]->[1"
            ", 3] ring 4->3 | shrink: coupled per-device shapes cut (nd-sharded input [2,1,64"
            ",128] -> out [1, 1, 192, 128], gathered_dim_size 96)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "id": "01_2x1x64x128_bf16_nd-dram_mesh1x3_e0847e",
        "kernel_key": [
            "HighBwAllGatherFabricFactory",
            "axis_line",
            "axis1",
            "nd_sharded_in",
            "TILE",
            ["input_batch_index"],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 9,
            "sources": [
                "models/demos/minimax_m3/tt/attention/msa.py:405",
                "models/demos/minimax_m3/tt/attention/msa.py:54",
            ],
        },
    },
    {
        "op": "ttnn.experimental.high_bw_all_gather",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "output_tensor": {
                "k": "t",
                "shape": [1, 1, 192, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 2},
            "input_batch_index": {"k": "lit", "v": 0},
            "gathered_dim_size": {"k": "lit", "v": 96},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 192, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "persistent output buffer = CCLManager.get_high_bw_gather_buffer (ttnn.zeros DRAM"
            "); TP-dedup index_k: TP-inner gather (FABRIC_1D route) | shrink: mesh [8, 4]->[1"
            ", 3] ring 4->3 | shrink: coupled per-device shapes cut (nd-sharded input [1,1,64"
            ",128] -> out [1, 1, 192, 128], gathered_dim_size 96)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 3, "wraps": True},
        "id": "02_1x1x64x128_bf16_nd-dram_mesh1x3_647fa9",
        "kernel_key": ["HighBwAllGatherFabricFactory", "axis_line", "axis1", "nd_sharded_in", "TILE", []],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 10,
            "sources": [
                "models/demos/minimax_m3/tt/attention/msa.py:405",
                "models/demos/minimax_m3/tt/attention/msa.py:54",
            ],
        },
    },
    {
        "models": ["kimi-k2.7-rmsnorm"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_galaxy"]},
        "op": "ttnn.experimental.high_bw_all_gather",
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "output_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "cluster_axis": {"k": "lit", "v": 1},
            "num_links": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "input tensor topology is 2D (ShardTensor2dMesh dims (2,3)) so _supports_high_bw_"
            "all_gather is True -> high_bw path (not ttnn.all_gather). output_tensor prealloc"
            "ated via ttnn.empty (DRAM) once per norm instance; no topology kwarg passed. | s"
            "hrink: mesh [8, 4]->[1, 4] ring 4->4"
        ),
        "id": "03_1x1x32x32_bf16_i-dram_mesh1x4_b84c47",
        "kernel_key": ["HighBwAllGatherFabricFactory", "axis_ring", "axis1", "interleaved_in", "TILE", []],
        "covers": {
            "models": ["kimi-k2.7-rmsnorm"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3_d_p/tt/tt_distributed_rms_norm.py:371"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_high_bw_all_gather(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
