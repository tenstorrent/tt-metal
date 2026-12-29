# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.all_reduce`` (multi-device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 30 statically extracted call(s) made by the tier-1 model tests of:
glm53-flash, gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.all_reduce"

CASES = [
    {
        "op": "ttnn.all_reduce",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "shrink: mesh [1, 8]->[1, 4] ring 8->4; bfp->MXFP8_E4M3 (MX acceptance of this op"
            " not verified on device)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": None, "ring_size": 4, "wraps": True},
        "id": "00_1x1x1x32_mxfp8_i-l1_mesh1x4_ce0aff",
        "kernel_key": ["all_reduce:all_gather+local_sum", "ring_even", "axis1", "in_il"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 16,
            "sources": [
                "models/demos/gpt_oss/tt/attention/decode.py:317",
                "models/demos/gpt_oss/tt/batched_prefill.py:259",
                "models/demos/gpt_oss/tt/experts/operations.py:71",
                "models/demos/gpt_oss/tt/experts/operations.py:96",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:233",
            ],
        },
    },
    {
        "op": "ttnn.all_reduce",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "batch-1 reference per user (3 users, same shape) | batch-1 reference, users 0,5,"
            "31 | shrink: bfp->MXFP8_E4M3 (MX acceptance of this op not verified on device); "
            "mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": None, "ring_size": 4, "wraps": True},
        "id": "01_1x1x128x2880_mxfp8_i-dram_mesh1x4_0c3d8f",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterMinimalDirect", "ring_even", "axis1", "staging_readback", "init_sync"],
            ["AllGatherMulticastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": [
                "models/demos/gpt_oss/tests/unit/test_batched_prefill.py:91",
                "models/demos/gpt_oss/tt/experts/operations.py:96",
            ],
        },
    },
    {
        "op": "ttnn.all_reduce",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_llmbox", "bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 1440],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 1440],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("shrink: bfp->MXFP8_E4M3 (MX acceptance of this op not verified on device); mesh " "kept (axis)"),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": None, "ring_size": 4, "wraps": False},
        "id": "02_1x1x128x1440_mxfp8_i-dram_mesh1x4_bbf624",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Line", "line3+", "dimN_kernels", "dim2", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherMulticastFactory", "line3+", "Linear", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": [
                "models/demos/gpt_oss/tests/unit/test_ccl_manager.py:120",
                "models/demos/gpt_oss/tt/experts_throughput/prefill.py:497",
            ],
        },
    },
    {
        "op": "ttnn.all_reduce",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_llmbox", "bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 512, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 512, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("shrink: bfp->MXFP8_E4M3 (MX acceptance of this op not verified on device); mesh " "kept (axis)"),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": None, "ring_size": 4, "wraps": False},
        "id": "03_1x1x512x2880_mxfp8_i-dram_mesh1x4_6c1347",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Line", "line3+", "dimN_kernels", "dim2", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherUnicastFactory", "line3+", "Linear", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": ["models/demos/gpt_oss/tests/unit/test_ccl_manager.py:120"],
        },
    },
    {
        "op": "ttnn.all_reduce",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 4},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "shrink: mesh [4, 8]->[1, 4] ring 8->4; bfp->MXFP8_E4M3 (MX acceptance of this op"
            " not verified on device)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 4, "dim": None, "ring_size": 4, "wraps": True},
        "id": "04_1x1x256x2880_mxfp8_i-dram_mesh1x4_7de499",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Ring", "ring_even", "dimN_kernels", "dim2", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherMulticastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts/operations.py:96"],
        },
    },
    {
        "op": "ttnn.all_reduce",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_links": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "batch-1 reference per user (3 users, same shape) | batch-1 reference, users 0,5,"
            "31 | shrink: bfp->MXFP8_E4M3 (MX acceptance of this op not verified on device); "
            "mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": None, "ring_size": 4, "wraps": True},
        "id": "05_1x1x256x2880_mxfp8_i-dram_mesh1x4_a26226",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Ring", "ring_even", "dimN_kernels", "dim2", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherUnicastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 6,
            "sources": [
                "models/demos/gpt_oss/tests/unit/test_batched_prefill.py:91",
                "models/demos/gpt_oss/tt/experts/operations.py:96",
            ],
        },
    },
    {
        "op": "ttnn.all_reduce",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": None, "num_links": None, "dim": None, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); prefill TP a"
            "ll-reduce (in_prefill -> generic ttnn.all_reduce; decode uses fabric RowExchange"
            " generic op instead); rows of DSA o_proj / MoE output | shrink: mesh [8, 4]->[1,"
            " 4] ring 4->4"
        ),
        "id": "06_1x1x256x2048_bf16_i-dram_mesh1x4_e1ee3d",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Ring", "ring_even", "dimN_kernels", "dim3", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherUnicastFactory", "ring_even", "Ring", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/demos/glm53_flash/tt/mesh.py:585"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_reduce(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
