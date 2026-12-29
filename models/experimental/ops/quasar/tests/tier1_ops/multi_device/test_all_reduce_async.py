# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_reduce_async`` (multi-device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 22 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_reduce_async"

CASES = [
    {
        "op": "ttnn.experimental.all_reduce_async",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["bh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 2, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 1024],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 2, 0]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "multi_device_global_semaphore": {"k": "lit", "v": "global_semaphore"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[1, 0, 2, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "topology": {"k": "lit", "v": "Ring"},
            "subdevice_id": {"k": "lit", "v": "worker"},
            "use_noc1_only": {"k": "lit", "v": False},
            "use_optimal_ccl_for_llama": {"k": "lit", "v": True},
            "fp32_dest_acc": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 2, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "BH unfused-CCL path: QKV partial all-reduce over columns (persistent axis-1 buff"
            "er; shape approximate) | shrink: mesh [8, 4]->[1, 4] ring 4->4; bfp->MXFP8_E4M3 "
            "(MX acceptance of this op not verified on device); per-device shapes kept (coupl"
            "ed op) | shrink: sharded widths cut to a few cores per device, grids remapped in"
            "to 8x4 (_shape_llama_all_reduce)"
        ),
        "id": "00_1x1x32x128_mxfp8_ws-l1_mesh1x4_c75fe0",
        "kernel_key": ["AllReduceAsyncMeshWorkloadFactory", "two_phase", "ring_even", "Ring", "axis1", "-", "-"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 4,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:911"],
        },
    },
    {
        "op": "ttnn.experimental.all_reduce_async",
        "models": ["llama3.3-70b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1024],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0], [1, 1, 1, 1]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 4096],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0], [1, 1, 1, 1]], "shape": [32, 2048], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "mesh_device": {"k": "lit", "v": "mesh_device"},
            "multi_device_global_semaphore": {"k": "lit", "v": "global_semaphore"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[1, 0, 1, 0], [1, 1, 1, 1]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "topology": {"k": "lit", "v": "Ring"},
            "subdevice_id": {"k": "lit", "v": "worker"},
            "use_noc1_only": {"k": "lit", "v": False},
            "use_optimal_ccl_for_llama": {"k": "lit", "v": True},
            "fp32_dest_acc": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1024],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 1, 0], [1, 1, 1, 1]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "LM head K-reduction over 4 columns; persistent lm_head buffer moved DRAM->width-"
            "sharded on sub_core_grids at setup | shrink: mesh [8, 4]->[1, 4] ring 4->4; bfp-"
            ">MXFP8_E4M3 (MX acceptance of this op not verified on device); per-device shapes"
            " kept (coupled op) | shrink: sharded widths cut to a few cores per device, grids"
            " remapped into 8x4 (_shape_llama_all_reduce)"
        ),
        "id": "01_1x1x32x1024_mxfp8_ws-l1_mesh1x4_c52dfd",
        "kernel_key": ["AllReduceAsyncMeshWorkloadFactory", "two_phase", "ring_even", "Ring", "axis1", "-", "fp32_acc"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:911"],
        },
    },
    {
        "op": "ttnn.experimental.all_reduce_async",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1408],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "math_op": {"k": "lit", "v": "Sum"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "barrier_semaphores": {"k": "lit", "v": "<manager semaphores>"},
            "rs_global_semaphores": {"k": "lit", "v": "<manager>"},
            "ag_global_semaphores": {"k": "lit", "v": "<manager>"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1408],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "composite all-reduce (one-shot off, async off, gather-sum off by default) | shri" "nk: mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "02_1x1x1x1408_bf16_i-dram_mesh1x4_a75c1f",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["LineReduceScatterProgramFactory", "line3+", "dimN_kernels", "dim3", "-", "-", "-", "-", "mux", "axis1"],
            ["DefaultMeshWorkloadFactory", "line3+", "Linear", "axis1", "-", "-", "mux", "fwd", "gather_dim3"],
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 3,
            "sources": [
                "models/demos/gemma4/tt/ccl.py:717 (sync_all_reduce via ccl_allreduce: o_proj / d" "own / experts)"
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_reduce_async",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1408],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "math_op": {"k": "lit", "v": "Sum"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1408],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh kept (axis)",
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "03_1x1x1x1408_bf16_i-dram_mesh1x4_017aef",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Line", "line3+", "dimN_kernels", "dim3", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherMulticastFactory", "line3+", "Linear", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 6,
            "sources": ["models/demos/gemma4/tt/ccl.py:717"],
        },
    },
    {
        "op": "ttnn.experimental.all_reduce_async",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2816],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "math_op": {"k": "lit", "v": "Sum"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 256, 2816],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "o_proj / down (/ experts) TP all-reduce without seq-parallel (no build profile i"
            "n module tests) | shrink: mesh kept (axis)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "04_1x1x256x2816_bf16_i-dram_mesh1x4_908b7e",
        "kernel_key": [
            "all_reduce:reduce_scatter+all_gather",
            "-",
            ["ReduceScatterProgram/Line", "line3+", "dimN_kernels", "dim3", "-", "-", "-", "-", "mux", "axis1"],
            ["AllGatherUnicastFactory", "line3+", "Linear", "fabric1d", "axis1"],
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 6,
            "sources": ["models/demos/gemma4/tt/ccl.py:717"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_reduce_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
