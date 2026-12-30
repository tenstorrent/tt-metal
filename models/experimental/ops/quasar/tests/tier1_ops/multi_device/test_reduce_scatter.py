# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.reduce_scatter`` (multi-device).

6 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 39 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, llama3.3-70b-galaxy, qwen3-32b-galaxy,
z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.reduce_scatter"

CASES = [
    {
        "op": "ttnn.reduce_scatter",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 0},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "num_links": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4",
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 0, "ring_size": 4, "wraps": True},
        "id": "00_128x32_bf16_i-dram_mesh1x4_dc9727",
        "kernel_key": ["ReduceScatterMinimalDirect", "ring_even", "axis1", "ARRIVALS_IN_CB", "init_sync"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 4,
            "sources": ["models/demos/gpt_oss/tt/experts/prefill.py:43"],
        },
    },
    {
        "op": "ttnn.reduce_scatter",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy"]},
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
            "dim": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "num_links": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 2880],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "_reshard_for_sequence_parallel: replicated input -> SP rows, rescaled by 1/sp | "
            "mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; bf"
            "p->MXFP8_E4M3 (MX acceptance of this op not verified on device)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "id": "01_1x1x128x2880_mxfp8_i-dram_mesh1x4_738fa9",
        "kernel_key": ["ReduceScatterMinimalDirect", "ring_even", "axis1", "staging_readback", "init_sync"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts/prefill.py:35"],
        },
    },
    {
        "op": "ttnn.reduce_scatter",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 3], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1056],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "use_l1_small_for_semaphores": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 352],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "TP partial sums of o_proj / down / experts (deferred_tp_reduce) | shrink: mesh [" "1, 4]->[1, 3] ring 4->3"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 3, "wraps": True},
        "id": "02_1x1x32x1056_bf16_i-dram_mesh1x3_6f191c",
        "kernel_key": [
            "ReduceScatterProgram/Line",
            "line3+",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 3,
            "sources": ["models/demos/gemma4/tt/ccl.py:910 (ccl_reduce_scatter_rows via layer.py:461,496)"],
        },
    },
    {
        "op": "ttnn.reduce_scatter",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy", "wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 2880],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "cluster_axis": {"k": "lit", "v": 1},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "num_links": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 2880],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "_reshard_for_sequence_parallel: replicated input -> SP rows, rescaled by 1/sp | "
            "mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "id": "03_1x1x128x2880_bf16_i-dram_mesh1x4_34dc75",
        "kernel_key": [
            "ReduceScatterProgram/Ring",
            "ring_even",
            "dimN_kernels",
            "dim2",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["glm53-flash", "gpt-oss-120b"],
            "merged_calls": 12,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_reduce",
                "models/demos/gpt_oss/tests/unit/test_batched_prefill.py:85",
                "models/demos/gpt_oss/tt/batched_prefill.py:93",
                "models/demos/gpt_oss/tt/experts/prefill.py:35",
                "models/demos/gpt_oss/tt/experts/prefill.py:43",
            ],
        },
    },
    {
        "op": "ttnn.reduce_scatter",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": None, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 640],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dim": {"k": "lit", "v": 3},
            "cluster_axis": {"k": "lit", "v": 1},
            "subdevice_id": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "num_links": {"k": "lit", "v": None},
            "topology": {"k": "lit", "v": "Ring"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 160],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "TP all-reduce = reduce_scatter + all_gather | shrink: mesh kept (axis)",
        "id": "04_1x1x32x640_bf16_i-dram_mesh1x4_5ce3ed",
        "kernel_key": [
            "ReduceScatterProgram/Ring",
            "ring_even",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "mux",
            "axis1",
        ],
        "covers": {
            "models": ["glm53-flash", "z-image-turbo"],
            "merged_calls": 2,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:last_row reduce",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:700",
            ],
        },
    },
    {
        "op": "ttnn.reduce_scatter",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 3},
        ],
        "kwargs": {
            "cluster_axis": {"k": "lit", "v": 1},
            "subdevice_id": {"k": "lit", "v": "worker"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "num_workers_per_link": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "prefill RS (QKV) with use_prefetcher=False (unit tests) | shrink: mesh [8, 4]->["
            "1, 4] ring 4->4; bfp->MXFP8_E4M3 (MX acceptance of this op not verified on devic"
            "e)"
        ),
        "id": "05_1x1x32x128_mxfp8_i-dram_mesh1x4_4f06ab",
        "kernel_key": [
            "ReduceScatterProgram/Ring",
            "ring_even",
            "dimN_kernels",
            "dim3",
            "-",
            "-",
            "-",
            "-",
            "no_mux",
            "axis1",
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 17,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:line_reduce_scatter"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_reduce_scatter(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
