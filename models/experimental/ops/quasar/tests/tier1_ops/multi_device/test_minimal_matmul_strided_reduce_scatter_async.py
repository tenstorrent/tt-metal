# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.minimal_matmul_strided_reduce_scatter_async`` (multi-device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 23 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, gpt-oss-120b, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3,
wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async"

CASES = [
    {
        "op": "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [64, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dim": {"k": "lit", "v": 3},
            "mmrs_params": {
                "k": "cfg",
                "kind": "FusedMMRSConfig",
                "fields": {"blocking": "get_fused_mmrs_config(M=1024,K=2304,N=6144)", "mm_window_blocks": 2},
            },
            "memory_config_mm": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "rs_intermediate_mem_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "rs_output_mem_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "using_persistent_buffers": {"k": "lit", "v": True},
            "fused_ternary_scalar": {"k": "lit", "v": 1.0},
            "addcmul_input_tensor1": {
                "k": "t",
                "shape": [1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "addcmul_input_tensor2": {
                "k": "t",
                "shape": [1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "shrink: mesh [4, 8]->[1, 4] ring 8->4; per-device shapes kept (coupled op) | shr"
            "ink: coupled per-device shapes cut (M=64 K=64 N=1024)"
        ),
        "id": "00_1x1x64x64_bf16_i-dram_mesh1x4_5cd846",
        "kernel_key": [
            "MinimalMatmulStridedReduceScatterAsyncProgramFactory",
            "Ring",
            "ring_even",
            "axis1",
            ["FUSE_RS_ADDCMUL"],
            "-",
            "-",
        ],
        "covers": {"models": ["flux.2-dev"], "merged_calls": 4, "sources": ["models/tt_dit/layers/linear.py:802"]},
    },
    {
        "op": "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf", "wh_galaxy"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [64, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dim": {"k": "lit", "v": 3},
            "mmrs_params": {
                "k": "cfg",
                "kind": "FusedMMRSConfig",
                "fields": {"blocking": "get_fused_mmrs_config(M=9472,K=3456,N=5120)", "mm_window_blocks": 2},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "memory_config_mm": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "rs_intermediate_mem_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "rs_output_mem_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "using_persistent_buffers": {"k": "lit", "v": True},
            "fused_ternary_scalar": {"k": "lit", "v": 1.0},
            "addcmul_input_tensor1": {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "addcmul_input_tensor2": {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 1024],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; pe"
            "r-device shapes kept (coupled op) | shrink: coupled per-device shapes cut (M=64 "
            "K=64 N=1024)"
        ),
        "id": "01_1x1x64x64_bf16_i-dram_mesh1x4_c2d91b",
        "kernel_key": [
            "MinimalMatmulStridedReduceScatterAsyncProgramFactory",
            "Ring",
            "ring_even",
            "axis1",
            ["bias", "FUSE_RS_ADDCMUL"],
            "-",
            "-",
        ],
        "covers": {
            "models": [
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 17,
            "sources": ["models/tt_dit/layers/linear.py:802"],
        },
    },
    {
        "op": "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 256, 128],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [128, 3072],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 3},
            {"k": "lit", "v": "GlobalSemaphore x3 (rs ping-pong)"},
            {"k": "lit", "v": "CoreCoord(0, 2)"},
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "LoFi",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "num_links": {"k": "lit", "v": 1},
            "memory_config_mm": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "rs_output_mem_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "bias": {
                "k": "t",
                "shape": [3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "M_block_size": 4,
                    "K_block_size": 4,
                    "N_block_size": 6,
                    "subblock_h": 2,
                    "subblock_w": 2,
                    "compute_with_storage_grid_size": [8, 2],
                },
            },
            "barrier_semaphore": {"k": "lit", "v": "GlobalSemaphore (barrier)"},
            "chunk_width_in_mm_blocks": {"k": "lit", "v": 2},
            "num_workers_per_link": {"k": "lit", "v": 3},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 256, 3072],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 256, 768],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "WH only (BH gated off, #46181); M_tiles=32 (1024 rows) tuned config (4,4,4,6,2,2"
            ",2,3); compute config via init_device_compute_kernel_config(WH) | shrink: mesh ["
            "1, 8]->[1, 4] ring 8->4; bfp->MXFP8_E4M3 (MX acceptance of this op not verified "
            "on device); per-device shapes kept (coupled op) | shrink: coupled per-device sha"
            "pes cut (M=256 K=128 N=3072)"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "02_1x1x256x128_mxfp8_i-dram_mesh1x4_c81885",
        "kernel_key": [
            "MinimalMatmulStridedReduceScatterAsyncProgramFactory",
            "Ring",
            "ring_even",
            "axis1",
            ["bias"],
            "-",
            "-",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 2,
            "sources": ["models/demos/gpt_oss/tt/attention/operations.py:270"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_minimal_matmul_strided_reduce_scatter_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
