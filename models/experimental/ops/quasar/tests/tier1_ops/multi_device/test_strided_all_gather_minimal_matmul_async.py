# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.strided_all_gather_minimal_matmul_async`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 10 statically extracted call(s) made by the tier-1 model tests of:
ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.strided_all_gather_minimal_matmul_async"

CASES = [
    {
        "op": "ttnn.experimental.strided_all_gather_minimal_matmul_async",
        "models": ["ltx-2.3"],
        "phase": "unit",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1024, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "persistent_output_buffer": {"k": "lit", "v": "ping-pong persistent"},
            "dim": {"k": "lit", "v": 3},
            "strided_all_gather_core_grid_offset": {"k": "lit", "v": [0, 1]},
            "num_links": {"k": "lit", "v": 2},
            "memory_config_ag": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "bias": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "M_block_size": 16,
                    "K_block_size": 8,
                    "N_block_size": 4,
                    "subblock_h": 2,
                    "subblock_w": 2,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "memory_config_mm": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "num_workers_per_link": {"k": "lit", "v": 3},
            "num_buffers_per_channel": {"k": "lit", "v": 8},
            "read_local_slice_from_input": {"k": "lit", "v": True},
            "chunks": {"k": "lit", "v": 1},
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
            "fabric-bound shape hit in utils/matmul.py fabric_agmm_configs (M wildcard). [tex"
            "t_v] to_q | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] r"
            "ing 4->4; per-device shapes kept (coupled op) | shrink: compute grid + CCL worke"
            "r offset placed inside 8x4 | shrink: coupled per-device shapes cut (M=64 K_local"
            "=256 N=256)"
        ),
        "id": "00_1x1x64x256_bf16_i-dram_mesh1x4_2ce48d",
        "kernel_key": [
            "StridedAllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "ring_even",
            "axis1",
            ["bias", "read_local_slice"],
            "agg:Auto",
        ],
        "covers": {"models": ["ltx-2.3"], "merged_calls": 2, "sources": ["models/tt_dit/layers/linear.py:326"]},
    },
    {
        "op": "ttnn.experimental.strided_all_gather_minimal_matmul_async",
        "models": ["ltx-2.3-pro-i2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1024, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "persistent_output_buffer": {"k": "lit", "v": "ping-pong persistent"},
            "dim": {"k": "lit", "v": 3},
            "strided_all_gather_core_grid_offset": {"k": "lit", "v": [0, 1]},
            "num_links": {"k": "lit", "v": 2},
            "memory_config_ag": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "bias": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "M_block_size": 16,
                    "K_block_size": 8,
                    "N_block_size": 4,
                    "subblock_h": 2,
                    "subblock_w": 2,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "memory_config_mm": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "num_workers_per_link": {"k": "lit", "v": 3},
            "num_buffers_per_channel": {"k": "lit", "v": 8},
            "read_local_slice_from_input": {"k": "lit", "v": True},
            "chunks": {"k": "lit", "v": 1},
            "fused_ternary_input_a": {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "fused_ternary_input_b": {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "fused_ternary_scalar": {"k": "lit", "v": 1.0},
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
            "fabric-bound shape hit in utils/matmul.py fabric_agmm_configs (M wildcard). [sel"
            "f_v] to_out fused AG+mm+addcmul (fused_ternary residual/gate) | fabric-bound sha"
            "pe hit in utils/matmul.py fabric_agmm_configs (M wildcard). [text_v] to_out fuse"
            "d AG+mm+addcmul (fused_ternary residual/gate) | mesh normalized from [4, 8] (axi"
            "s 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; per-device shapes kept (coupled op"
            ") | shrink: compute grid + CCL worker offset placed inside 8x4 | shrink: coupled"
            " per-device shapes cut (M=64 K_local=256 N=256)"
        ),
        "id": "01_1x1x64x256_bf16_i-dram_mesh1x4_0f69df",
        "kernel_key": [
            "StridedAllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "ring_even",
            "axis1",
            ["bias", "ternary", "read_local_slice"],
            "agg:Auto",
        ],
        "covers": {
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 8,
            "sources": ["models/tt_dit/models/transformers/ltx/attention_ltx.py:476"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_strided_all_gather_minimal_matmul_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
