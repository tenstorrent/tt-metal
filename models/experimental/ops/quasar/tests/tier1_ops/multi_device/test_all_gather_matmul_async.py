# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_gather_matmul_async`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 3 statically extracted call(s) made by the tier-1 model tests of:
llama3.1-8b-dp-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_gather_matmul_async"

CASES = [
    {
        "op": "ttnn.experimental.all_gather_matmul_async",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_llmbox"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 256], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1024, 256],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "persistent_output_buffer": {"k": "lit", "v": None},
            "dim": {"k": "lit", "v": 3},
            "all_gather_core_grid_offset": {"k": "lit", "v": [0, 1]},
            "num_links": {"k": "lit", "v": 1},
            "memory_config_ag": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 256], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "memory_config_mm": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [4, 1],
                    "in0_block_w": 8,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 2,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": True,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "chunks_per_sync": {"k": "lit", "v": 10},
            "num_workers_per_link": {"k": "lit", "v": 2},
            "num_buffers_per_channel": {"k": "lit", "v": 2},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [32, 256], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "notes": (
            "transition: explicit Ring topology for n>1 (incl. 1x2); fused AG+WO on 1x8 1B | "
            "fused AG+WO decode (Ring, 1x8) | shrink: mesh [1, 8]->[1, 4] ring 8->4; bfp->MXF"
            "P8_E4M3 (MX acceptance of this op not verified on device); per-device shapes kep"
            "t (coupled op) | shrink: compute grid + CCL worker offset placed inside 8x4"
        ),
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "00_1x1x32x256_bf16_ws-l1_mesh1x4_a34d16",
        "kernel_key": [
            "AllGatherMatmulAsyncProgramFactory",
            "mm1d",
            "Ring",
            "ring_even",
            "axis1",
            "-",
            "-",
            "INPUT_IS_SHARDED",
            "OUTPUT_IS_SHARDED",
            "mux",
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:1309"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_matmul_async",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [2048, 512],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "all_gather_core_grid_offset": {"k": "lit", "v": [0, 1]},
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "chunks_per_sync": {"k": "lit", "v": 1},
            "num_workers_per_link": {"k": "lit", "v": 1},
            "memory_config_ag": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "memory_config_mm": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [4, 1],
                    "in0_block_w": 16,
                    "per_core_M": 1,
                    "per_core_N": 4,
                    "mcast_in0": True,
                },
            },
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 4096],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            },
        ],
        "notes": (
            "galaxy DP-4 (1x8 submesh) fused all-gather+WO matmul (attn_agmm 4/1/1); wo colum"
            "n-sharded [4096,512]/dev | shrink: mesh [1, 8]->[1, 4] ring 8->4; bfp->MXFP8_E4M"
            "3 (MX acceptance of this op not verified on device); per-device shapes kept (cou"
            "pled op) | shrink: compute grid + CCL worker offset placed inside 8x4"
        ),
        "ccl": {"cluster_axis": None, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "id": "01_1x1x1x512_bf16_ws-l1_mesh1x4_28f66d",
        "kernel_key": [
            "AllGatherMatmulAsyncProgramFactory",
            "mm1d",
            "Ring",
            "ring_even",
            "axis_none_1d",
            "-",
            "-",
            "INPUT_IS_SHARDED",
            "OUTPUT_IS_SHARDED",
            "no_mux",
        ],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy"],
            "merged_calls": 1,
            "sources": ["models/ttt_compat/tt/attention.py:1058"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_gather_matmul_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
