# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_gather_minimal_matmul_async`` (multi-device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 138 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, ideogram-4, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v,
ltx-2.3-pro-t2v, minimax-h3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_gather_minimal_matmul_async"

CASES = [
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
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
                "shape": [256, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=9472,K=5120,N=3456)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
                },
            },
            "fused_activation": {"k": "acts", "v": ["gelu_tanh"]},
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 48},
            "chunks": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). ffn.ff1 Ring fused AG+mm | mesh normalized f"
            "rom [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; per-device shapes k"
            "ept (coupled op) | shrink: coupled per-device shapes cut (M=64 K_local=64 N=64)"
        ),
        "id": "00_1x1x64x64_bf16_i-dram_mesh1x4_49b52b",
        "kernel_key": [
            "AllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "-",
            "1D",
            "ring_even",
            "axis1",
            ["FUSE_BIAS", "ACT"],
        ],
        "covers": {
            "models": [
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 13,
            "sources": ["models/tt_dit/layers/linear.py:481"],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
        "models": ["minimax-h3"],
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
                "shape": [256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=256,K=5376,N=7168)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
                },
            },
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 24},
            "chunks": {"k": "lit", "v": 1},
            "fuse_swiglu": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). H3 ff1 swiglu (inner assumed) | mesh normali"
            "zed from [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; per-device sha"
            "pes kept (coupled op) | shrink: coupled per-device shapes cut (M=64 K_local=64 N"
            "=128)"
        ),
        "id": "01_1x1x64x64_bf16_i-dram_mesh1x4_13c44d",
        "kernel_key": [
            "AllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "-",
            "1D",
            "ring_even",
            "axis1",
            ["FUSE_BIAS", "FUSE_SWIGLU"],
        ],
        "covers": {"models": ["minimax-h3"], "merged_calls": 7, "sources": ["models/tt_dit/layers/linear.py:481"]},
    },
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "denoise/unit",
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
                "shape": [256, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=9472,K=5120,N=1280)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 48},
            "chunks": {"k": "lit", "v": 1},
            "scalar": {"k": "lit", "v": 1.0},
            "addcmul_input_tensor1": {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "addcmul_input_tensor2": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). attention_wan._to_out_fused_addcmul (AG+mm+a"
            "ddcmul, workers=grid.x//links) | mesh normalized from [4, 8] (axis 0) | shrink: "
            "mesh [8, 4]->[1, 4] ring 4->4; per-device shapes kept (coupled op) | shrink: cou"
            "pled per-device shapes cut (M=64 K_local=64 N=64)"
        ),
        "id": "02_1x1x64x64_bf16_i-dram_mesh1x4_94fd7e",
        "kernel_key": [
            "AllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "-",
            "1D",
            "ring_even",
            "axis1",
            ["FUSE_BIAS", "FUSE_TERNARY"],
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
            "merged_calls": 15,
            "sources": [
                "models/tt_dit/layers/linear.py:481",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:515",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:788",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "denoise/unit",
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
                "shape": [256, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=9472,K=5120,N=3840)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 48},
            "chunks": {"k": "lit", "v": 3},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). attn1.to_qkv (chunks=3) | mesh normalized fr"
            "om [4, 8] (axis 0) | shrink: mesh [8, 4]->[1, 4] ring 4->4; per-device shapes ke"
            "pt (coupled op) | shrink: coupled per-device shapes cut (M=64 K_local=64 N=192)"
        ),
        "id": "03_1x1x64x64_bf16_i-dram_mesh1x4_e5bc24",
        "kernel_key": [
            "AllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "-",
            "1D",
            "ring_even",
            "axis1",
            ["FUSE_BIAS"],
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
            "merged_calls": 53,
            "sources": [
                "models/tt_dit/layers/linear.py:481",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:640",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:768",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:788",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=1024,K=6144,N=4608)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
                },
            },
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 24},
            "chunks": {"k": "lit", "v": 1},
            "fuse_swiglu": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). ff1 (Ring fused AG+mm) | Ring+TP>1+K-sharded"
            " input -> fused AG+matmul (fabric strided variant only for swept get_fabric_agmm"
            "_config shapes). proj_mlp (fused swiglu) (last single block: prompt output skipp"
            "ed) | shrink: mesh [4, 8]->[1, 4] ring 8->4; per-device shapes kept (coupled op)"
            " | shrink: coupled per-device shapes cut (M=64 K_local=64 N=128)"
        ),
        "id": "04_1x64x64_bf16_i-dram_mesh1x4_4f195e",
        "kernel_key": [
            "AllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "-",
            "1D",
            "ring_even",
            "axis1",
            ["FUSE_SWIGLU"],
        ],
        "covers": {
            "models": ["flux.2-dev", "ideogram-4", "qwen3.6-27b"],
            "merged_calls": 9,
            "sources": [
                "models/demos/blackhole/qwen36/tt/mlp.py",
                "models/demos/blackhole/qwen36/tt/tp_common.py",
                "models/tt_dit/layers/linear.py:481",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [256, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=1024,K=6144,N=768)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
                },
            },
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 24},
            "chunks": {"k": "lit", "v": 1},
            "scalar": {"k": "lit", "v": 1.0},
            "addcmul_input_tensor1": {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "addcmul_input_tensor2": {
                "k": "t",
                "shape": [1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). to_out / to_add_out with fused gated residua"
            "l (addcmul) | shrink: mesh [4, 8]->[1, 4] ring 8->4; per-device shapes kept (cou"
            "pled op) | shrink: coupled per-device shapes cut (M=64 K_local=64 N=64)"
        ),
        "id": "05_1x64x64_bf16_i-dram_mesh1x4_8b5d63",
        "kernel_key": [
            "AllGatherMinimalMatmulAsyncProgramFactory",
            "Ring",
            "-",
            "1D",
            "ring_even",
            "axis1",
            ["FUSE_TERNARY"],
        ],
        "covers": {"models": ["flux.2-dev"], "merged_calls": 2, "sources": ["models/tt_dit/layers/linear.py:481"]},
    },
    {
        "op": "ttnn.experimental.all_gather_minimal_matmul_async",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 4], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [256, 192],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "blocking": "get_agmm_config(M=1024,K=6144,N=2304)",
                    "compute_with_storage_grid_size": "agmm_worker_grid",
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
            "num_links": {"k": "lit", "v": 2},
            "topology": {"k": "lit", "v": "Ring"},
            "cluster_axis": {"k": "lit", "v": 1},
            "force_transpose": {"k": "lit", "v": True},
            "num_buffers_per_channel": {"k": "lit", "v": 24},
            "chunks": {"k": "lit", "v": 3},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for sw"
            "ept get_fabric_agmm_config shapes). to_qkv / add_qkv_proj (chunks=3) | shrink: m"
            "esh [4, 8]->[1, 4] ring 8->4; per-device shapes kept (coupled op) | shrink: coup"
            "led per-device shapes cut (M=64 K_local=64 N=192)"
        ),
        "id": "06_1x64x64_bf16_i-dram_mesh1x4_aff033",
        "kernel_key": ["AllGatherMinimalMatmulAsyncProgramFactory", "Ring", "-", "1D", "ring_even", "axis1", []],
        "covers": {
            "models": [
                "flux.2-dev",
                "ideogram-4",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 39,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/blackhole/qwen36/tt/tp_common.py",
                "models/demos/llama3_70b_galaxy/tt/llama_mlp.py:forward_prefill",
                "models/tt_dit/layers/linear.py:481",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_gather_minimal_matmul_async(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
