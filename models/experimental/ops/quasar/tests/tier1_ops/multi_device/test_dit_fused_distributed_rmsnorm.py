# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_fused_distributed_rmsnorm`` (multi-device).

9 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 97 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux.2-dev, ideogram-4, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v,
minimax-h3, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_fused_distributed_rmsnorm"

CASES = [
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "num_heads_per_device": {"k": "lit", "v": 8},
            "per_head_norm": {"k": "lit", "v": False},
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "[self_a] norm_q | [self_a] norm_k | [text_a] norm_q | [text_a] norm_k | [v2a] no"
            "rm_q | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4] -> [1, 2], rin"
            "g 4 -> 2 (ring size is a numeric CT arg) | multi-device: fused all-gather of sta"
            "ts (ring>1) needs fabric; not single-device"
        ),
        "id": "00_1x1x32x256_bf16_i-dram_mesh1x2_4430dc",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            False,
            False,
            False,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            False,
        ],
        "covers": {
            "models": [
                "dit-common",
                "ideogram-4",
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
                "models/tt_dit/layers/normalization.py:296",
                "models/tt_dit/layers/normalization.py:296 (attention_norm1)",
                "models/tt_dit/layers/normalization.py:296 (attention_norm2)",
                "models/tt_dit/layers/normalization.py:296 (ffn_norm1)",
                "models/tt_dit/layers/normalization.py:296 (ffn_norm2)",
                "... +6 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["wan-2.2-t2v"],
        "phase": "denoise/unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 2560],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "num_heads_per_device": {"k": "lit", "v": 20},
            "per_head_norm": {"k": "lit", "v": False},
            "weight": {
                "k": "t",
                "shape": [1, 2560],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 2560],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: mesh [2, 2] -> [1, 2], ring 2 -> 2 (ring size is a numeric CT arg) | "
            "multi-device: fused all-gather of stats (ring>1) needs fabric; not single-device"
        ),
        "id": "01_1x1x64x2560_bf16_i-dram_mesh1x2_a388dd",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            False,
            False,
            False,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            True,
        ],
        "covers": {
            "models": ["wan-2.2-t2v"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/layers/normalization.py:296 (norm_q/norm_k)"],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-05},
            "num_heads_per_device": {"k": "lit", "v": 1},
            "per_head_norm": {"k": "lit", "v": False},
            "weight": {
                "k": "t",
                "shape": [1, 1, 256, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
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
            "per-token dynamic weight (static folded) + bias | mesh normalized from [4, 8] (a"
            "xis 0) | shrink: mesh [8, 4] -> [1, 2], ring 4 -> 2 (ring size is a numeric CT a"
            "rg) | multi-device: fused all-gather of stats (ring>1) needs fabric; not single-"
            "device"
        ),
        "id": "02_1x1x64x64_bf16_i-dram_mesh1x2_6b9351",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            False,
            False,
            False,
            False,
            "per_token",
            "bcast",
            False,
            False,
            False,
            False,
        ],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 2,
            "sources": [
                "models/tt_dit/layers/normalization.py:296 (norm1)",
                "models/tt_dit/layers/normalization.py:296 (norm2)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "num_heads_per_device": {"k": "lit", "v": 1},
            "per_head_norm": {"k": "lit", "v": False},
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4] -> [1, 2], ring 4 "
            "-> 2 (ring size is a numeric CT arg) | multi-device: fused all-gather of stats ("
            "ring>1) needs fabric; not single-device"
        ),
        "id": "03_1x1x32x64_bf16_i-dram_mesh1x2_839350",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            False,
            False,
            False,
            False,
            None,
            None,
            False,
            False,
            False,
            False,
        ],
        "covers": {
            "models": [
                "dit-common",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
            ],
            "merged_calls": 16,
            "sources": [
                "models/tt_dit/layers/normalization.py:296",
                "models/tt_dit/layers/normalization.py:296 (audio_norm1/2/3)",
                "models/tt_dit/layers/normalization.py:296 (norm1/norm2)",
                "models/tt_dit/layers/normalization.py:296 (norm3/audio_norm3)",
                "models/tt_dit/layers/normalization.py:296 (norm_out.norm)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 768],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "num_heads_per_device": {"k": "lit", "v": 6},
            "per_head_norm": {"k": "lit", "v": False},
            "weight": {
                "k": "t",
                "shape": [1, 768],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
            "transformation_mat": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_cos": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_sin": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 768],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: mesh [4, 8] -> [1, 2], ring 8 -> 2 (ring size is a numeric CT arg) | "
            "multi-device: fused all-gather of stats (ring>1) needs fabric; not single-device"
        ),
        "id": "04_1x1x64x768_bf16_i-dram_mesh1x2_8dda76",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            False,
            False,
            True,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            False,
        ],
        "covers": {
            "models": ["flux.2-dev", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 9,
            "sources": [
                "models/tt_dit/layers/normalization.py:296 (norm_q/norm_k fused rope)",
                "models/tt_dit/layers/normalization.py:296 (norm_q/norm_k)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "num_heads_per_device": {"k": "lit", "v": 24},
            "per_head_norm": {"k": "lit", "v": False},
            "weight": {
                "k": "t",
                "shape": [1, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
            "transformation_mat": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_cos": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_sin": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: mesh [2, 2] -> [1, 2], ring 2 -> 2 (ring size is a numeric CT arg) | "
            "multi-device: fused all-gather of stats (ring>1) needs fabric; not single-device"
        ),
        "id": "05_1x1x64x3072_bf16_i-dram_mesh1x2_2976fa",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            False,
            False,
            True,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            True,
        ],
        "covers": {
            "models": ["flux.2-dev", "wan-2.2-t2v"],
            "merged_calls": 3,
            "sources": [
                "models/tt_dit/layers/normalization.py:296 (norm_q/norm_k fused rope)",
                "models/tt_dit/layers/normalization.py:296 (norm_q/norm_k)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 448],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-05},
            "num_heads_per_device": {"k": "lit", "v": 14},
            "per_head_norm": {"k": "lit", "v": True},
            "weight": {
                "k": "t",
                "shape": [1, 448],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 448],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "[h3 refiner] norm_q per-head | [h3 refiner] norm_k per-head | mesh normalized fr"
            "om [4, 8] (axis 0) | shrink: mesh [8, 4] -> [1, 2], ring 4 -> 2 (ring size is a "
            "numeric CT arg)"
        ),
        "id": "06_1x1x64x448_bf16_i-dram_mesh1x2_31a797",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            True,
            True,
            False,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            False,
        ],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 2,
            "sources": [
                "models/tt_dit/layers/normalization.py:296 (norm_k)",
                "models/tt_dit/layers/normalization.py:296 (norm_q)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 1792],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-05},
            "num_heads_per_device": {"k": "lit", "v": 14},
            "per_head_norm": {"k": "lit", "v": True},
            "weight": {
                "k": "t",
                "shape": [1, 1792],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
            "transformation_mat": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_cos": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_sin": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 1792],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "[h3 attention] norm_q per-head + fused RoPE | [h3 attention] norm_k per-head + f"
            "used RoPE | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4] -> [1, 2]"
            ", ring 4 -> 2 (ring size is a numeric CT arg)"
        ),
        "id": "07_1x1x64x1792_bf16_i-dram_mesh1x2_d4c116",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            True,
            True,
            True,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            False,
        ],
        "covers": {
            "models": ["flux.2-dev", "ideogram-4", "minimax-h3"],
            "merged_calls": 9,
            "sources": [
                "models/tt_dit/layers/normalization.py:296 (norm_k)",
                "models/tt_dit/layers/normalization.py:296 (norm_q)",
                "models/tt_dit/layers/normalization.py:296 (norm_q/norm_k fused rope)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "num_heads_per_device": {"k": "lit", "v": 24},
            "per_head_norm": {"k": "lit", "v": True},
            "weight": {
                "k": "t",
                "shape": [1, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
            "transformation_mat": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_cos": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "rope_sin": {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: mesh [2, 2] -> [1, 2], ring 2 -> 2 (ring size is a numeric CT arg)",
        "id": "08_1x1x64x3072_bf16_i-dram_mesh1x2_aba448",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "RMS",
            True,
            True,
            True,
            False,
            "bcast",
            None,
            False,
            False,
            False,
            True,
        ],
        "covers": {
            "models": ["flux.2-dev"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/layers/normalization.py:296 (norm_q/norm_k fused rope)"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_fused_distributed_rmsnorm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
