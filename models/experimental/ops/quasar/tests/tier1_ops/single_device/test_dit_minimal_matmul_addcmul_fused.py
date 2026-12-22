# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_minimal_matmul_addcmul_fused`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/matmul.md``),
merged from 5 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_minimal_matmul_addcmul_fused"

CASES = [
    {
        "op": "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1.0},
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "M_block_size": 1,
                    "K_block_size": 1,
                    "N_block_size": 1,
                    "subblock_h": 1,
                    "subblock_w": 1,
                    "compute_with_storage_grid_size": [2, 2],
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "to_out / to_add_out with fused gated residual (addcmul) | shrink: shrunk by kern" "el_keys/matmul.py"
        ),
        "id": "00_1x32x32_bf16_i-dram_f84b3f",
        "kernel_key": [
            "MinimalMatmulProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["in0_virtual_concat", False],
            ["swiglu", False],
            ["bias", False],
            ["act", None],
            ["ternary", True],
            ["ternary_b_fp32", False],
            ["transpose_core_grid", False],
            ["roles", [True, True]],
            ["fp32_acc", True],
        ],
        "covers": {"models": ["flux.2-dev"], "merged_calls": 2, "sources": ["models/tt_dit/layers/linear.py:554"]},
    },
    {
        "op": "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
        "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
        "phase": "denoise/unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1.0},
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "MinimalMatmulConfig",
                "fields": {
                    "M_block_size": 1,
                    "K_block_size": 1,
                    "N_block_size": 1,
                    "subblock_h": 1,
                    "subblock_w": 1,
                    "compute_with_storage_grid_size": [2, 2],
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
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "attn1 to_out fused gated residual | shrink: shrunk by kernel_keys/matmul.py",
        "id": "01_1x1x64x32_bf16_i-dram_d2c3d4",
        "kernel_key": [
            "MinimalMatmulProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["in0_virtual_concat", False],
            ["swiglu", False],
            ["bias", True],
            ["act", None],
            ["ternary", True],
            ["ternary_b_fp32", False],
            ["transpose_core_grid", True],
            ["roles", [True, True]],
            ["fp32_acc", True],
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/models/transformers/wan2_2/attention_wan.py:288"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_minimal_matmul_addcmul_fused(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
