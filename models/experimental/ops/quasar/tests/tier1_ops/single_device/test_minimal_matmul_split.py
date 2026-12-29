# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.minimal_matmul_split`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/matmul.md``),
merged from 31 statically extracted call(s) made by the tier-1 model tests of:
flux.2-dev, ideogram-4, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, wan-2.2-i2v,
wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.minimal_matmul_split"

CASES = [
    {
        "op": "ttnn.experimental.minimal_matmul_split",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "chunks": {"k": "lit", "v": 3},
            "dim": {"k": "lit", "v": -1},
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
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [32, 32],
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
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": (
            "fused QKV [3840,3*1024] per device (30->32 heads padded, 8 heads/dev); config de"
            "fault-block (see minimal_matmul) | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "00_32x32_bf16_i-dram_134be6",
        "kernel_key": [
            "MinimalMatmulProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["in0_virtual_concat", False],
            ["swiglu", False],
            ["bias", False],
            ["act", None],
            ["ternary", False],
            ["ternary_b_fp32", False],
            ["transpose_core_grid", False],
            ["roles", [True, True]],
            ["fp32_acc", True],
        ],
        "covers": {
            "models": ["flux.2-dev", "ideogram-4", "z-image-turbo"],
            "merged_calls": 10,
            "sources": ["models/demos/z_image_turbo/tt/dit/model_ttnn.py:253", "models/tt_dit/layers/linear.py:532"],
        },
    },
    {
        "op": "ttnn.experimental.minimal_matmul_split",
        "models": ["ltx-2.3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "chunks": {"k": "lit", "v": 2},
            "dim": {"k": "lit", "v": -1},
            "bias_tensor": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": ("[text_a] to_kv on replicated prompt (chunks=2) | shrink: shrunk by kernel_keys/m" "atmul.py"),
        "id": "01_1x1x32x32_bf16_i-dram_3d8332",
        "kernel_key": [
            "MinimalMatmulProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["in0_virtual_concat", False],
            ["swiglu", False],
            ["bias", True],
            ["act", None],
            ["ternary", False],
            ["ternary_b_fp32", False],
            ["transpose_core_grid", False],
            ["roles", [True, True]],
            ["fp32_acc", True],
        ],
        "covers": {
            "models": [
                "flux.2-dev",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 15,
            "sources": ["models/tt_dit/layers/linear.py:532"],
        },
    },
    {
        "op": "ttnn.experimental.minimal_matmul_split",
        "models": ["flux.2-dev"],
        "phase": "unit_vae/unit_vae_encode/vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "chunks": {"k": "lit", "v": 3},
            "dim": {"k": "lit", "v": -1},
            "bias_tensor": {
                "k": "t",
                "shape": [1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "notes": ("VaeAttention.to_qkv (ColParallelLinear chunks=3) | shrink: shrunk by kernel_keys" "/matmul.py"),
        "id": "02_1x1x128x32_bf16_i-dram_d11bb2",
        "kernel_key": [
            "MinimalMatmulProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["in0_virtual_concat", False],
            ["swiglu", False],
            ["bias", True],
            ["act", None],
            ["ternary", False],
            ["ternary_b_fp32", False],
            ["transpose_core_grid", True],
            ["roles", [True, True]],
            ["fp32_acc", True],
        ],
        "covers": {
            "models": ["flux.2-dev", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/layers/linear.py:532"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_minimal_matmul_split(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
