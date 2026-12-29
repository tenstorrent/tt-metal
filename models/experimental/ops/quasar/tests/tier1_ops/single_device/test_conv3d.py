# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.conv3d`` (single device).

6 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 565 statically extracted call(s) made by the tier-1 model tests of:
dit-common, ltx-2.3, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.conv3d"

CASES = [
    {
        "op": "ttnn.experimental.conv3d",
        "models": ["ltx-2.3"],
        "phase": "unit_audio_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 2, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "Conv3dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "output_layout": "ROW_MAJOR",
                    "C_in_block": 32,
                    "C_out_block": 32,
                    "T_out_block": 1,
                    "H_out_block": 1,
                    "W_out_block": 1,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "output_channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [1, 1, 1]},
            "stride": {"k": "lit", "v": [1, 1, 1]},
            "padding": {"k": "lit", "v": [0, 0, 0]},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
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
        "outs": [],
        "notes": (
            "Conv2dViaConv3d (causal_height); blocking via hardcoded default | shrink: shrunk" " (key preserved)"
        ),
        "id": "00_1x1x2x2x32_bf16_i-dram_3910c9",
        "kernel_key": [
            "qsr::Conv3dProgramFactory",
            ["qsr::Conv3dProgramFactory"],
            ["halo_mode", False],
            ["padded", False],
            ["padding_mode", "zeros"],
            ["reduction", False],
            ["spatial_reuse", False],
            ["dilated", False],
            ["groups", False],
            ["bias", True],
            ["out_layout", "ROW_MAJOR"],
            ["operand_split", False],
        ],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/layers/audio_ops.py:125 (conv3d_maybe_split off)"],
        },
    },
    {
        "op": "ttnn.experimental.conv3d",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 3, 4, 4, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [864, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "Conv3dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "output_layout": "ROW_MAJOR",
                    "C_in_block": 32,
                    "C_out_block": 32,
                    "T_out_block": 1,
                    "H_out_block": 2,
                    "W_out_block": 32,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "output_channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3, 3]},
            "stride": {"k": "lit", "v": [1, 1, 1]},
            "padding": {"k": "lit", "v": [0, 0, 0]},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "test conv conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)=(0, 0"
            ", 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cout])"
            " | shrink: shrunk (key preserved)"
        ),
        "id": "01_1x3x4x4x32_bf16_i-dram_721c3e",
        "kernel_key": [
            "qsr::Conv3dProgramFactory",
            ["qsr::Conv3dProgramFactory"],
            ["halo_mode", False],
            ["padded", False],
            ["padding_mode", "zeros"],
            ["reduction", False],
            ["spatial_reuse", True],
            ["dilated", False],
            ["groups", False],
            ["bias", True],
            ["out_layout", "ROW_MAJOR"],
            ["operand_split", False],
        ],
        "covers": {
            "models": ["ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 254,
            "sources": [
                "models/tt_dit/models/vae/vae_ltx.py:344",
                "models/tt_dit/models/vae/vae_wan2_1.py:476",
                "models/tt_dit/models/vae/vae_wan2_1.py:888",
            ],
        },
    },
    {
        "op": "ttnn.experimental.conv3d",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 3, 4, 4, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [1728, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "Conv3dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "output_layout": "ROW_MAJOR",
                    "C_in_block": 32,
                    "C_out_block": 32,
                    "T_out_block": 1,
                    "H_out_block": 8,
                    "W_out_block": 4,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "output_channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3, 3]},
            "stride": {"k": "lit", "v": [1, 1, 1]},
            "padding": {"k": "lit", "v": [0, 0, 0]},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "test conv conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)=(0, 0"
            ", 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cout])"
            " | res.conv1 conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)=(0"
            ", 0, 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cou"
            "t]) | res.conv2 conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)"
            "=(0, 0, 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, "
            "Cout]) | shrink: shrunk (key preserved)"
        ),
        "id": "02_1x3x4x4x64_bf16_i-dram_7969db",
        "kernel_key": [
            "qsr::Conv3dProgramFactory",
            ["qsr::Conv3dProgramFactory"],
            ["halo_mode", False],
            ["padded", False],
            ["padding_mode", "zeros"],
            ["reduction", True],
            ["spatial_reuse", True],
            ["dilated", False],
            ["groups", False],
            ["bias", True],
            ["out_layout", "ROW_MAJOR"],
            ["operand_split", False],
        ],
        "covers": {
            "models": ["ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 225,
            "sources": [
                "models/tt_dit/models/vae/vae_ltx.py:344",
                "models/tt_dit/models/vae/vae_wan2_1.py:476",
                "models/tt_dit/models/vae/vae_wan2_1.py:888",
            ],
        },
    },
    {
        "op": "ttnn.experimental.conv3d",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 4, 2, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [1728, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "Conv3dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "output_layout": "ROW_MAJOR",
                    "C_in_block": 32,
                    "C_out_block": 32,
                    "T_out_block": 1,
                    "H_out_block": 2,
                    "W_out_block": 16,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "output_channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3, 3]},
            "stride": {"k": "lit", "v": [1, 1, 1]},
            "padding": {"k": "lit", "v": [0, 1, 1]},
            "padding_mode": {"k": "lit", "v": "replicate"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "groups": {"k": "lit", "v": 1},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "ContextParallelConv3d (Mochi VAE), no sharding; blocking from layers/conv3d.py s"
            "hape_to_blocking[768] | shrink: shrunk (key preserved)"
        ),
        "id": "03_1x4x2x2x64_bf16_i-dram_0dffee",
        "kernel_key": [
            "qsr::Conv3dProgramFactory",
            ["qsr::Conv3dProgramFactory"],
            ["halo_mode", False],
            ["padded", True],
            ["padding_mode", "replicate"],
            ["reduction", True],
            ["spatial_reuse", True],
            ["dilated", False],
            ["groups", False],
            ["bias", True],
            ["out_layout", "ROW_MAJOR"],
            ["operand_split", False],
        ],
        "covers": {"models": ["dit-common"], "merged_calls": 1, "sources": ["models/tt_dit/layers/conv3d.py:196"]},
    },
    {
        "op": "ttnn.experimental.conv3d",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 3, 4, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [864, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "Conv3dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "output_layout": "ROW_MAJOR",
                    "C_in_block": 32,
                    "C_out_block": 32,
                    "T_out_block": 1,
                    "H_out_block": 2,
                    "W_out_block": 32,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "output_channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3, 3]},
            "stride": {"k": "lit", "v": [1, 1, 1]},
            "padding": {"k": "lit", "v": [0, 0, 1]},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "test conv conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)=(0, 0"
            ", 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cout])"
            " | shrink: shrunk (key preserved)"
        ),
        "id": "04_1x3x4x2x32_bf16_i-dram_a4c326",
        "kernel_key": [
            "qsr::Conv3dProgramFactory",
            ["qsr::Conv3dProgramFactory"],
            ["halo_mode", False],
            ["padded", True],
            ["padding_mode", "zeros"],
            ["reduction", False],
            ["spatial_reuse", True],
            ["dilated", False],
            ["groups", False],
            ["bias", True],
            ["out_layout", "ROW_MAJOR"],
            ["operand_split", False],
        ],
        "covers": {
            "models": ["ltx-2.3", "wan-2.2-t2v"],
            "merged_calls": 54,
            "sources": [
                "models/tt_dit/layers/audio_ops.py:125 (conv3d_maybe_split off)",
                "models/tt_dit/models/vae/vae_ltx.py:344",
                "models/tt_dit/models/vae/vae_wan2_1.py:476",
                "models/tt_dit/models/vae/vae_wan2_1.py:888",
            ],
        },
    },
    {
        "op": "ttnn.experimental.conv3d",
        "models": ["wan-2.2-t2v"],
        "phase": "unit_vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 3, 4, 2, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [1728, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias_tensor": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "config": {
                "k": "cfg",
                "kind": "Conv3dConfig",
                "fields": {
                    "weights_dtype": "BFLOAT16",
                    "output_layout": "ROW_MAJOR",
                    "C_in_block": 32,
                    "C_out_block": 32,
                    "T_out_block": 1,
                    "H_out_block": 8,
                    "W_out_block": 4,
                    "compute_with_storage_grid_size": [2, 1],
                },
            },
            "output_channels": {"k": "lit", "v": 32},
            "kernel_size": {"k": "lit", "v": [3, 3, 3]},
            "stride": {"k": "lit", "v": [1, 1, 1]},
            "padding": {"k": "lit", "v": [0, 0, 1]},
            "padding_mode": {"k": "lit", "v": "zeros"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [],
        "notes": (
            "test conv conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)=(0, 0"
            ", 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cout])"
            " | res.conv1 conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)=(0"
            ", 0, 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, Cou"
            "t]) | res.conv2 conv3d; blocking via _DEFAULT_BLOCKINGS fallback key dims(T,H,W)"
            "=(0, 0, 0); weight = prepare_conv3d_weights output (Parameter [kT*kH*kW*Cin_al, "
            "Cout]) | shrink: shrunk (key preserved)"
        ),
        "id": "05_1x3x4x2x64_bf16_i-dram_48b16f",
        "kernel_key": [
            "qsr::Conv3dProgramFactory",
            ["qsr::Conv3dProgramFactory"],
            ["halo_mode", False],
            ["padded", True],
            ["padding_mode", "zeros"],
            ["reduction", True],
            ["spatial_reuse", True],
            ["dilated", False],
            ["groups", False],
            ["bias", True],
            ["out_layout", "ROW_MAJOR"],
            ["operand_split", False],
        ],
        "covers": {
            "models": ["ltx-2.3", "wan-2.2-t2v"],
            "merged_calls": 29,
            "sources": [
                "models/tt_dit/models/vae/vae_ltx.py:344",
                "models/tt_dit/models/vae/vae_wan2_1.py:476",
                "models/tt_dit/models/vae/vae_wan2_1.py:888",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_conv3d(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
