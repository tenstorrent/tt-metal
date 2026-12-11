# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.conv1d`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.conv1d"

CASES = [
    {
        "op": "ttnn.conv1d",
        "models": ["whisper"],
        "phase": "encoder_frontend",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 128, 16],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {"k": "t", "shape": [8, 16, 3], "dtype": "BFLOAT16", "layout": "ROW_MAJOR", "mem": None},
            "bias_tensor": {"k": "t", "shape": [1, 1, 1, 8], "dtype": "BFLOAT16", "layout": "ROW_MAJOR", "mem": None},
            "in_channels": {"k": "lit", "v": 16},
            "out_channels": {"k": "lit", "v": 8},
            "batch_size": {"k": "lit", "v": 1},
            "input_length": {"k": "lit", "v": 128},
            "kernel_size": {"k": "lit", "v": 3},
            "stride": {"k": "lit", "v": 2},
            "padding": {"k": "lit", "v": 1},
            "dilation": {"k": "lit", "v": 1},
            "groups": {"k": "lit", "v": 1},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {"math_fidelity": "LoFi", "fp32_dest_acc_en": False, "packer_l1_acc": False},
            },
            "return_weights_and_bias": {"k": "lit", "v": True},
            "device": {"k": "lit", "v": "mesh_device"},
            "conv_config": {"k": "cfg", "kind": "Conv1dConfig", "fields": {"shard_layout": "BLOCK_SHARDED"}},
            "slice_config": {
                "k": "cfg",
                "kind": "Conv2dSliceConfig",
                "fields": {"slice_type": "DRAM_HEIGHT", "num_slices": 1},
            },
        },
        "outs": [],
        "notes": (
            "conv2 split into 4 x 320 out-channel convs (L1 workaround); no conv_config -> de"
            "fault Conv2dConfig, shard layout auto-selected (output sharding unresolved); wei"
            "ghts host RM on first call | device=mesh_device restored (dropped by extraction)"
            " | shrink: shrunk (key preserved)"
        ),
        "id": "00_1x1x128x16_bf16_i-dram_02d770",
        "kernel_key": [
            "qsr::Conv2dShardedProgramFactory",
            ["to_layout(RM)", "i2s(DRAM)", "halo[RM,BS,pad]", "qsr::Conv2dShardedProgramFactory", "s2i(DRAM)"],
            ["scheme", "BS"],
            ["dw1d", False],
            ["untilize_out", False],
            ["packer_untilize", False],
            ["act", None],
            ["bias", True],
            ["spill", True],
            ["packer_l1_acc", False],
            ["skip_act_mcast", False],
            ["skip_weights_mcast", False],
            ["check_skip_compute", True],
            ["cfg_dram", False],
            ["fp32acc", False],
            "DRAM:single",
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 1,
            "sources": ["models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:899"],
        },
    },
    {
        "op": "ttnn.conv1d",
        "models": ["whisper"],
        "phase": "encoder_frontend",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 64, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "weight_tensor": {"k": "t", "shape": [8, 8, 3], "dtype": "BFLOAT16", "layout": "ROW_MAJOR", "mem": None},
            "bias_tensor": {"k": "t", "shape": [1, 1, 1, 8], "dtype": "BFLOAT16", "layout": "ROW_MAJOR", "mem": None},
            "in_channels": {"k": "lit", "v": 8},
            "out_channels": {"k": "lit", "v": 8},
            "batch_size": {"k": "lit", "v": 1},
            "input_length": {"k": "lit", "v": 64},
            "kernel_size": {"k": "lit", "v": 3},
            "stride": {"k": "lit", "v": 1},
            "padding": {"k": "lit", "v": 1},
            "dilation": {"k": "lit", "v": 1},
            "groups": {"k": "lit", "v": 1},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "conv_config": {
                "k": "cfg",
                "kind": "Conv1dConfig",
                "fields": {"weights_dtype": "BFLOAT16", "shard_layout": "HEIGHT_SHARDED"},
            },
            "compute_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {"math_fidelity": "LoFi", "fp32_dest_acc_en": False, "packer_l1_acc": False},
            },
            "return_weights_and_bias": {"k": "lit", "v": True},
            "device": {"k": "lit", "v": "mesh_device"},
            "slice_config": {
                "k": "cfg",
                "kind": "Conv2dSliceConfig",
                "fields": {"slice_type": "DRAM_HEIGHT", "num_slices": 1},
            },
        },
        "outs": [],
        "notes": (
            "weights/bias are HOST row-major (mem=null) on the first call, then the device-pr"
            "epared tensors returned by the previous call; output shard grid auto-chosen (unr"
            "esolved); compute_config via init_device_compute_kernel_config | device=mesh_dev"
            "ice restored (dropped by extraction) | shrink: shrunk (key preserved)"
        ),
        "id": "01_1x1x64x8_bf16_i-dram_a06795",
        "kernel_key": [
            "qsr::Conv2dShardedProgramFactory",
            ["to_layout(RM)", "i2s(DRAM)", "halo[RM,HS,pad]", "qsr::Conv2dShardedProgramFactory", "s2i(DRAM)"],
            ["scheme", "HS"],
            ["dw1d", False],
            ["untilize_out", False],
            ["packer_untilize", False],
            ["act", None],
            ["bias", True],
            ["spill", False],
            ["packer_l1_acc", False],
            ["skip_act_mcast", None],
            ["skip_weights_mcast", False],
            ["check_skip_compute", False],
            ["cfg_dram", False],
            ["fp32acc", False],
            "DRAM:single",
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 1,
            "sources": ["models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:873"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_conv1d(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
