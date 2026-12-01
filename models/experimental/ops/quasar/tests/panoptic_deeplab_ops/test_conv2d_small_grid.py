# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# MANUAL companion to the generated test_conv2d.py — do NOT regenerate this file from a capture.
#
# On a 2 x 1 grid the stem max pool leaves its output WIDTH_SHARDED, and the res2.0 1 x 1 convs
# take it with no shard_layout. The Quasar matmul has no width-sharded in0 path, so conv2d moves
# such an input to DRAM interleaved and runs an interleaved matmul. These are the two calls from a
# 2 x 1 capture of Panoptic-DeepLab at 128 x 256: the res2.0 shortcut (128 -> 256, input kept) and
# res2.0 conv1 (128 -> 64, ReLU, input deallocated). Both fit the suite's ``-m emulator`` subset.
# ---------------------------------------------------------------------------
"""Small (2-node) variants of ``ttnn.conv2d``: 1 x 1 convs on a width-sharded input."""

import pytest

import ttnn
from models.experimental.ops.quasar.tests.panoptic_deeplab_ops import graph_case as G

_OP = ttnn.conv2d

_DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
_HEIGHT, _WIDTH, _IN_CHANNELS = 32, 64, 128


def _host(shape):
    return {"k": "t", "shape": shape, "dtype": "BFLOAT16", "layout": "ROW_MAJOR", "mem": dict(_DRAM), "host": True}


def _case(case_id, out_channels, activation, deallocate_activation):
    rows = _HEIGHT * _WIDTH
    return {
        "id": case_id,
        "op": "ttnn.conv2d",
        "count": 1,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, rows, _IN_CHANNELS],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [rows, _IN_CHANNELS // 2], "orientation": "ROW_MAJOR"},
                },
            },
            "weight_tensor": _host([out_channels, _IN_CHANNELS, 1, 1]),
            "bias_tensor": _host([1, 1, 1, out_channels]),
            "return_output_dim": {"k": "lit", "v": True},
            "return_weights_and_bias": {"k": "lit", "v": True},
            "input_height": {"k": "lit", "v": _HEIGHT},
            "input_width": {"k": "lit", "v": _WIDTH},
            "in_channels": {"k": "lit", "v": _IN_CHANNELS},
            "out_channels": {"k": "lit", "v": out_channels},
            "batch_size": {"k": "lit", "v": 1},
            "kernel_size": {"k": "lit", "v": (1, 1)},
            "stride": {"k": "lit", "v": (1, 1)},
            "padding": {"k": "lit", "v": (0, 0)},
            "dilation": {"k": "lit", "v": (1, 1)},
            "groups": {"k": "lit", "v": 1},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "device": {"k": "device"},
            "conv_config": {
                "kind": "Conv2dConfig",
                "fields": {
                    "weights_dtype": "DataType::BFLOAT16",
                    "activation": activation,
                    "deallocate_activation": int(deallocate_activation),
                    "reallocate_halo_output": 1,
                    "config_tensors_in_dram": 1,
                    "act_block_h_override": 0,
                    "act_block_w_div": 1,
                    "reshard_if_not_optimal": 0,
                    "override_sharding_config": 0,
                    "shard_layout": None,
                    "core_grid": None,
                    "transpose_shards": 0,
                    "output_layout": "Layout::TILE",
                    "enable_act_double_buffer": 1,
                    "enable_weights_double_buffer": 0,
                    "full_inner_dim": 0,
                    "enable_kernel_stride_folding": None,
                    "enable_activation_reuse": 0,
                    "force_split_reader": None,
                    "override_output_sharding_config": 0,
                    "padding_mode": "PaddingMode::Zeros",
                },
                "k": "cfg",
            },
            "slice_config": {"k": "lit", "v": None},
        },
        "outs": [
            {"dtype": "BFLOAT16", "k": "t", "layout": "TILE", "mem": dict(_DRAM), "shape": [1, 1, rows, out_channels]},
            None,
            None,
        ],
    }


CASES = [
    _case("00_2048x128_bf16_ws-l1_keep_input", 256, None, deallocate_activation=False),
    _case("01_2048x128_bf16_ws-l1_relu_dealloc_input", 64, {"op": "RELU", "params": []}, deallocate_activation=True),
]


@G.with_default_mesh()
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_conv2d_small_grid(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
