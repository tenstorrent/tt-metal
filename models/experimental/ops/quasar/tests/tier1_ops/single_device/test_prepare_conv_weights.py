# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.prepare_conv_weights`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 88 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.prepare_conv_weights"

CASES = [
    {
        "op": "ttnn.prepare_conv_weights",
        "models": ["flux.2-dev"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "in_channels": {"k": "lit", "v": 32},
            "out_channels": {"k": "lit", "v": 512},
            "batch_size": {"k": "lit", "v": 1},
            "input_height": {"k": "lit", "v": 128},
            "input_width": {"k": "lit", "v": 128},
            "kernel_size": {"k": "lit", "v": [3, 3]},
            "stride": {"k": "lit", "v": [1, 1]},
            "padding": {"k": "lit", "v": [1, 1, 1, 1]},
            "dilation": {"k": "lit", "v": [1, 1]},
            "groups": {"k": "lit", "v": 1},
            "conv_config": {
                "k": "cfg",
                "kind": "Conv2dConfig",
                "fields": {"act_block_h_override": 32, "weights_dtype": "BFLOAT16", "config_tensors_in_dram": True},
            },
            "weight_tensor": {
                "k": "t",
                "shape": [512, 32, 3, 3],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "HOST", "shard": None},
            },
            "weights_format": {"k": "lit", "v": "OIHW"},
            "input_memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "input_layout": {"k": "layout", "v": "TILE"},
            "has_bias": {"k": "lit", "v": True},
            "input_dtype": {"k": "dtype", "v": "BFLOAT16"},
            "slice_config": {
                "k": "cfg",
                "kind": "Conv2dSliceConfig",
                "fields": {"num_slices": 1, "slice_type": "Conv2dDRAMSliceWidth"},
            },
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "once per (b,h,w,num_slices) per Conv2d instance; first forward | device=mesh_dev"
            "ice restored (dropped by extraction) | shrink: key HOST_ONLY; shapes unchanged"
        ),
        "id": "00_512x32x3x3_bf16_i-host_e0bac5",
        "kernel_key": ["HOST_ONLY", "prepare_conv_weights"],
        "covers": {
            "models": ["dit-common", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "flux.2-dev"],
            "merged_calls": 88,
            "sources": ["models/tt_dit/layers/conv2d.py:572"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_prepare_conv_weights(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
