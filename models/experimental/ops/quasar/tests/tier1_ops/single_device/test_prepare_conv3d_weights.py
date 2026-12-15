# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.prepare_conv3d_weights`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/conv_pool.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
dit-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.prepare_conv3d_weights"

CASES = [
    {
        "op": "ttnn.experimental.prepare_conv3d_weights",
        "models": ["dit-common"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "weight_tensor": {
                "k": "t",
                "shape": [32, 64, 3, 3, 3],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "HOST", "shard": None},
            },
            "C_in_block": {"k": "lit", "v": 32},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "from_torch on host (no device) then prepared on device | device=mesh_device rest"
            "ored (dropped by extraction) | shrink: shrunk (key preserved)"
        ),
        "id": "00_32x64x3x3x3_bf16_i-host_184bc7",
        "kernel_key": [
            "DEVICE_CHAIN:prepare_conv3d_weights",
            ["to_device", "permute", "reshape", "permute", "reshape"],
        ],
        "covers": {"models": ["dit-common"], "merged_calls": 1, "sources": ["models/tt_dit/layers/conv3d.py:143"]},
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_prepare_conv3d_weights(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
