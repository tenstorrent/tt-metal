# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.tanh`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
ideogram-4, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.tanh"

CASES = [
    {
        "op": "ttnn.tanh",
        "models": ["ideogram-4"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"fast_and_approximate_mode": {"k": "lit", "v": False}},
        "outs": [],
        "notes": "x2 gates | shrink: shrunk",
        "id": "00_1x1x32_bf16_i-dram_510e6c",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["TANH", 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["ideogram-4", "z-image-turbo"],
            "merged_calls": 2,
            "sources": [
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:578",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:582",
                "models/tt_dit/models/transformers/transformer_ideogram4.py:500",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_tanh(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
