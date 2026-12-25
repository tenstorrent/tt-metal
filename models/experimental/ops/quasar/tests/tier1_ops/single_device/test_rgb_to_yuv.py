# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.rgb_to_yuv`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 18 statically extracted call(s) made by the tier-1 model tests of:
dit-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.rgb_to_yuv"

CASES = [
    {
        "op": "ttnn.experimental.rgb_to_yuv",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [3, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"coefficients": {"k": "lit", "v": "BT.601 limited"}},
        "outs": [],
        "notes": "output shapes inferred from planar_concat CHWT shard layout | shrink: shrunk",
        "id": "00_3x2x32x32_bf16_i-dram_d42800",
        "kernel_key": [
            ("RgbToYuvProgramFactory(legacy CircularBuffer/DataMovementConfig, not Metal2-port" "ed)"),
            "planar_chwt",
            "",
            "I:DRAM",
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 15,
            "sources": [
                "models/tt_dit/utils/yuv_d2h.py:466 (fast_device_to_host_yuv)",
                "models/tt_dit/utils/yuv_d2h.py:592 (replicated_to_host_yuv)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.rgb_to_yuv",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [3, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"coefficients": {"k": "lit", "v": "BT.601 limited"}, "wide_rows": {"k": "lit", "v": True}},
        "outs": [],
        "notes": "output shapes inferred from planar_concat CHWT shard layout | shrink: shrunk",
        "id": "01_3x2x32x32_bf16_i-dram_c224c9",
        "kernel_key": [
            ("RgbToYuvProgramFactory(legacy CircularBuffer/DataMovementConfig, not Metal2-port" "ed)"),
            "wide_rows",
            "T%4==0:word_copy",
            "I:DRAM",
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/utils/yuv_d2h.py:466 (fast_device_to_host_yuv)"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rgb_to_yuv(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
