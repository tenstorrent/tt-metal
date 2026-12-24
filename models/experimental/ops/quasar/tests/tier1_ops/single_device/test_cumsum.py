# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.cumsum`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 36 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.cumsum"

CASES = [
    {
        "op": "ttnn.cumsum",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [50],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_50_f32_i-dram_7a2b59",
        "kernel_key": ["AccumulationProgramFactory", "general", "float", "COMPENSATED_SUM", "FLOAT32", ""],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 19,
            "sources": ["models/tt_dit/utils/tensor.py:949"],
        },
    },
    {
        "op": "ttnn.cumsum",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [8],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_8_i32_i-dram_500b4d",
        "kernel_key": ["AccumulationProgramFactory", "general", "int", "", "INT32", ""],
        "covers": {
            "models": ["dit-common", "dit-encoders"],
            "merged_calls": 7,
            "sources": ["models/tt_dit/encoders/transformer.py:544", "models/tt_dit/utils/tensor.py"],
        },
    },
    {
        "op": "ttnn.cumsum",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [19],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_19_u32_i-dram_e29f4e",
        "kernel_key": ["AccumulationProgramFactory", "general", "int", "", "UINT32", "Quasar needs fp32/int32"],
        "covers": {
            "models": ["dit-common", "dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 8,
            "sources": ["models/tt_dit/utils/tensor.py", "models/tt_dit/utils/tensor.py:949"],
        },
    },
    {
        "op": "ttnn.cumsum",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [5],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "03_5_bf16_i-dram_407bc1",
        "kernel_key": ["AccumulationProgramFactory", "tile_axis", "SCAN_WIDTH", "BFLOAT16"],
        "covers": {"models": ["dit-common"], "merged_calls": 2, "sources": ["models/tt_dit/utils/tensor.py"]},
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_cumsum(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
