# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.le`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 34 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux.2-dev, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.le"

CASES = [
    {
        "op": "ttnn.le",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_2_bf16_i-dram_93ac81",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LE",
            "TT",
            "NONE",
            "RM",
            "SFPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 4,
            "sources": ["models/common/metrics.py:211"],
        },
    },
    {
        "op": "ttnn.le",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | shrink: shrunk; bfp->BFLOAT16 | bfp-only path unreachable on Quasar: key chan"
            "ges from ('BinaryNgDeviceOperation::ProgramFactory', 'LE', 'TT', 'NONE', 'TILE',"
            " 'FPU', ('BFLOAT16', 'BFLOAT16', 'BFLOAT16'), ('I:DRAM', 'I:DRAM', 'I:DRAM'), 'i"
            "nterleaved', (), (), (), ()) to ('BinaryNgDeviceOperation::ProgramFactory', 'LE'"
            ", 'TT', 'NONE', 'TILE', 'SFPU', ('BFLOAT16', 'BFLOAT16', 'BFLOAT16'), ('I:DRAM',"
            " 'I:DRAM', 'I:DRAM'), 'interleaved', (), (), (), ())"
        ),
        "key_changed_by_dtype": True,
        "id": "01_2_bf16_i-dram_fdd2da",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LE",
            "TT",
            "NONE",
            "TILE",
            "FPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 8,
            "sources": ["models/common/metrics.py:211"],
        },
    },
    {
        "op": "ttnn.le",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_2_bf16_i-dram_3ee38d",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LE",
            "TT",
            "NONE",
            "TILE",
            "SFPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 4,
            "sources": ["models/common/metrics.py:211"],
        },
    },
    {
        "op": "ttnn.le",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "03_1x1x1x32_f32_i-dram_2c6f04",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LE",
            "TT",
            "ROW_A_COL_B",
            "TILE",
            "SFPU",
            ["FLOAT32", "FLOAT32", "FLOAT32"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 18,
            "sources": ["models/tt_dit/encoders/transformer.py:589"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_le(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
