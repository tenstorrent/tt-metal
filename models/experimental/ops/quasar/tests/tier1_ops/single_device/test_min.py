# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.min`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 19 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-
transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.min"

CASES = [
    {
        "op": "ttnn.min",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "00_1x1x8x32_bf16_i-dram_c885c0",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Min",
            ["clone+fill_implicit_tile_padding"],
            [
                ["transpose_chain", 2],
                ["ReduceMultiCoreW", "MIN", "BFLOAT16", "sfpu", "I:DRAM"],
                ["ReduceMultiCoreH", "MIN", "sfpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:487"],
        },
    },
    {
        "op": "ttnn.min",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 3},
            "keepdim": {"k": "lit", "v": True},
            "sub_core_grids": {"k": "lit", "v": None},
        },
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | _adju"
            "st_values_for_tiebreak | vocab 1024; k/p/temp sweep values only change runtime t"
            "ensors | _adjust_values_for_tiebreak | trace capture/replay (topk mode); trace o"
            "ps not recorded | _adjust_values_for_tiebreak | shrink: shrunk"
        ),
        "id": "01_1x1x32x32_i32_i-dram_724442",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Min",
            [],
            [["ReduceMultiCoreW", "", "MIN", "INT32", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 9,
            "sources": [
                "models/common/sampling/tt_sampling.py:1031",
                "models/common/sampling/tt_sampling.py:tiebreak",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:184",
            ],
        },
    },
    {
        "op": "ttnn.min",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "02_32x32_bf16_i-dram_a1a698",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Min",
            [],
            [["ReduceMultiCoreW", "MIN", "BFLOAT16", "sfpu", "I:DRAM"], ["ReduceMultiCoreH", "MIN", "sfpu"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["models/common/metrics.py:487"],
        },
    },
    {
        "op": "ttnn.min",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "03_32x32_bf16_i-dram_1fe3b3",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Min",
            [],
            [
                ["TilizeWithValPadding"],
                ["ReduceMultiCoreW", "MIN", "BFLOAT16", "sfpu", "I:DRAM"],
                ["ReduceMultiCoreH", "MIN", "sfpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["models/common/metrics.py:487"],
        },
    },
    {
        "op": "ttnn.min",
        "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "_adjust_values_for_tiebreak elementwise chain on top-k values (args approximate)" " | shrink: shrunk"
        ),
        "id": "04_1x1x32x32_bf16_i-dram_e39d23",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Min",
            [],
            [
                ["transpose_chain", 2],
                ["ReduceMultiCoreW", "MIN", "BFLOAT16", "sfpu", "I:DRAM"],
                ["ReduceMultiCoreH", "MIN", "sfpu"],
            ],
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_sampling.py:1031"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_min(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
