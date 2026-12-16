# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.max`` (single device).

11 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 51 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gemma-4-26b-a4b, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy,
qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.max"

CASES = [
    {
        "op": "ttnn.max",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x32_bf16_i-dram_361f08",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreH", "", "MAX", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 5,
            "sources": ["models/common/sampling/tt_log_probs.py:394", "models/demos/gemma4/tt/experts/decode.py:169"],
        },
    },
    {
        "op": "ttnn.max",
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
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "01_2_bf16_i-dram_b07a88",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreW", "", "MAX", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b", "tt-transformers-common"],
            "merged_calls": 5,
            "sources": [
                "models/common/metrics.py:449",
                "models/common/sampling/tt_log_probs.py:374",
                "models/demos/blackhole/qwen36/demo/text_demo.py",
            ],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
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
        "id": "02_1x2_bf16_i-dram_04cbeb",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceSingleCoreHw", "MAX", "BFLOAT16", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 6,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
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
        "id": "03_1x1x8x64_bf16_i-dram_811e39",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            ["clone+fill_implicit_tile_padding"],
            [
                ["transpose_chain", 2],
                ["ReduceMultiCoreW", "MAX", "BFLOAT16", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "MAX", "fpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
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
        "id": "04_1x1x32x32_bf16_i-dram_f253d6",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            [],
            [["ReduceMultiCoreW", "", "MAX", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 17,
            "sources": [
                "models/common/sampling/tt_log_probs.py:374",
                "models/common/sampling/tt_sampling.py:999",
                "models/common/sampling/tt_sampling.py:tiebreak",
                "models/demos/blackhole/qwen36/demo/text_demo.py",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:166",
            ],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 64],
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
        "id": "05_32x64_bf16_i-dram_ef53e2",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            [],
            [["ReduceMultiCoreW", "MAX", "BFLOAT16", "fpu", "I:DRAM"], ["ReduceMultiCoreH", "MAX", "fpu"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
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
        "id": "06_32x32_bf16_i-dram_c98588",
        "kernel_key": ["ReduceDeviceOperation", "Max", [], [["ReduceSingleCoreHw", "MAX", "BFLOAT16", "I:DRAM"]]],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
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
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "07_2_bf16_i-dram_360dd2",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            [],
            [["TilizeWithValPadding"], ["ReduceMultiCoreW", "", "MAX", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 64],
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
        "id": "08_32x64_bf16_i-dram_6bbf26",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            [],
            [
                ["TilizeWithValPadding"],
                ["ReduceMultiCoreW", "MAX", "BFLOAT16", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "MAX", "fpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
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
        "id": "09_1x2_bf16_i-dram_0dd211",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            [],
            [["TilizeWithValPadding"], ["ReduceSingleCoreHw", "MAX", "BFLOAT16", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 7,
            "sources": ["models/common/metrics.py:449"],
        },
    },
    {
        "op": "ttnn.max",
        "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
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
        "id": "10_1x1x32x64_bf16_i-dram_341069",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Max",
            [],
            [
                ["transpose_chain", 2],
                ["ReduceMultiCoreW", "MAX", "BFLOAT16", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "MAX", "fpu"],
            ],
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_sampling.py:999"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_max(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
