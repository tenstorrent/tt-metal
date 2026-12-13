# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.plus_one`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 24 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy,
qwen3-32b-galaxy, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.plus_one"

CASES = [
    {
        "op": "ttnn.plus_one",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1_i32_i-dram_d6cea1",
        "kernel_key": ["PlusOneProgramFactory", "interleaved(NEEDS_NOC_COPY)", "INT32", False],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy", "whisper"],
            "merged_calls": 4,
            "sources": [
                "models/demos/audio/whisper/tests/test_whisper_modules.py:230",
                "models/demos/audio/whisper/tests/test_whisper_modules.py:850",
                "models/demos/audio/whisper/tt/whisper_generator.py:1335",
                "models/demos/audio/whisper/tt/whisper_generator.py:548",
                "models/demos/llama3_70b_galaxy/tt/generator.py:ttnn_decode_forward",
            ],
        },
    },
    {
        "op": "ttnn.plus_one",
        "models": ["gemma-4-31b", "gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"skip_negative_entries": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1_i32_i-dram_3205a8",
        "kernel_key": ["PlusOneProgramFactory", "interleaved(NEEDS_NOC_COPY)", "INT32", True],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
            ],
            "merged_calls": 8,
            "sources": [
                "models/demos/gemma4/tt/model.py:3462",
                "models/demos/gpt_oss/tt/model.py:412",
                "models/ttt_compat/tt/model.py:960",
            ],
        },
    },
    {
        "op": "ttnn.plus_one",
        "models": ["llama3.1-8b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "rot_mat_idxs increment | shrink: shrunk",
        "id": "02_1x1_u32_i-dram_64b38b",
        "kernel_key": ["PlusOneProgramFactory", "interleaved(NEEDS_NOC_COPY)", "UINT32", False],
        "covers": {
            "models": [
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "whisper",
            ],
            "merged_calls": 10,
            "sources": [
                "models/demos/audio/whisper/tt/whisper_generator.py:1339",
                "models/demos/audio/whisper/tt/whisper_generator.py:549",
                "models/demos/gpt_oss/tt/model.py:413",
                "models/demos/llama3_70b_galaxy/tt/generator.py:ttnn_decode_forward",
                "models/ttt_compat/tt/model.py:961",
            ],
        },
    },
    {
        "op": "ttnn.plus_one",
        "models": ["gemma-4-31b", "gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"skip_negative_entries": {"k": "lit", "v": True}},
        "outs": [],
        "notes": "also on rot_mat_idxs [1] int32 | shrink: shrunk",
        "id": "03_1x32_u32_i-dram_78f11b",
        "kernel_key": ["PlusOneProgramFactory", "interleaved(NEEDS_NOC_COPY)", "UINT32", True],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b"],
            "merged_calls": 1,
            "sources": ["models/demos/gemma4/tt/model.py:3460"],
        },
    },
    {
        "op": "ttnn.plus_one",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [1, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]},
            "skip_negative_entries": {"k": "lit", "v": True},
        },
        "outs": [],
        "notes": "unit test advances sharded cur_pos | shrink: shrunk",
        "id": "04_32_i32_hs-l1_163293",
        "kernel_key": ["PlusOneProgramFactory", "sharded", "INT32", True],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tests/unit_tests/test_llama_attention.py"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_plus_one(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
