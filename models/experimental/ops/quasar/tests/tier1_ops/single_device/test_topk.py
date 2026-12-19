# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.topk`` (single device).

6 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 84 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, gemma-4-26b-a4b, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, qwen3-32b-galaxy, qwen3.6-35b-a3b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.topk"

CASES = [
    {
        "op": "ttnn.topk",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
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
        "kwargs": {
            "k": {"k": "lit", "v": 32},
            "dim": {"k": "lit", "v": -1},
            "indices_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": "test-side direct op | shrink: shrunk",
        "id": "00_1x1x32x64_bf16_i-dram_aa1f8d",
        "kernel_key": ["TopKSingleCoreProgramFactory", "GENERATE_INDICES=0", "", "BFLOAT16", True, False],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 17,
            "sources": [
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1025",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1174",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1404",
            ],
        },
    },
    {
        "op": "ttnn.topk",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "k": {"k": "lit", "v": 32},
            "dim": {"k": "lit", "v": -1},
            "indices_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [],
        "notes": "test-side direct op | shrink: shrunk",
        "id": "01_1x1x32x96_bf16_i-dram_da759b",
        "kernel_key": ["TopKSingleCoreProgramFactory", "GENERATE_INDICES=0", "pad", "BFLOAT16", True, False],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": [
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1025",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1174",
            ],
        },
    },
    {
        "op": "ttnn.topk",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"k": {"k": "lit", "v": 8}, "dim": {"k": "lit", "v": -1}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_1x1x1x64_bf16_i-dram_bf6041",
        "kernel_key": ["TopKSingleCoreProgramFactory", "GENERATE_INDICES=1", "", "BFLOAT16", True, False],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "gemma-4-26b-a4b",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 55,
            "sources": [
                "models/common/sampling/tt_log_probs.py:658",
                "models/common/sampling/tt_sampling.py:1280",
                "models/common/sampling/tt_sampling.py:1309",
                "models/common/sampling/tt_sampling.py:1355",
                "models/common/sampling/tt_sampling.py:topk",
                "... +7 more",
            ],
        },
    },
    {
        "op": "ttnn.topk",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "k": {"k": "lit", "v": 8},
            "dim": {"k": "lit", "v": -1},
            "largest": {"k": "lit", "v": True},
            "sorted": {"k": "lit", "v": True},
        },
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk | shrin"
            "k: shrunk"
        ),
        "id": "03_1x1x32x64_f32_i-dram_239699",
        "kernel_key": ["TopKSingleCoreProgramFactory", "GENERATE_INDICES=1", "", "FLOAT32", True, False],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:FusedRouter"],
        },
    },
    {
        "op": "ttnn.topk",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
        "kwargs": {"k": {"k": "lit", "v": 4}, "dim": {"k": "lit", "v": -1}, "sorted": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "04_32x32_bf16_i-dram_9b9812",
        "kernel_key": ["TopKSingleCoreProgramFactory", "GENERATE_INDICES=1", "pad", "BFLOAT16", True, False],
        "covers": {
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 8,
            "sources": [
                "models/common/sampling/tt_sampling.py:1309",
                "models/demos/gpt_oss/tt/topk.py:31",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:817",
            ],
        },
    },
    {
        "op": "ttnn.topk",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "k": {"k": "lit", "v": 8},
            "dim": {"k": "lit", "v": -1},
            "largest": {"k": "lit", "v": True},
            "sorted": {"k": "lit", "v": True},
        },
        "outs": [],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); fp32 stable "
            "topk | shrink: shrunk"
        ),
        "id": "05_1x1x32x96_f32_i-dram_ab4cbc",
        "kernel_key": ["TopKSingleCoreProgramFactory", "GENERATE_INDICES=1", "pad", "FLOAT32", True, False],
        "covers": {"models": ["glm53-flash"], "merged_calls": 1, "sources": ["models/demos/glm53_flash/tt/moe.py:682"]},
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_topk(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
