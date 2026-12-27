# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.lt`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 26 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.lt"

CASES = [
    {
        "op": "ttnn.lt",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 3.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA TP"
            "32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end"
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops) || "
            "bucket C=8192 (C_l=256 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from"
            " galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA T"
            "P32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, en"
            "d_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops) | "
            "shrink: shrunk"
        ),
        "id": "00_1x1x1x1_f32_i-dram_7e245e",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LT",
            "TS",
            "NONE",
            "TILE",
            "SFPU",
            ["FLOAT32", "FLOAT32", "FLOAT32"],
            ["I:DRAM", "-", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["dit-common", "dit-encoders", "glm53-flash"],
            "merged_calls": 12,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history",
                "models/tt_dit/blocks/rope.py",
                "models/tt_dit/blocks/rope.py:103",
                "models/tt_dit/blocks/rope.py:97",
            ],
        },
    },
    {
        "op": "ttnn.lt",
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
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "_adjust_values_for_tiebreak elementwise chain on top-k values (args approximate)"
            " | 2nd operand maxv = ttnn.max(gathered_values, dim=3, keepdim=True) [1,1,B,1] ("
            "tt_sampling.py:999) | shrink: shrunk"
        ),
        "id": "01_1x1x32x32_bf16_i-dram_fed302",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LT",
            "TT",
            "COL_B",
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
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 12,
            "sources": [
                "models/common/sampling/tt_sampling.py:1001",
                "models/common/sampling/tt_sampling.py:tiebreak",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:168",
            ],
        },
    },
    {
        "op": "ttnn.lt",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA TP"
            "32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end"
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops); ro"
            "w < valid end | shrink: shrunk"
        ),
        "id": "02_1x1x32x1_f32_i-dram_12c5c9",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "LT",
            "TT",
            "SCALAR_B",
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
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_beta_logits / kda_prefi" "ll_tp"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_lt(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
