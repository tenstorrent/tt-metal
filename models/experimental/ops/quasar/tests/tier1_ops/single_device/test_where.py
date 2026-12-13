# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.where`` (single device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 87 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux.2-dev, glm53-flash, gpt-oss-120b, kimi-k3.1, llama3.1-8b, llama3.1-8b-dp-galaxy, ltx-2.3,
ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-m3, qwen3.6-27b, tt-transformers-
common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.where"

CASES = [
    {
        "op": "ttnn.where",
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
                "shape": [1, 1, 32, 2],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": -10000.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA TP"
            "32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end"
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops) | s"
            "hrink: shrunk"
        ),
        "id": "00_1x1x32x1_f32_i-dram_f33f03",
        "kernel_key": [
            "LOWER:binary_ng",
            "BinaryNgDeviceOperation::ProgramFactory",
            "WHERE_TTS",
            "TT",
            "COL_A",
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
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_beta_logits"],
        },
    },
    {
        "op": "ttnn.where",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "Penalties1D.decode_forward; logits replicated (test from_torch w/o mapper), mask"
            "s assumed replicated [B,V] | shrink: shrunk"
        ),
        "id": "01_32x32_bf16_i-dram_21322c",
        "kernel_key": [
            "LOWER:binary_ng",
            "BinaryNgDeviceOperation::ProgramFactory",
            "WHERE_TTS",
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
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 15,
            "sources": [
                "models/common/sampling/tt_penalties.py:39",
                "models/common/sampling/tt_penalties.py:40",
                "models/common/sampling/tt_penalties.py:44",
                "tt-transformers:src/tt_transformers/modules/sampling/penalties_1d.py:316",
                "tt-transformers:src/tt_transformers/modules/sampling/penalties_1d.py:317",
            ],
        },
    },
    {
        "op": "ttnn.where",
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
        "kwargs": {"true_value": {"k": "lit", "v": 1.0}, "false_value": {"k": "lit", "v": 0.0}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_2_bf16_i-dram_c80296",
        "kernel_key": [
            "LOWER:unary",
            "UnaryDeviceOperation::ProgramFactory",
            [["WHERE_TSS"]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "where_tss_kernel.cpp",
            [],
        ],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev", "tt-transformers-common"],
            "merged_calls": 31,
            "sources": [
                "models/common/metrics.py:218",
                "models/common/sampling/tt_sampling.py:611",
                "models/tt_dit/encoders/transformer.py:592",
            ],
        },
    },
    {
        "op": "ttnn.where",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "03_1x32x1_bf16_i-dram_dd20ea",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "WHERE",
            "TTT",
            "COL_BCAST",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
            ],
            "merged_calls": 7,
            "sources": [
                "models/tt_dit/encoders/gemma/embeddings_connector.py:382",
                "models/tt_dit/encoders/transformer.py:311",
            ],
        },
    },
    {
        "op": "ttnn.where",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "Penalties1D.decode_forward; logits replicated (test from_torch w/o mapper), mask"
            "s assumed replicated [B,V] | shrink: shrunk"
        ),
        "id": "04_32x32_bf16_i-dram_f473ca",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "WHERE",
            "TTT",
            "NONE",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "qwen3.6-27b", "tt-transformers-common"],
            "merged_calls": 18,
            "sources": [
                "models/common/sampling/tt_penalties.py:44",
                "models/common/sampling/tt_penalties.py:45",
                "models/common/sampling/tt_penalties.py:51",
                "models/demos/blackhole/qwen36/tt/model.py:531",
                "tt-transformers:src/tt_transformers/modules/sampling/penalties_1d.py:323",
            ],
        },
    },
    {
        "op": "ttnn.where",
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
            {
                "k": "t",
                "shape": [1, 1, 3, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 3, 32],
                "dtype": "BFLOAT16",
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
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops); br"
            "oadcast fp32 condition || bucket C=8192 (C_l=256 rows/chip, mode sp); GLM53_PREF"
            "ILL_BUCKETS=2048,8192 from galaxy_defaults; compiled+captured at warmup, replaye"
            "d per prefill chunk; KDA TP32 glue: h=2 heads, d=128, width 256, 3W=768; rows = "
            "row_ids [1,1,C,1] fp32, end_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) "
            "= buffers only (no ops); broadcast fp32 condition | shrink: shrunk"
        ),
        "id": "05_1x1x1x1_f32_i-dram_9279b4",
        "kernel_key": [
            "TernaryDeviceOperation::TernaryProgramFactory",
            "WHERE",
            "TTT",
            "SCALAR_BCAST",
            ["FLOAT32", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history"],
        },
    },
    {
        "op": "ttnn.where",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 1],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "broadcast [..,1] condition over hidden | broadcast [..,1] condition over hidden;"
            " fixed_height table, forward also trace-captured/replayed | shrink: shrunk"
        ),
        "id": "06_1x1x16x1_u32_i-dram_a363aa",
        "kernel_key": [
            "pred_typecast+TernaryDeviceOperation::TernaryProgramFactory",
            "WHERE",
            "TTT",
            "COL_BCAST",
            ["UINT32", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
        ],
        "covers": {
            "models": ["kimi-k3.1", "minimax-m3"],
            "merged_calls": 13,
            "sources": [
                "models/demos/common/prefill/media/splice.py:157",
                "models/demos/common/prefill/media/splice.py:198",
                "models/demos/deepseek_v3_d_p/tt/kimi_k3/media_splice.py:253",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_where(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
