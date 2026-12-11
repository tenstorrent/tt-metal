# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.divide`` (single device).

7 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 38 statically extracted call(s) made by the tier-1 model tests of:
gemma-4-26b-a4b, glm53-flash, gpt-oss-120b, qwen3.6-35b-a3b, tt-transformers-common, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.divide"

CASES = [
    {
        "op": "ttnn.divide",
        "models": ["gpt-oss-120b"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 32768},
        ],
        "kwargs": {
            "rounding_mode": {"k": "lit", "v": "floor"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "LogProbsCalculator (old single-token path), tp_axis=1, D=8; only on 8/32-device " "meshes | shrink: shrunk"
        ),
        "id": "00_1x1x1x32_f32_i-dram_98b776",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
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
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_log_probs.py:483"],
        },
    },
    {
        "op": "ttnn.divide",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 8, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": "renormalize top-k | shrink: shrunk",
        "id": "01_1x1x8x8_bf16_i-dram_d3b7fc",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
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
            "models": ["gemma-4-26b-a4b", "qwen3.6-35b-a3b"],
            "merged_calls": 8,
            "sources": ["models/demos/blackhole/qwen36/tt/moe/router.py", "models/demos/gemma4/tt/router.py:232"],
        },
    },
    {
        "op": "ttnn.divide",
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
        "id": "02_2_bf16_i-dram_08ab10",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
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
            "sources": ["models/common/metrics.py:189"],
        },
    },
    {
        "op": "ttnn.divide",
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
            "ges from ('BinaryNgDeviceOperation::ProgramFactory', 'DIV', 'TT', 'NONE', 'TILE'"
            ", 'SFPU', ('BFLOAT16', 'BFLOAT16', 'BFLOAT16'), ('I:DRAM', 'I:DRAM', 'I:DRAM'), "
            "'interleaved', (), (), (), ('bfp_padding_widen',)) to ('BinaryNgDeviceOperation:"
            ":ProgramFactory', 'DIV', 'TT', 'NONE', 'TILE', 'SFPU', ('BFLOAT16', 'BFLOAT16', "
            "'BFLOAT16'), ('I:DRAM', 'I:DRAM', 'I:DRAM'), 'interleaved', (), (), (), ())"
        ),
        "key_changed_by_dtype": True,
        "id": "03_2_bf16_i-dram_89ff70",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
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
            ["bfp_padding_widen"],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 8,
            "sources": ["models/common/metrics.py:189"],
        },
    },
    {
        "op": "ttnn.divide",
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
        "id": "04_2_bf16_i-dram_73449f",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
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
            "sources": ["models/common/metrics.py:189"],
        },
    },
    {
        "op": "ttnn.divide",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; indexe"
            "r keys on gathered rows (32 idx heads x 128; kpool 4; ape fp32 [1,1,1,128]) | sh"
            "rink: shrunk"
        ),
        "id": "05_1x1x32x32_f32_i-dram_bc00b5",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
            "TT",
            "NONE",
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
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled"],
        },
    },
    {
        "op": "ttnn.divide",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "06_1x1x1x8_bf16_i-dram_c32f6c",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "DIV",
            "TT",
            "SCALAR_B",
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
            "models": ["gemma-4-26b-a4b", "qwen3.6-35b-a3b", "z-image-turbo"],
            "merged_calls": 9,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "models/demos/gemma4/tt/router.py:232",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:365",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:486",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:527",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_divide(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
