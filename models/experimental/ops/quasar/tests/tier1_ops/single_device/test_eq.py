# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.eq`` (single device).

9 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 54 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-transformers-common, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.eq"

CASES = [
    {
        "op": "ttnn.eq",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1.0},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | vocab"
            " 1024; k/p/temp sweep values only change runtime tensors | trace capture/replay "
            "(topk mode); trace ops not recorded | shrink: shrunk"
        ),
        "id": "00_1x1x1x32_bf16_i-dram_59a95c",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
            "TS",
            "NONE",
            "TILE",
            "SFPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "-", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 6,
            "sources": [
                "models/common/sampling/tt_sampling.py:1000",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:136",
            ],
        },
    },
    {
        "op": "ttnn.eq",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [16],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_16_f32_i-dram_1eb3ad",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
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
            "models": ["dit-common", "dit-encoders"],
            "merged_calls": 8,
            "sources": ["models/tt_dit/blocks/rope.py", "models/tt_dit/blocks/rope.py:97"],
        },
    },
    {
        "op": "ttnn.eq",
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
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | _adju"
            "st_values_for_tiebreak | vocab 1024; k/p/temp sweep values only change runtime t"
            "ensors | _adjust_values_for_tiebreak | trace capture/replay (topk mode); trace o"
            "ps not recorded | _adjust_values_for_tiebreak | shrink: shrunk"
        ),
        "id": "02_1x1x32x32_bf16_i-dram_fbf9e6",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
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
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 9,
            "sources": [
                "models/common/sampling/tt_sampling.py:1000",
                "models/common/sampling/tt_sampling.py:tiebreak",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:167",
            ],
        },
    },
    {
        "op": "ttnn.eq",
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
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | _adju"
            "st_values_for_tiebreak | vocab 1024; k/p/temp sweep values only change runtime t"
            "ensors | _adjust_values_for_tiebreak | trace capture/replay (topk mode); trace o"
            "ps not recorded | _adjust_values_for_tiebreak | shrink: shrunk"
        ),
        "id": "03_1x1x32x32_i32_i-dram_c1ed36",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
            "TT",
            "COL_B",
            "TILE",
            "SFPU",
            ["INT32", "INT32", "INT32"],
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
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 9,
            "sources": [
                "models/common/sampling/tt_sampling.py:1034",
                "models/common/sampling/tt_sampling.py:tiebreak",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:187",
            ],
        },
    },
    {
        "op": "ttnn.eq",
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
        "id": "04_2_bf16_i-dram_e10bc7",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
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
            "sources": ["models/common/metrics.py:201"],
        },
    },
    {
        "op": "ttnn.eq",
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
            "ges from ('BinaryNgDeviceOperation::ProgramFactory', 'EQ', 'TT', 'NONE', 'TILE',"
            " 'FPU', ('BFLOAT16', 'BFLOAT16', 'BFLOAT16'), ('I:DRAM', 'I:DRAM', 'I:DRAM'), 'i"
            "nterleaved', (), (), (), ()) to ('BinaryNgDeviceOperation::ProgramFactory', 'EQ'"
            ", 'TT', 'NONE', 'TILE', 'SFPU', ('BFLOAT16', 'BFLOAT16', 'BFLOAT16'), ('I:DRAM',"
            " 'I:DRAM', 'I:DRAM'), 'interleaved', (), (), (), ())"
        ),
        "key_changed_by_dtype": True,
        "id": "05_2_bf16_i-dram_297929",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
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
            "sources": ["models/common/metrics.py:201"],
        },
    },
    {
        "op": "ttnn.eq",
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
        "id": "06_2_bf16_i-dram_2dcc46",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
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
            "sources": ["models/common/metrics.py:201"],
        },
    },
    {
        "op": "ttnn.eq",
        "models": ["z-image-turbo"],
        "phase": "vae_setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 1],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": "one-hot nearest upsample matrix | shrink: shrunk",
        "id": "07_1x32_i32_i-dram_846562",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
            "TT",
            "ROW_A_COL_B",
            "TILE",
            "SFPU",
            ["INT32", "INT32", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 3,
            "sources": ["models/demos/z_image_turbo/tt/vae/consteval.py:256"],
        },
    },
    {
        "op": "ttnn.eq",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 3],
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
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops); on"
            "e-hot carry select (x3) || bucket C=8192 (C_l=256 rows/chip, mode sp); GLM53_PRE"
            "FILL_BUCKETS=2048,8192 from galaxy_defaults; compiled+captured at warmup, replay"
            "ed per prefill chunk; KDA TP32 glue: h=2 heads, d=128, width 256, 3W=768; rows ="
            " row_ids [1,1,C,1] fp32, end_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0)"
            " = buffers only (no ops); one-hot carry select (x3) | shrink: shrunk"
        ),
        "id": "08_1x1x1x3_f32_i-dram_29ef73",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "EQ",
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
            "merged_calls": 3,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_eq(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
