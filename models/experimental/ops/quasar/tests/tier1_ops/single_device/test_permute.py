# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.permute`` (single device).

11 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 248 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev,
gemma-4-26b-a4b, glm53-flash, gpt-oss-120b, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v,
ltx-2.3-pro-t2v, minimax-m3, qwen3.6-35b-a3b, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.permute"

CASES = [
    {
        "op": "ttnn.permute",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 32, 8],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [3, 1, 2, 0]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "decode tokens per device = 32; MoE (non-optimized: _moe_cls -> MoE since mesh is"
            " not QUAD 16x8 and fabric FABRIC_1D); experts/device = 256/32 = 8; dispatch rows"
            " D=4 | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "00_2x1x32x8_bf16_i-l1_83956a",
        "kernel_key": ["ttnn.permute", "PermuteMultiCoreBlockedGeneric", "ROW_MAJOR", "I"],
        "covers": {
            "models": ["deepseek-v3", "deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_permute.py:48",
                "models/demos/deepseek_v3/tt/moe.py:429",
            ],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 1, 2, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 1, 3, 5, 7, 2, 4, 6]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x1x2x1x2x1x2x32_bf16_i-dram_0d8f8d",
        "kernel_key": ["ttnn.permute", "PermuteMultiCoreBlockedGeneric", "ROW_MAJOR", "rank>4"],
        "covers": {
            "models": ["dit-common", "flux.2-dev", "ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v", "z-image-turbo"],
            "merged_calls": 77,
            "sources": [
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:434",
                "models/tt_dit/models/vae/vae_flux2.py:155",
                "models/tt_dit/models/vae/vae_ltx.py:1094",
                "models/tt_dit/models/vae/vae_ltx.py:1101",
                "models/tt_dit/models/vae/vae_ltx.py:986",
                "... +5 more",
            ],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "unit_vae/vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 2, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 1, 4, 2, 3, 5]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "02_1x1x2x2x2x32_bf16_i-dram_056678",
        "kernel_key": ["ttnn.permute", "PermuteMultiCoreRowInvariant", "ROW_MAJOR", "rank>4"],
        "covers": {
            "models": ["ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 46,
            "sources": [
                "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:73",
                "models/tt_dit/models/vae/vae_ltx.py:658",
                "models/tt_dit/models/vae/vae_wan2_1.py:1027",
                "models/tt_dit/models/vae/vae_wan2_1.py:1058",
            ],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["z-image-turbo"],
        "phase": "vae_setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 2, 3, 1]},
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "pad_value": {"k": "lit", "v": 0.0},
        },
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "03_1x2x1x1_bf16_i-dram_0b3735",
        "kernel_key": ["ttnn.permute", "PermuteMultiCoreTileRowInvariant", "TILE", "I"],
        "covers": {
            "models": [
                "deepseek-v3",
                "gemma-4-26b-a4b",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "qwen3.6-35b-a3b",
                "z-image-turbo",
            ],
            "merged_calls": 49,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/deepseek_v3/tests/unit/test_permute.py:48",
                "models/demos/gemma4/tt/experts/decode.py:234",
                "models/demos/gemma4/tt/experts/prefill.py:219",
                "models/demos/z_image_turbo/tt/vae/consteval.py:138",
                "... +19 more",
            ],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 2, 1, 2, 2, 16],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [6, 0, 3, 1, 4, 2, 5]},
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "pad_value": {"k": "lit", "v": 0.0},
        },
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "04_1x2x2x1x2x2x16_bf16_i-dram_d04acd",
        "kernel_key": ["ttnn.permute", "PermuteMultiCoreTileRowInvariant", "TILE", "rank>4"],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 1,
            "sources": ["models/demos/z_image_turbo/tt/dit/model_ttnn.py:810"],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [1, 0, 2, 3]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "decode tokens per device = 8; MoE (non-optimized: _moe_cls -> MoE since mesh is "
            "not QUAD 16x8 and fabric FABRIC_1D); experts/device = 256/32 = 8; dispatch rows "
            "D=4; Experts._forward (default non-quad path): batched linear over 8 local exper"
            "ts, w1/w3 bfp4, w2 bfp8, DRAM interleaved, transpose_b; no program_config (auto)"
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "05_1x2x32x32_bf16_i-l1_485ca6",
        "kernel_key": ["ttnn.permute", "transpose_CN", "TransposeCN", "tile", "I"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3/tt/experts.py:438"],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 2, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 0, 2]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA TP"
            "32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end"
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops) | s"
            "hrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "06_32x2x32_f32_i-dram_58791e",
        "kernel_key": ["ttnn.permute", "transpose_HC", "TransposeHCTiledInterleaved", "alignedC", "I"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "glm53-flash",
                "qwen3.6-35b-a3b",
                "z-image-turbo",
            ],
            "merged_calls": 14,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:kda_prefill_tp",
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1639",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1732",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:654",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["flux.1-schnell", "flux.1-dev"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 2, 1, 3]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_1x1x32x32_bf16_i-dram_93f6e9",
        "kernel_key": ["ttnn.permute", "transpose_HC", "TransposeHCTiledInterleaved", "padC", "I"],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/models/vae/vae_sd35.py:323"],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 2, 1, 3]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "08_1x2x1x32_bf16_i-dram_622283",
        "kernel_key": ["ttnn.permute", "transpose_HC", "prim_permute", "PermuteMultiCoreRowInvariant", "ROW_MAJOR"],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 4,
            "sources": ["models/demos/minimax_m3/tt/attention/msa.py:71"],
        },
    },
    {
        "op": "ttnn.permute",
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
            {"k": "lit", "v": [1, 0]},
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "pad_value": {"k": "lit", "v": 0.0},
        },
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "09_1x32_i32_i-dram_5d03eb",
        "kernel_key": ["ttnn.permute", "transpose_WH", "TransposeWH", "TILE", "I"],
        "covers": {
            "models": [
                "gpt-oss-120b",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 46,
            "sources": [
                "models/demos/audio/whisper/demo/demo.py:119",
                "models/demos/gpt_oss/tt/experts/decode.py:159",
                "models/demos/gpt_oss/tt/experts/prefill.py:166",
                "models/demos/z_image_turbo/tt/dit/consteval.py:21",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:165",
                "... +12 more",
            ],
        },
    },
    {
        "op": "ttnn.permute",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 1, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [0, 2, 1, 3]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: bl" "ock-float -> MXFP8_E4M3"
        ),
        "id": "10_1x32x1x32_mxfp8_i-l1_64dfe1",
        "kernel_key": [
            "ttnn.permute",
            "typecast>transpose_HC>typecast",
            "TransposeHCTiledInterleaved",
            "alignedC",
            "I",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": ["models/demos/gpt_oss/tt/experts/decode.py:156"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_permute(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
