# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.typecast`` (single device).

36 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 534 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, glm53-flash,
gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v,
ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-
transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.typecast"

CASES = [
    {
        "op": "ttnn.typecast",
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
        "kwargs": {"dtype": {"k": "dtype", "v": "BFLOAT16"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x2_bf16_i-dram_f99b96",
        "kernel_key": ["TypecastProgramFactory", "BFLOAT16", "BFLOAT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 213,
            "sources": [
                "models/common/metrics.py:438",
                "models/common/sampling/tt_penalties.py:404",
                "models/common/sampling/tt_penalties.py:43",
                "models/common/sampling/tt_penalties.py:433",
                "models/common/sampling/tt_penalties.py:49",
                "... +35 more",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "BFLOAT16"}},
        "outs": [],
        "notes": " | shrink: shrunk; bfp->BFLOAT16 (op does not accept MX on Quasar)",
        "id": "01_1x32_bf16_i-l1_bb6d41",
        "kernel_key": ["TypecastProgramFactory", "BFLOAT16", "BFLOAT16", "TILE", "TILE", "I:L1", "I:L1"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 11,
            "sources": [
                "models/demos/gpt_oss/tt/attention/decode.py:280",
                "models/demos/gpt_oss/tt/topk.py:29",
                "models/demos/gpt_oss/tt/topk.py:448",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_1x1_bf16_i-dram_7c2417",
        "kernel_key": ["TypecastProgramFactory", "BFLOAT16", "FLOAT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "glm53-flash",
                "ltx-2.3-fast-i2v",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 44,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_beta_logits",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_reduce",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:embed",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:494",
                "... +12 more",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": "recurrent_gated_delta_rule_decode_ttnn high_precision: beta | shrink: shrunk",
        "id": "03_1x1x8_bf16_i-l1_ff33a4",
        "kernel_key": ["TypecastProgramFactory", "BFLOAT16", "FLOAT32", "TILE", "TILE", "I:L1", "I:L1"],
        "covers": {
            "models": ["deepseek-v3-tg", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 14,
            "sources": [
                "models/demos/deepseek_v3/tt/embedding/embedding1d.py:218",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 50],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "INT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "04_1x50_bf16_i-dram_03e657",
        "kernel_key": ["TypecastProgramFactory", "BFLOAT16", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 15,
            "sources": [
                "models/common/sampling/tt_penalties.py:60",
                "models/common/sampling/tt_sampling.py:1027",
                "models/common/sampling/tt_sampling.py:tiebreak",
                "models/tt_dit/encoders/transformer.py:541",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:180",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 3, 3],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "BFLOAT16"},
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
        "id": "05_1x1x3x3_f32_i-dram_6075e2",
        "kernel_key": ["TypecastProgramFactory", "FLOAT32", "BFLOAT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": [
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "glm53-flash",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 98,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/fused_decoder.py:1041",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_src",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_h",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
                "... +24 more",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": "high_precision typecast (inputs already fp32) | shrink: shrunk",
        "id": "06_1x1x32x32_f32_i-dram_2ce70e",
        "kernel_key": ["TypecastProgramFactory", "FLOAT32", "FLOAT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["qwen3.6-27b"],
            "merged_calls": 8,
            "sources": ["models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["z-image-turbo"],
        "phase": "vae_setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "INT32"},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "07_32_f32_i-dram_afdbb8",
        "kernel_key": ["TypecastProgramFactory", "FLOAT32", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 3,
            "sources": ["models/demos/z_image_turbo/tt/vae/consteval.py:241"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 8],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT16"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk | shrin"
            "k: shrunk"
        ),
        "id": "08_1x1x32x8_f32_i-dram_725720",
        "kernel_key": ["TypecastProgramFactory", "FLOAT32", "UINT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn"],
        },
    },
    {
        "op": "ttnn.typecast",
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
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (old single-token path), tp_axis=1, D=8; only on 8/32-device " "meshes | shrink: shrunk"
        ),
        "id": "09_1x1x1x32_f32_i-dram_b320b9",
        "kernel_key": ["TypecastProgramFactory", "FLOAT32", "UINT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 5,
            "sources": ["models/common/sampling/tt_log_probs.py:459"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "BFLOAT16"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "10_1x32_i32_i-dram_b08406",
        "kernel_key": ["TypecastProgramFactory", "INT32", "BFLOAT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 29,
            "sources": [
                "models/common/sampling/tt_penalties.py:37",
                "models/common/sampling/tt_penalties.py:42",
                "models/common/sampling/tt_penalties.py:49",
                "models/common/sampling/tt_penalties.py:55",
                "models/common/sampling/tt_penalties.py:60",
                "... +7 more",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "11_1x1x1x32_i32_i-dram_2f3194",
        "kernel_key": ["TypecastProgramFactory", "INT32", "FLOAT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/sampling/tt_log_probs.py:448"],
        },
    },
    {
        "op": "ttnn.typecast",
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
            {"k": "dtype", "v": "INT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | _adju"
            "st_values_for_tiebreak | vocab 1024; k/p/temp sweep values only change runtime t"
            "ensors | _adjust_values_for_tiebreak | trace capture/replay (topk mode); trace o"
            "ps not recorded | _adjust_values_for_tiebreak | shrink: shrunk"
        ),
        "id": "12_1x1x32x32_i32_i-dram_7177d7",
        "kernel_key": ["TypecastProgramFactory", "INT32", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:177"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["deepseek-v3-tg"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 16, 16],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "UINT16"}},
        "outs": [],
        "notes": (
            "MoEGate.create_shared_state: preallocated gate routing buffers on 32 cores (num_"
            "cores_to_corerangeset(32, 7x10)) | shrink: shrunk"
        ),
        "id": "13_1x16x16_i32_i-l1_eb438b",
        "kernel_key": ["TypecastProgramFactory", "INT32", "UINT16", "TILE", "TILE", "I:L1", "I:L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tt/moe_gate.py:171",
                "models/demos/deepseek_v3/tt/moe_gate.py:374",
                "models/demos/deepseek_v3/tt/moe_gate.py:392",
                "models/demos/deepseek_v3/tt/moe_gate.py:449",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "14_1x32_i32_i-dram_bbcdf3",
        "kernel_key": ["TypecastProgramFactory", "INT32", "UINT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["dit-encoders", "llama3.1-8b", "z-image-turbo"],
            "merged_calls": 7,
            "sources": [
                "models/common/sampling/tt_sampling.py:1416",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:162",
                "models/tt_dit/encoders/transformer.py:551",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 8],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; ids ->"
            " fp32 for packing | shrink: shrunk"
        ),
        "id": "15_1x1x32x8_u16_i-dram_f55890",
        "kernel_key": ["TypecastProgramFactory", "UINT16", "FLOAT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 3,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 32, 32],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "INT32"}},
        "outs": [],
        "notes": (
            "prefill per-device seq = 8 (UNRESOLVED: prompt tokens padded to TILE=32 by align"
            "_prefill_padded_seq_len on TG, then Embedding2D reduce_scatter(dim2, axis0) spli"
            "ts seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated promp"
            "t assumed <=32 tokens); MoEGate; num_iters=1 (B<=70 cores), batch_size_per_iter="
            "8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10) | shrink:"
            " shrunk"
        ),
        "id": "16_2x32x32_u16_hs-l1_2f9dcd",
        "kernel_key": [
            "TypecastProgramFactory",
            "UINT16",
            "INT32",
            "ROW_MAJOR",
            "ROW_MAJOR",
            "S:HEIGHT_SHARDED:L1:ROW_MAJOR",
            "S:HEIGHT_SHARDED:L1:ROW_MAJOR",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:425"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "INT32"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "17_1x1x32x32_u16_i-dram_f5f047",
        "kernel_key": ["TypecastProgramFactory", "UINT16", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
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
            "merged_calls": 10,
            "sources": [
                "models/common/sampling/tt_sampling.py:1421",
                "models/common/sampling/tt_sampling.py:idx",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:613",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1069",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1218",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 16, 16],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "INT32"}},
        "outs": [],
        "notes": (
            "prefill per-device seq = 8 (UNRESOLVED: prompt tokens padded to TILE=32 by align"
            "_prefill_padded_seq_len on TG, then Embedding2D reduce_scatter(dim2, axis0) spli"
            "ts seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated promp"
            "t assumed <=32 tokens); MoEGate; num_iters=1 (B<=70 cores), batch_size_per_iter="
            "8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10) | shrink:"
            " shrunk"
        ),
        "id": "18_2x16x16_u16_hs-l1_1eb72d",
        "kernel_key": [
            "TypecastProgramFactory",
            "UINT16",
            "INT32",
            "TILE",
            "TILE",
            "S:HEIGHT_SHARDED:L1:ROW_MAJOR",
            "S:HEIGHT_SHARDED:L1:ROW_MAJOR",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:369", "models/demos/deepseek_v3/tt/moe_gate.py:387"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (top-K path, use_topk_logprobs), tp_axis=1, D=8; only on 8/32"
            "-device meshes | shrink: shrunk"
        ),
        "id": "19_1x1x32x32_u16_i-dram_f38565",
        "kernel_key": ["TypecastProgramFactory", "UINT16", "UINT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["glm53-flash", "gpt-oss-120b"],
            "merged_calls": 2,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows",
                "models/common/sampling/tt_log_probs.py:666",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "BFLOAT16"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": (
            "test always calls k=1,p=0,temp=1 (top-k path); vocab sharded on last dim | vocab"
            " 1024; k/p/temp sweep values only change runtime tensors | trace capture/replay "
            "(topk mode); trace ops not recorded | shrink: shrunk"
        ),
        "id": "20_1x1x1x32_u32_i-dram_dfbab1",
        "kernel_key": ["TypecastProgramFactory", "UINT32", "BFLOAT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 3,
            "sources": ["tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:134"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["gpt-oss-120b"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (old single-token path), tp_axis=1, D=8; only on 8/32-device " "meshes | shrink: shrunk"
        ),
        "id": "21_1x1x1x32_u32_i-dram_f75976",
        "kernel_key": ["TypecastProgramFactory", "UINT32", "FLOAT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_log_probs.py:448"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "INT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": None}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "22_1x1x32x32_u32_i-dram_d42289",
        "kernel_key": ["TypecastProgramFactory", "UINT32", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 5,
            "sources": ["models/common/sampling/tt_sampling.py:1024", "models/common/sampling/tt_sampling.py:tiebreak"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 32]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 2, 56, 40],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT8"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "23_1x2x2x56x40_bf16_i-dram_348561",
        "kernel_key": [
            "TypecastRowMajorChunkedProgramFactory",
            "BFLOAT16",
            "UINT8",
            "ROW_MAJOR",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
        ],
        "covers": {
            "models": ["flux.2-dev", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 8,
            "sources": ["models/tt_dit/utils/tensor.py:527"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "24_1x1x1x32_f32_i-dram_644a5c",
        "kernel_key": [
            "TypecastRowMajorChunkedProgramFactory",
            "FLOAT32",
            "UINT32",
            "ROW_MAJOR",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 7,
            "sources": ["models/demos/minimax_m3/tt/parallel_embedding.py:222"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "25_1_i32_i-dram_027705",
        "kernel_key": [
            "TypecastRowMajorChunkedProgramFactory",
            "INT32",
            "UINT32",
            "ROW_MAJOR",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
        ],
        "covers": {
            "models": ["dit-encoders", "minimax-h3"],
            "merged_calls": 5,
            "sources": [
                "models/tt_dit/encoders/transformer.py:365",
                "models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py:535",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "26_1x1x1x32_u32_i-dram_be16a4",
        "kernel_key": [
            "TypecastRowMajorChunkedProgramFactory",
            "UINT32",
            "FLOAT32",
            "ROW_MAJOR",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 7,
            "sources": ["models/demos/minimax_m3/tt/parallel_embedding.py:220"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["llama3.3-70b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "BFLOAT16"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": (
            "TTSampling (models/common/sampling, shared with tt-transformers clusters): logit"
            "s bf8->bf16 | shrink: shrunk; bfp->BFLOAT16 (op does not accept MX on Quasar)"
        ),
        "id": "27_1x1x32x32_bf16_i-dram_852e07",
        "kernel_key": ["TypecastSubgridProgramFactory", "BFLOAT16", "BFLOAT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/common/sampling/tt_penalties.py:43",
                "models/common/sampling/tt_penalties.py:57",
                "models/common/sampling/tt_penalties.py:62",
                "models/common/sampling/tt_sampling.py:typecast",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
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
            {"k": "dtype", "v": "INT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "28_1x1x32x32_bf16_i-dram_83b50e",
        "kernel_key": ["TypecastSubgridProgramFactory", "BFLOAT16", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/sampling/tt_sampling.py:1027"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "29_1x1x1x32_f32_i-dram_7ea3e7",
        "kernel_key": ["TypecastSubgridProgramFactory", "FLOAT32", "UINT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_log_probs.py:459"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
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
            {"k": "dtype", "v": "BFLOAT16"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "30_1x1x32x32_i32_i-dram_966143",
        "kernel_key": ["TypecastSubgridProgramFactory", "INT32", "BFLOAT16", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/common/sampling/tt_penalties.py:37",
                "models/common/sampling/tt_penalties.py:55",
                "models/common/sampling/tt_penalties.py:60",
                "models/common/sampling/tt_sampling.py:1037",
                "models/common/sampling/tt_sampling.py:604",
            ],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "INT32"}, "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "31_1x1x32x32_u16_i-dram_a67fa9",
        "kernel_key": ["TypecastSubgridProgramFactory", "UINT16", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/sampling/tt_sampling.py:1421"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "UINT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "32_1x1x32x32_u16_i-dram_ee37cf",
        "kernel_key": ["TypecastSubgridProgramFactory", "UINT16", "UINT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_log_probs.py:666"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "FLOAT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "33_1x1x1x32_u32_i-dram_dec2b2",
        "kernel_key": ["TypecastSubgridProgramFactory", "UINT32", "FLOAT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_log_probs.py:448"],
        },
    },
    {
        "op": "ttnn.typecast",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "dtype", "v": "INT32"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "34_1x1x32x32_u32_i-dram_119156",
        "kernel_key": ["TypecastSubgridProgramFactory", "UINT32", "INT32", "TILE", "TILE", "I:DRAM", "I:DRAM"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/sampling/tt_sampling.py:1024"],
        },
    },
    {
        "op": "ttnn.typecast",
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
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "_adjust_values_for_tiebreak elementwise chain on top-k values (args approximate)"
            " | shrink: unmodelled op/record, unchanged"
        ),
        "id": "35_1x1x32x64_bf16_i-dram_935497",
        "kernel_key": ["UNMODELLED", "ttnn.typecast"],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 3,
            "sources": ["models/common/sampling/tt_sampling.py:1024"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_typecast(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
