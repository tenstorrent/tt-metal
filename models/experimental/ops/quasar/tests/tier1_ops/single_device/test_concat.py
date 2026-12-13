# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.concat`` (single device).

8 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 710 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev,
gemma-4-26b-a4b, glm53-flash, gpt-oss-120b, ideogram-4, llama3.1-8b, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v,
ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b,
qwen3.6-35b-a3b, tt-transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.concat"

CASES = [
    {
        "op": "ttnn.concat",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 1, 32],
                        "dtype": "BFLOAT16",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 1, 32],
                        "dtype": "BFLOAT16",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x1x1x1x32_bf16_i-dram_3a4c72",
        "kernel_key": ["ttnn.concat", "ConcatProgramFactory", "ROW_MAJOR", "I", "I", ""],
        "covers": {
            "models": ["dit-common", "ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v", "z-image-turbo"],
            "merged_calls": 437,
            "sources": [
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:668",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:676",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:681",
                "models/tt_dit/layers/conv3d.py:157",
                "models/tt_dit/models/vae/vae_ltx.py:1118",
                "... +10 more",
            ],
        },
    },
    {
        "op": "ttnn.concat",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 32],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 32],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            },
            {"k": "lit", "v": -1},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x1x1x32_bf16_i-dram_717a04",
        "kernel_key": ["ttnn.concat", "ConcatProgramFactory", "TILE", "I", "I", ""],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "gemma-4-26b-a4b",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 225,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._kg_rm",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe.__call__",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_reduce_groups",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:embed",
                "... +43 more",
            ],
        },
    },
    {
        "op": "ttnn.concat",
        "models": ["tt-transformers-common"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 32, 32],
                        "dtype": "BFLOAT16",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 1, 32, 32],
                        "dtype": "BFLOAT16",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 3}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "02_1x1x32x32_bf16_i-dram_624f3f",
        "kernel_key": ["ttnn.concat", "ConcatProgramFactory(WIDTH_CONCAT)", "ROW_MAJOR", "I", "I", ""],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/common/sampling/tt_sampling.py:1090",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:517",
            ],
        },
    },
    {
        "op": "ttnn.concat",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 32, 32],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
                    }
                ],
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": (
            "prefill per-device seq = 8 (UNRESOLVED: prompt tokens padded to TILE=32 by align"
            "_prefill_padded_seq_len on TG, then Embedding2D reduce_scatter(dim2, axis0) spli"
            "ts seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated promp"
            "t assumed <=32 tokens); MoEGate; num_iters=1 (B<=70 cores), batch_size_per_iter="
            "8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10); single-e"
            "lement list | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "03_1x32x32_bf16_i-l1_e8c87a",
        "kernel_key": ["ttnn.concat", "to_memory_config", "CopyDefaultTilized", "I", "I", "TILE", ""],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:439", "models/demos/deepseek_v3/tt/moe_gate.py:440"],
        },
    },
    {
        "op": "ttnn.concat",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 32],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    }
                ],
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}},
        "outs": [],
        "notes": ("single-chunk concat | shrink: shapes reduced, key-preserving (outs dropped; reco" "mpute)"),
        "id": "04_1x1x1x32_bf16_i-dram_4dad11",
        "kernel_key": ["ttnn.concat", "to_memory_config", "NO_DEVICE_OP", "same_memory_config"],
        "covers": {
            "models": ["deepseek-v3-tg", "tt-transformers-common", "whisper"],
            "merged_calls": 4,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:927",
                "models/demos/deepseek_v3/tt/model/row_batched_model.py:434",
                "tt-transformers:src/tt_transformers/modules/lm_head/lm_head_1d.py:165",
            ],
        },
    },
    {
        "op": "ttnn.concat",
        "models": ["llama3.1-8b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [2],
                        "dtype": "INT32",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1],
                        "dtype": "INT32",
                        "layout": "ROW_MAJOR",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": (
            "device-side slice starts [0,0,chunk_start,0] | shrink: shapes reduced, key-prese"
            "rving (outs dropped; recompute)"
        ),
        "id": "05_2_i32_i-dram_3ffacf",
        "kernel_key": [
            "ttnn.concat",
            "transpose(-2,-1)>ConcatProgramFactory>transpose(-2,-1)",
            "ROW_MAJOR",
            "I",
            "I",
            "",
        ],
        "covers": {"models": ["llama3.1-8b"], "merged_calls": 1, "sources": ["models/ttt_compat/tt/model.py:989"]},
    },
    {
        "op": "ttnn.concat",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 32, 8],
                        "dtype": "FLOAT32",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 1, 32, 8],
                        "dtype": "FLOAT32",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk | shrin"
            "k: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "06_1x1x32x8_f32_i-dram_83ee83",
        "kernel_key": [
            "ttnn.concat",
            ("untilize_with_unpadding>ConcatProgramFactory(WIDTH_CONCAT)>tilize_with_val_paddi" "ng"),
            "ROW_MAJOR",
            "I",
            "I",
            "",
        ],
        "covers": {
            "models": ["dit-encoders", "glm53-flash", "z-image-turbo"],
            "merged_calls": 22,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:647",
                "models/tt_dit/blocks/rope.py:73",
                "models/tt_dit/encoders/transformer.py:1451",
            ],
        },
    },
    {
        "op": "ttnn.concat",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 3],
                        "dtype": "FLOAT32",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                    {
                        "k": "t",
                        "shape": [1, 1, 1, 3],
                        "dtype": "FLOAT32",
                        "layout": "TILE",
                        "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                    },
                ],
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}},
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
            "shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "07_1x1x1x3_f32_i-dram_b9bf3c",
        "kernel_key": [
            "ttnn.concat",
            "untilize_with_unpadding>ConcatProgramFactory>tilize_with_val_padding",
            "ROW_MAJOR",
            "I",
            "I",
            "",
        ],
        "covers": {
            "models": ["deepseek-v3-tg", "glm53-flash", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 15,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history",
                "models/demos/deepseek_v3/tt/generator.py:1213",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_concat(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
