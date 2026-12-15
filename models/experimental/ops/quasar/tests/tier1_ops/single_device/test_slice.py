# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.slice`` (single device).

15 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 320 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b,
ideogram-4, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v,
ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, tt-transformers-common, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.slice"

CASES = [
    {
        "op": "ttnn.slice",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "starts": {"k": "lit", "v": "tensor-bound _tail_slice_start"},
            "ends": {"k": "lit", "v": "tensor-bound _tail_slice_end"},
            "slice_dim": {"k": "lit", "v": 2},
            "num_devices": {"k": "lit", "v": 4},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("last-token tile extract (device-tensor bound slice) | shrink: shapes unchanged (" "KEY_ERROR)"),
        "id": "00_1x1x128x512_bf16_i-dram_c646d1",
        "kernel_key": ["ttnn.slice", "KEY_ERROR", "TypeError"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 11,
            "sources": [
                "models/demos/gpt_oss/tt/model.py:581",
                "models/demos/gpt_oss/tt/model.py:591",
                "models/ttt_compat/tt/model.py:991",
                "models/ttt_compat/tt/model.py:998",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0]},
            {"k": "lit", "v": [1, 1, 32]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("model_chunk=2048 > S so one chunk; S=32 assumed (prompt padded to multiple of 32" ")"),
        "id": "01_1x1x32_u32_i-dram_52e069",
        "kernel_key": ["ttnn.slice", "NO_DEVICE_OP", "full_slice"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "glm53-flash",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "minimax-m3",
                "z-image-turbo",
            ],
            "merged_calls": 25,
            "sources": [
                (
                    "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:kda_prefill_tp / _conv_h"
                    "istory / _beta_logits"
                ),
                "models/common/sampling/tt_penalties.py:403",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:1721",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2056",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2061",
                "... +15 more",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0]},
            {"k": "lit", "v": [1, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "page table per device [batch_per_shard=1, max_num_blocks/bps=64]; replicated | s"
            "hrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "02_1x32_i32_i-dram_e15041",
        "kernel_key": ["ttnn.slice", "SliceRm", "", "I", "I"],
        "covers": {
            "models": ["deepseek-v3-tg", "gpt-oss-120b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 66,
            "sources": [
                "models/common/sampling/tt_sampling.py:1057",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2103",
                "models/demos/gpt_oss/tt/host_readback.py:60",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [1, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": [0, 0, 0, 0]},
            {"k": "lit", "v": [1, 1, 1, 32]},
        ],
        "kwargs": {
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [1, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]},
        },
        "outs": [],
        "notes": (
            "BH unfused rope: slice cos/sin for q and k (x4 incl. k_rot_end [1,8,1,128]) | sh"
            "rink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "03_1x2x1x32_bf16_hs-l1_5e28fe",
        "kernel_key": ["ttnn.slice", "SliceRmSharded", "", "HS-L1", "HS-L1"],
        "covers": {
            "models": ["qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:752"],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 32]},
            {"k": "lit", "v": [1, 1, 16, 64]},
        ],
        "kwargs": {
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            }
        },
        "outs": [],
        "notes": (
            "q_rope_slice HEIGHT [32,64] on batch_size_per_row cores | shrink: shapes reduced"
            ", key-preserving (outs dropped; recompute)"
        ),
        "id": "04_1x1x16x64_bf16_i-l1_653f1b",
        "kernel_key": ["ttnn.slice", "SliceTile", "", "I", "HS-L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2470"],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 0]},
            {"k": "lit", "v": [1, 1, 32, 8]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("[self_a] unpad gate logits | [text_a] unpad gate logits | [v2a] unpad gate logit" "s"),
        "id": "05_1x1x32x32_bf16_i-dram_7b538e",
        "kernel_key": ["ttnn.slice", "SliceTile", "", "I", "I"],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "minimax-m3",
                "tt-transformers-common",
                "z-image-turbo",
            ],
            "merged_calls": 89,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/fused_decoder.py:1039",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe.__call__",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
                "... +29 more",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 0]},
            {"k": "lit", "v": [1, 1, 8, 32]},
        ],
        "kwargs": {
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            }
        },
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "06_1x1x8x64_bf16_i-l1_b29cd1",
        "kernel_key": ["ttnn.slice", "SliceTile", "", "I", "WS-L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2263",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2264",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 8192, 2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 0, 0]},
            {"k": "lit", "v": [1, 1, 1, 8192, 1]},
            {"k": "lit", "v": [1, 1, 1, 1, 1]},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_1x1x1x8192x2_bf16_i-dram_b19171",
        "kernel_key": ["ttnn.slice", "SliceTile(qsr_batched)", "", "I", "I"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gemma-4-26b-a4b",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "ltx-2.3-fast-i2v",
                "minimax-m3",
                "tt-transformers-common",
                "z-image-turbo",
            ],
            "merged_calls": 88,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._kg_rm",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe.__call__",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_h",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn",
                "... +26 more",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "input_tensor": {
                "k": "t",
                "shape": [1, 1, 128, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "starts": {
                "k": "t",
                "shape": [4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "ends": {
                "k": "t",
                "shape": [4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "slice_dim": {"k": "lit", "v": 2},
            "num_devices": {"k": "lit", "v": 4},
        },
        "outs": [],
        "notes": (
            "runtime-bounds slice of the 32-row logits tile after a traced prefill (seq_len 1"
            "28 %32==0 branch) | shrink: shapes reduced, key-preserving (outs dropped; recomp"
            "ute) | shrink: block-float -> MXFP8_E4M3"
        ),
        "id": "08_1x1x128x32_mxfp8_i-dram_818a85",
        "kernel_key": ["ttnn.slice", "SliceTileTensorArgs", "TILE"],
        "covers": {
            "models": [
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 16,
            "sources": [
                "models/common/sampling/tt_penalties.py:372",
                "models/common/sampling/tt_penalties.py:403",
                "models/demos/gpt_oss/tt/model.py:941",
                "models/demos/llama3_70b_galaxy/tt/llama_model.py:_select_last_token_row",
                "models/tt_dit/utils/tensor.py:979",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 1056],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 7, 0]},
            {"k": "lit", "v": [1, 1, 8, 1056]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("decode upr8: filler row | shrink: shapes reduced, key-preserving (outs dropped; " "recompute)"),
        "id": "09_1x1x8x1056_bf16_i-l1_ce5494",
        "kernel_key": [
            "ttnn.slice",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreBlockInterleaved|I|I|bf16"
                "acc]>SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreBlockInterlea"
                "ved|I|I|bf16acc]"
            ),
            "",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/generator.py:1206"],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32, 2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 0, 1]},
            {"k": "lit", "v": [1, 1, 1, 32, 2]},
            {"k": "lit", "v": [1, 1, 1, 1, 1]},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "10_1x1x1x32x2_bf16_i-dram_79c95b",
        "kernel_key": [
            "ttnn.slice",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreInterleaved|I|I|bf16acc]>"
                "SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreDefault|I|I|bf16ac"
                "c]"
            ),
            "",
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 6,
            "sources": [
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:598",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:613",
            ],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 16],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [0, 0, 0, 8]},
            {"k": "lit", "v": [1, 1, 32, 16]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; ids / "
            "sel | shrink: shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "11_1x1x32x16_f32_i-dram_505960",
        "kernel_key": [
            "ttnn.slice",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreInterleaved|I|I|fp32acc]>"
                "SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreDefault|I|I|fp32ac"
                "c]"
            ),
            "",
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill.ffn"],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "ND_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "lit", "v": [0, 0, 0, 0]},
            {"k": "lit", "v": [1, 1, 32, 32]},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": (
            "read_cache: full-cache copy ND-sharded -> DRAM interleaved (k, v, index_k) | shr"
            "ink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: block-fl"
            "oat -> MXFP8_E4M3 | shrink: shard grid still uses 8 cores"
        ),
        "id": "12_1x1x32x32_mxfp8_nd-dram_2403f2",
        "kernel_key": ["ttnn.slice", "to_memory_config", "CopyDefaultTilized", "ND-DRAM", "I", "TILE", ""],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/minimax_m3/tests/unit/test_attention_packed_vs_alone.py:193"],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "slice_start": {"k": "lit", "v": [0, 0, 0]},
            "slice_end": {"k": "lit", "v": [1, 32, 32]},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "hand-authored: HS-L1 [32,32]-shard ROW_MAJOR batch slice 2->1: input on 2 cores,"
            " output on 1 (ReshardSameWidth<L1>) || original: decode tokens per device = 8; M"
            "oEGate; num_iters=1 (B<=70 cores), batch_size_per_iter=8, io mem HEIGHT_SHARDED "
            "[32,32] on num_cores_to_corerangeset(8, 7x10); shared-state output buffer slice"
        ),
        "id": "13_2x32x32_bf16_hs-l1_4ad355",
        "kernel_key": [
            "ttnn.slice",
            "to_memory_config",
            "reshard",
            "ReshardSameWidth<L1>",
            "HS-L1",
            "HS-L1",
            "ROW_MAJOR",
        ],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 3,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:360", "models/demos/deepseek_v3/tt/moe_gate.py:396"],
        },
    },
    {
        "op": "ttnn.slice",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "ccl": None,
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
        "kwargs": {
            "slice_start": {"k": "lit", "v": [0, 0, 0]},
            "slice_end": {"k": "lit", "v": [1, 16, 16]},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 16, 16],
                "dtype": "UINT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "hand-authored: HS-L1 [32,32]-shard UINT16 TILE batch slice 2->1 rows-of-tiles: i"
            "nput on 2 cores, output on 1 (same shard width -> ReshardSameWidth<L1>) || origi"
            "nal: decode tokens per device = 8; MoEGate; num_iters=1 (B<=70 cores), batch_siz"
            "e_per_iter=8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10"
            "); input indices slice"
        ),
        "id": "14_2x16x16_u16_hs-l1_a36df4",
        "kernel_key": ["ttnn.slice", "to_memory_config", "reshard", "ReshardSameWidth<L1>", "HS-L1", "HS-L1", "TILE"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 4,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:343", "models/demos/deepseek_v3/tt/moe_gate.py:377"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_slice(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
