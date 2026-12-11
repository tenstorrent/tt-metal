# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.to_layout`` (single device).

22 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 885 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, gemma-4-12b,
gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, kimi-k2.7-rmsnorm, kimi-k3.1, llama3.1-8b, llama3.1-8b-dp-
galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3,
qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, resnet50, tt-transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper,
z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.to_layout"

CASES = [
    {
        "op": "ttnn.to_layout",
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
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "00_1x1x1x32_i32_i-dram_03852b",
        "kernel_key": ["ttnn.to_layout", "NO_DEVICE_OP", "same_layout"],
        "covers": {
            "models": ["deepseek-v3-tg", "tt-transformers-common", "whisper"],
            "merged_calls": 8,
            "sources": [
                "models/common/sampling/tt_log_probs.py:445",
                "models/demos/audio/whisper/demo/demo.py:120",
                "models/demos/deepseek_v3/tt/moe.py:410",
                "models/demos/deepseek_v3/tt/moe.py:427",
                "models/demos/deepseek_v3/tt/moe_gate.py:448",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": "x4 | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x8x8x128_bf16_hs-l1_719cd3",
        "kernel_key": ["ttnn.to_layout", "pad>tilize", "HS"],
        "covers": {
            "models": ["qwen3-32b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_attention.py:780"],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["whisper"],
        "phase": "decoder_prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 1056],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "02_32x1056_bf16_i-dram_3786da",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreBlock", "I", "I", "bf16acc", ""],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "minimax-m3",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 17,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:964",
                "models/demos/deepseek_v3/tt/moe.py:430",
                "models/demos/deepseek_v3/tt/moe.py:465",
                "models/demos/deepseek_v3/tt/moe.py:496",
                "models/demos/gemma4/tt/model.py:2765",
                "... +5 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1056],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {"sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "03_1x1x32x1056_i32_i-dram_84787e",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreBlock", "I", "I", "fp32acc", "int32"],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/sampling/tt_sampling.py:597"],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "metrics layout-invariant wrapper (RM input) | shrink: shapes reduced, key-preser"
            "ving (outs dropped; recompute)"
        ),
        "id": "04_64x32_bf16_i-dram_402ee7",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreDefault", "I", "I", "bf16acc", ""],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "gpt-oss-120b",
                "minimax-m3",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 83,
            "sources": [
                "models/common/metrics.py:434",
                "models/demos/deepseek_v3/tt/moe.py:465",
                "models/demos/deepseek_v3/tt/moe_gate.py:431",
                "models/demos/gpt_oss/tt/experts_throughput/prefill.py:361",
                "models/demos/minimax_m3/tt/attention/msa.py:220",
                "... +19 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (top-K path, use_topk_logprobs), tp_axis=1, D=8; only on 8/32"
            "-device meshes | shrink: shapes reduced, key-preserving (outs dropped; recompute"
            ")"
        ),
        "id": "05_1x1x64x32_u32_i-dram_926c3d",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreDefault", "I", "I", "fp32acc", ""],
        "covers": {
            "models": ["glm53-flash", "gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 6,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_src",
                "models/common/sampling/tt_log_probs.py:668",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["deepseek-v3-tg"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 64, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "prefill per-device seq = 8 (UNRESOLVED: prompt tokens padded to TILE=32 by align"
            "_prefill_padded_seq_len on TG, then Embedding2D reduce_scatter(dim2, axis0) spli"
            "ts seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated promp"
            "t assumed <=32 tokens); MoEGate; num_iters=1 (B<=70 cores), batch_size_per_iter="
            "8, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset(8, 7x10) | shrink:"
            " shapes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "06_1x64x32_i32_i-l1_6b229e",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreDefault", "I", "I", "fp32acc", "int32"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:430"],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": "x2 (q,k) | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_1x1x64x32_bf16_hs-l1_e2b235",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreSharded", "HS-L1", "HS-L1", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3-tg", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": [
                "models/demos/deepseek_v3/tt/moe_gate.py:386",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:516",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {"dtype": {"k": "dtype", "v": "MXFP8_E4M3"}},
        "outs": [],
        "notes": (
            " | shrink: shapes reduced, key-preserving (outs dropped; recompute) | shrink: bl"
            "ock-float -> MXFP8_E4M3 | bfp-only path unreachable on Quasar: key tilize|Tilize"
            "MultiCoreSharded|HS-L1|HS-L1|fp32acc -> tilize|TilizeMultiCoreSharded|HS-L1|HS-L"
            "1|bf16acc"
        ),
        "key_changed_by_dtype": True,
        "id": "08_1x1x64x32_bf16_hs-l1_1b92b4",
        "kernel_key": ["ttnn.to_layout", "tilize", "TilizeMultiCoreSharded", "HS-L1", "HS-L1", "fp32acc", ""],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 3,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:677"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:605"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:883"),
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1056],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "09_1x1056_bf16_i-dram_d76293",
        "kernel_key": [
            "ttnn.to_layout",
            "tilize_with_val_padding",
            "TilizeWithValPaddingMultiCoreBlockInterleaved",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "kimi-k2.7-rmsnorm",
                "minimax-h3",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 22,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:964",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/deepseek_v3/tt/moe.py:430",
                "models/demos/deepseek_v3/tt/moe.py:496",
                "models/demos/deepseek_v3_d_p/tt/tt_distributed_rms_norm.py:246",
                "... +12 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "metrics layout-invariant wrapper (RM input)",
        "id": "10_1x2_bf16_i-dram_117c3a",
        "kernel_key": [
            "ttnn.to_layout",
            "tilize_with_val_padding",
            "TilizeWithValPaddingMultiCoreDefault",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "flux.2-dev",
                "glm53-flash",
                "gpt-oss-120b",
                "ltx-2.3",
                "qwen3.6-27b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 245,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history",
                "models/common/metrics.py:434",
                "models/common/sampling/tt_log_probs.py:392",
                "models/common/sampling/tt_log_probs.py:398",
                "models/common/sampling/tt_log_probs.py:422",
                "... +31 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["minimax-m3"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 16, 1],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "is_img mask to TILE for where | is_img mask to TILE for where; fixed_height tabl"
            "e, forward also trace-captured/replayed"
        ),
        "id": "11_1x1x16x1_u32_i-dram_04fe9a",
        "kernel_key": [
            "ttnn.to_layout",
            "tilize_with_val_padding",
            "TilizeWithValPaddingMultiCoreDefault",
            "I",
            "I",
            "fp32acc",
            "",
        ],
        "covers": {
            "models": ["gpt-oss-120b", "kimi-k3.1", "minimax-m3", "tt-transformers-common"],
            "merged_calls": 20,
            "sources": [
                "models/common/sampling/tt_log_probs.py:445",
                "models/common/sampling/tt_log_probs.py:464",
                "models/demos/common/prefill/media/splice.py:156",
                "models/demos/common/prefill/media/splice.py:197",
                "models/demos/deepseek_v3_d_p/tt/kimi_k3/media_splice.py:249",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "TILE"},
            {"k": "lit", "v": None},
        ],
        "kwargs": {"memory_config": {"k": "lit", "v": None}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "12_1x32_i32_i-dram_3929eb",
        "kernel_key": [
            "ttnn.to_layout",
            "tilize_with_val_padding",
            "TilizeWithValPaddingMultiCoreDefault",
            "I",
            "I",
            "fp32acc",
            "int32",
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 1,
            "sources": ["models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:161"],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1056],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "13_1x1x32x1056_bf16_i-dram_83fefd",
        "kernel_key": ["ttnn.to_layout", "untilize", "UntilizeBlock", "I", "I", "bf16acc", ""],
        "covers": {
            "models": ["deepseek-v3-tg", "dit-encoders", "gpt-oss-120b", "minimax-h3", "minimax-m3"],
            "merged_calls": 12,
            "sources": [
                "models/demos/deepseek_v3/tt/moe.py:404",
                "models/demos/deepseek_v3/tt/moe.py:472",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:66",
                "models/demos/minimax_m3/multimodal/encoder.py:166",
                "models/demos/minimax_m3/tt/vision/projector.py:29",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "metrics layout-invariant wrapper (RM input) | shrink: shapes reduced, key-preser"
            "ving (outs dropped; recompute)"
        ),
        "id": "14_64x32_bf16_i-dram_86071c",
        "kernel_key": ["ttnn.to_layout", "untilize", "UntilizeMultiCore", "I", "I", "bf16acc", ""],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "glm53-flash",
                "gpt-oss-120b",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "minimax-m3",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 142,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_src",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:kda_prefill_tp",
                "models/common/metrics.py:434",
                "models/demos/deepseek_v3/tt/moe.py:472",
                "... +24 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (top-K path, use_topk_logprobs), tp_axis=1, D=8; only on 8/32"
            "-device meshes | shrink: shapes reduced, key-preserving (outs dropped; recompute"
            ")"
        ),
        "id": "15_1x1x64x32_u32_i-dram_90ccb1",
        "kernel_key": ["ttnn.to_layout", "untilize", "UntilizeMultiCore", "I", "I", "fp32acc", ""],
        "covers": {
            "models": ["glm53-flash", "gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._kg_rm",
                "models/common/sampling/tt_log_probs.py:667",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["resnet50"],
        "phase": "vision_large_1024",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "L-layer4_module2-3 WH conv1 output -> RM | test_resnet_50 runs model 3x: run1=fi"
            "rst_run (ops_parallel_config empty), runs 2-3=optimized_run. Shard grids of the "
            "large model are auto-selected by conv (HS 64 cores for layer1/2, BLOCK 8x8 for l"
            "ayer3/4) - inferred, not computed. | shrink: shapes reduced, key-preserving (out"
            "s dropped; recompute) | shrink: block-float -> MXFP8_E4M3"
        ),
        "id": "16_1x1x64x32_mxfp8_bs-l1_8df412",
        "kernel_key": ["ttnn.to_layout", "untilize", "UntilizeShardSpecIdentical", "BS-L1", "BS-L1", "bf16acc", ""],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 4,
            "sources": [
                "models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:220"
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": ("back to RM, x2 | shrink: shapes reduced, key-preserving (outs dropped; recompute" ")"),
        "id": "17_1x1x64x32_bf16_hs-l1_a517f5",
        "kernel_key": ["ttnn.to_layout", "untilize", "UntilizeShardSpecIdentical", "HS-L1", "HS-L1", "bf16acc", ""],
        "covers": {
            "models": ["qwen3-32b-galaxy", "resnet50"],
            "merged_calls": 6,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:536",
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:220"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:272"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:584"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:862"),
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1056],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "18_1x1x1x1056_bf16_i-dram_3772f6",
        "kernel_key": [
            "ttnn.to_layout",
            "untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreBlockInterleaved",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "minimax-h3",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "whisper",
            ],
            "merged_calls": 15,
            "sources": [
                "models/demos/audio/whisper/tt/whisper_generator.py:541",
                "models/demos/blackhole/qwen36/demo/text_demo.py",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/deepseek_v3/tt/moe.py:404",
                "models/demos/minimax_m3/multimodal/encoder.py:166",
                "... +6 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1056],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; EpMoe."
            "_call_rows on 2048 rows, k=8 (plan/xffn/combine_rm are generic_op) || bucket C=8"
            "192 (C_l=256 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from galaxy_de"
            "faults; compiled+captured at warmup, replayed per prefill chunk; EpMoe._call_row"
            "s on 2048 rows, k=8 (plan/xffn/combine_rm are generic_op) | shrink: shapes reduc"
            "ed, key-preserving (outs dropped; recompute)"
        ),
        "id": "19_1x1056_u32_i-dram_423eb6",
        "kernel_key": [
            "ttnn.to_layout",
            "untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreBlockInterleaved",
            "I",
            "I",
            "fp32acc",
            "",
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows"],
        },
    },
    {
        "op": "ttnn.to_layout",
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
            },
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "metrics layout-invariant wrapper (RM input)",
        "id": "20_1x2_bf16_i-dram_5d37da",
        "kernel_key": [
            "ttnn.to_layout",
            "untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreInterleaved",
            "I",
            "I",
            "bf16acc",
            "",
        ],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-common",
                "dit-encoders",
                "flux.2-dev",
                "gemma-4-26b-a4b",
                "glm53-flash",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "ltx-2.3",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 281,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history",
                "models/common/metrics.py:434",
                "models/common/sampling/tt_log_probs.py:386",
                "models/common/sampling/tt_log_probs.py:392",
                "models/common/sampling/tt_log_probs.py:396",
                "... +41 more",
            ],
        },
    },
    {
        "op": "ttnn.to_layout",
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
            {"k": "layout", "v": "ROW_MAJOR"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("LogProbsCalculator (old single-token path), tp_axis=1, D=8; only on 8/32-device " "meshes"),
        "id": "21_1x1x1x32_u32_i-dram_531603",
        "kernel_key": [
            "ttnn.to_layout",
            "untilize_with_unpadding",
            "UntilizeWithUnpaddingMultiCoreInterleaved",
            "I",
            "I",
            "fp32acc",
            "",
        ],
        "covers": {
            "models": ["dit-encoders", "gpt-oss-120b", "tt-transformers-common", "z-image-turbo"],
            "merged_calls": 10,
            "sources": [
                "models/common/sampling/tt_log_probs.py:461",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:164",
                "models/tt_dit/encoders/transformer.py:552",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_to_layout(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
