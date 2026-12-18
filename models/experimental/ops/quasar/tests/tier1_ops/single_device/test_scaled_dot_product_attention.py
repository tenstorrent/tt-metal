# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.scaled_dot_product_attention`` (single device).

21 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 206 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, gemma-4-12b, gemma-4-26b-a4b,
gemma-4-31b, glm53-flash, gpt-oss-120b, ideogram-4, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy,
ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, minimax-m3,
qwen3-32b-galaxy, tt-transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.scaled_dot_product_attention"

CASES = [
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["whisper"],
        "phase": "decoder_prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 3, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 3, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 3, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.125},
            "attn_mask": {"k": "lit", "v": None},
            "is_causal": {"k": "lit", "v": True},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": True,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 20, 3, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("grid-dependent: WH n150 8x8, BH p150 compute grid assumed 11x10 (13x10 on un-har" "vested p150)"),
        "id": "00_1x1x3x64_bf16_i-dram_a2cf28",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["glm53-flash", "whisper"],
            "merged_calls": 15,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mla",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:504",
                "models/demos/glm53_flash/tt/dsa.py:1352",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": True},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [2, 2, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "01_1x2x32x32_bf16_i-dram_5186f9",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 51,
            "sources": [
                "models/demos/gemma4/tt/attention/prefill.py:1072",
                "models/demos/gemma4/tt/attention/prefill.py:1072 (_sdpa_single_chunk)",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:forward_prefill",
                "models/demos/minimax_m3/tt/attention/prefill.py:363",
                "models/tt_dit/encoders/qwen3vl/model_qwen3vl.py:725",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": True},
            "sliding_window_size": {"k": "lit", "v": None},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "attention_sink": {
                "k": "t",
                "shape": [1, 2, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_concat_heads": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "120b: base chunk rule (32/32 below 2048 tokens, 256/256 from 2048); grid 8x8 on "
            "WH, device compute grid on BH (assumed 11x10); HiFi4 (prefill_sdpa_math_fidelity"
            " None for 120b); attention_sink = sinks/scaling [1, num_local_heads,1,1] | shrin"
            "k: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for paged c"
            "ache tensors)"
        ),
        "id": "02_1x2x32x64_bf16_i-dram_b9ab0a",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "sink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
            "output_concat_heads(mainline-only)",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 4,
            "sources": ["models/demos/gpt_oss/tt/attention/prefill.py:195"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": True},
            "scale": {"k": "lit", "v": 1.0},
            "sliding_window_size": {"k": "lit", "v": 32},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "sub_core_grids": None,
                    "exp_approx_mode": None,
                    "max_cores_per_head_batch": 16,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 4, 128, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "sliding; prefill_sdpa_program_config: nq<8 & hd<=256 -> narrow -> None (op defau"
            "lts) | shrink: added explicit SDPAProgramConfig (default grid would be the whole"
            " device)"
        ),
        "id": "03_1x2x32x256_bf16_i-dram_372787",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "sliding",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b"],
            "merged_calls": 3,
            "sources": [
                "models/demos/gemma4/tt/attention/prefill.py:1072",
                "models/demos/gemma4/tt/attention/prefill.py:1072 (_sdpa_single_chunk)",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["tt-transformers-common"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": True},
            "scale": {"k": "lit", "v": 0.125},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "sliding_window_size": {"k": "lit", "v": 32},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 128, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "sliding window prefill | sdpa_prefill compute HiFi4/fp32 (packer_l1_acc inferred"
            " False) | shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 o"
            "nly for paged cache tensors)"
        ),
        "id": "04_1x2x32x64_bf16_i-dram_65f43c",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "sliding",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["gemma-4-31b", "tt-transformers-common"],
            "merged_calls": 6,
            "sources": [
                "models/demos/gemma4/tt/attention/prefill.py:1072",
                "models/demos/gemma4/tt/attention/prefill.py:1072 (_sdpa_single_chunk)",
                "tt-transformers:src/tt_transformers/modules/attention/attention_1d.py:649",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["gpt-oss-120b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": True},
            "sliding_window_size": {"k": "lit", "v": 32},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
            "attention_sink": {
                "k": "t",
                "shape": [1, 2, 1, 1],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "output_concat_heads": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "120b: base chunk rule (32/32 below 2048 tokens, 256/256 from 2048); grid 8x8 on "
            "WH, device compute grid on BH (assumed 11x10); HiFi4 (prefill_sdpa_math_fidelity"
            " None for 120b); attention_sink = sinks/scaling [1, num_local_heads,1,1] | shrin"
            "k: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for paged c"
            "ache tensors)"
        ),
        "id": "05_1x2x32x64_bf16_i-dram_0fa5a1",
        "kernel_key": [
            "SDPAProgramFactory",
            "causal",
            "nomask",
            "nopad",
            "dense",
            "sliding",
            "sink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
            "output_concat_heads(mainline-only)",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 12,
            "sources": ["models/demos/gpt_oss/tt/attention/prefill.py:195"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["minimax-m3"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "scale": {"k": "lit", "v": 0.11180339887498948},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "output_concat_heads": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 256, 1536],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "non-causal full attention; q chunk via _sdpa_q_chunk_size on 120 cores (12x10 as"
            "sumed); exp_approx_mode left default"
        ),
        "id": "06_1x1x64x96_bf16_i-dram_aa5af8",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_mcast",
            "output_concat_heads(mainline-only)",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 2,
            "sources": ["models/demos/minimax_m3/tt/vision/attention.py:217"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {"k": "lit", "v": None},
            "is_causal": {"k": "lit", "v": False},
            "scale": {"k": "lit", "v": 0.08838834764831843},
            "sliding_window_size": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "sub_core_grids": None,
                    "exp_approx_mode": None,
                    "max_cores_per_head_batch": 16,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 128, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "no program_config -> auto | shrink: added explicit SDPAProgramConfig (default gr"
            "id would be the whole device)"
        ),
        "id": "07_1x1x64x128_bf16_i-dram_c005dd",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_mcast",
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 3,
            "sources": ["models/demos/z_image_turbo/tt/dit/model_ttnn.py:301"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["z-image-turbo"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {"k": "lit", "v": None},
            "is_causal": {"k": "lit", "v": False},
            "scale": {"k": "lit", "v": 0.04419417679309845},
            "sliding_window_size": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "sub_core_grids": None,
                    "exp_approx_mode": None,
                    "max_cores_per_head_batch": 16,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 4096, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "single-head attention, head_dim 512, seq 4096 | shrink: added explicit SDPAProgr"
            "amConfig (default grid would be the whole device)"
        ),
        "id": "08_1x1x32x512_bf16_i-dram_05b387",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "flux.2-dev", "z-image-turbo"],
            "merged_calls": 6,
            "sources": [
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:439",
                "models/tt_dit/models/vae/vae.py:629",
                "models/tt_dit/models/vae/vae_sd35.py:322",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 4, 1024, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "09_1x1x64x64_bf16_i-dram_19f206",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_mcast",
        ],
        "covers": {
            "models": [
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
            ],
            "merged_calls": 3,
            "sources": [
                "models/tt_dit/encoders/gemma/embeddings_connector.py:201",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:752",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["ltx-2.3-fast-t2v"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 1280, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "[a2v] cross SDPA (_sdpa_pc_by_shape keyed (q=1280, kv=256))",
        "id": "10_1x1x32x64_bf16_i-dram_8aa6b2",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-t2v", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 10,
            "sources": [
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:833",
                "models/tt_dit/models/transformers/wan2_2/attention_wan.py:493",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "scale": {"k": "lit", "v": 0.11180339887498948},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "cu_window_seqlens": {
                "k": "t",
                "shape": [3],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 896, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "windowed (cu_window_seqlens, 3 blocks); head_dim 80 zero-padded to 96",
        "id": "11_1x1x32x96_bf16_i-dram_c7bdf1",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            ["windowed", "offS"],
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {"models": ["dit-encoders"], "merged_calls": 8, "sources": ["models/tt_dit/encoders/vision.py:518"]},
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["minimax-m3"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 16, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 16, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 16, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "scale": {"k": "lit", "v": 0.11180339887498948},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "output_concat_heads": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1296, 1536],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "non-causal full attention; q chunk via _sdpa_q_chunk_size on 120 cores (12x10 as"
            "sumed); exp_approx_mode left default"
        ),
        "id": "12_1x1x16x96_bf16_i-dram_ab935e",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "padmask",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_nomcast",
            "output_concat_heads(mainline-only)",
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 2,
            "sources": ["models/demos/minimax_m3/tt/vision/attention.py:217"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "scale": {"k": "lit", "v": 0.125},
            "attn_mask": {"k": "lit", "v": None},
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": True,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 20, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "test feeds 1-token encoder states [B,1,1280]; grid-dependent: WH n150 8x8, BH p1"
            "50 compute grid assumed 11x10 (13x10 on un-harvested p150)"
        ),
        "id": "13_1x1x1x64_bf16_i-dram_35e273",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "padmask",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_approx",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 28,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:334",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:372",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 52, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 52, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 52, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 14, 500, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "[h3 refiner] non-SP token refiner SDPA (cu_window_seqlens=None in test)",
        "id": "14_1x1x52x128_bf16_i-dram_7fa412",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "padmask",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_mcast",
        ],
        "covers": {
            "models": ["dit-encoders", "minimax-h3"],
            "merged_calls": 2,
            "sources": [
                "models/tt_dit/encoders/vision.py:499",
                "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:752",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["ltx-2.3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 64,
                    "k_chunk_size": 64,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "[text_a] cross SDPA (_sdpa_pc_by_shape keyed (q=32, kv=32))",
        "id": "15_1x1x32x64_bf16_i-dram_5aab57",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            "nomask",
            "padmask",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 31,
            "sources": [
                "models/tt_dit/encoders/vision.py:499",
                "models/tt_dit/models/transformers/ltx/attention_ltx.py:833",
                "models/tt_dit/models/transformers/wan2_2/attention_wan.py:493",
                "models/tt_dit/models/vae/vae_wan2_1.py:237",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 7, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "16_1x1x64x128_bf16_i-dram_c85ba8",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            ["mask", "bcastB", "bcastH"],
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_mcast",
        ],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/encoders/transformer.py:1073"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "17_1x1x32x32_bf16_i-dram_0bbd2b",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            ["mask", "bcastB", "bcastH"],
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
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
                "models/tt_dit/encoders/gemma/model_gemma.py:273",
                "models/tt_dit/encoders/qwen3vl/model_qwen3vl.py:725",
                "models/tt_dit/encoders/transformer.py:1073",
            ],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 64,
                    "k_chunk_size": 64,
                    "exp_approx_mode": False,
                    "min_blocked_pack_tiles": 2,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 8, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "[self_a] masked audio self-attn (column -inf mask for SP padding)",
        "id": "18_1x1x32x64_bf16_i-dram_87e284",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            ["mask", "bcastB", "bcastH"],
            "padmask",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/models/transformers/ltx/attention_ltx.py:780"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {
                "k": "t",
                "shape": [2, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [2, 8, 256, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "19_2x1x64x128_bf16_i-dram_f6d193",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            ["mask", "fullB", "bcastH"],
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_mcast",
        ],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/encoders/transformer.py:1073"],
        },
    },
    {
        "op": "ttnn.transformer.scaled_dot_product_attention",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [2, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "attn_mask": {
                "k": "t",
                "shape": [2, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "is_causal": {"k": "lit", "v": False},
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [1, 1],
                    "q_chunk_size": 32,
                    "k_chunk_size": 32,
                    "exp_approx_mode": False,
                    "sub_core_grids": None,
                },
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [2, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "20_2x2x32x32_bf16_i-dram_2f6d28",
        "kernel_key": [
            "SDPAProgramFactory",
            "noncausal",
            ["mask", "fullB", "bcastH"],
            "nopad",
            "dense",
            "nosw",
            "nosink",
            "V=tensor",
            "nowin",
            "exp_exact",
            "kv_nomcast",
        ],
        "covers": {
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 5,
            "sources": ["models/tt_dit/encoders/transformer.py:1073"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_scaled_dot_product_attention(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
