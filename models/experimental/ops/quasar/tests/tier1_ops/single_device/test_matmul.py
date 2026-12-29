# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.matmul`` (single device).

24 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/matmul.md``),
merged from 201 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, gemma-4-26b-a4b, glm53-flash, gpt-
oss-120b, llama3.1-8b, llama3.3-70b-galaxy, ltx-2.3, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b,
qwen3.6-35b-a3b, tt-transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.matmul"

CASES = [
    {
        "op": "ttnn.matmul",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [3, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 1,
                    "per_core_M": 1,
                    "per_core_N": 1,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": False,
                    "gather_in0": True,
                    "hop_cores": [[2, 0, 2, 0]],
                    "num_global_cb_receivers": 1,
                    "untilize_out": False,
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                    "dst_full_sync_en": True,
                },
            },
            "global_cb": {"k": "lit", "v": "prefetcher GlobalCircularBuffer"},
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "sub_device_id": {"k": "lit", "v": "worker SubDeviceId(1)"},
        },
        "outs": [],
        "notes": (
            "prefetcher-fed WO ring matmul; WH global CB: 12 sender cores x 2 receivers (24-c"
            "ore ring), size 728*1088=792064 B (Qwen3-32B dims; derived from qwen_model_confi"
            "g.py) | shrink: gather_in0 ring -> 2 cores [[0,0,1,0]] + hop (2,0); global_cb dr"
            "opped by runtime -> num_global_cb_receivers=1 | shrink: shrunk by kernel_keys/ma"
            "tmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "00_1x1x32x64_bf16_ws-l1_9115e4",
        "kernel_key": [
            "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory",
            ["variant", "gather_in0"],
            ["in0", ["WIDTH_SHARDED", "L1"]],
            ["in1", ["WIDTH_SHARDED", "DRAM"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["global_cb", True],
            ["prefetcher_pipes", False],
            ["hop_cores", True],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 6,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:617",
                "models/demos/llama3_70b_galaxy/tt/llama_attention.py:923",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [32, 26],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 26],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "LM head `decoder_output @ ttnn_linear_weight` (proj_out.weight permuted to [1280"
            ",51866], vocab not tile-aligned -> padded) | shrink: shrunk by kernel_keys/matmu"
            "l.py"
        ),
        "id": "01_1x1x32_bf16_i-l1_59d827",
        "kernel_key": [
            "MatmulMultiCoreProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["pre_transpose", [False, False]],
            ["fp32_acc", False],
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 2,
            "sources": ["models/demos/audio/whisper/tt/whisper_generator.py:534"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 1, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "fused_decay_and_write outer product | shrink: shrunk by kernel_keys/matmul.py | "
            "shrink: out placement -> DRAM interleaved (no memory_config: op default)"
        ),
        "id": "02_1x2x32x1_f32_i-l1_24ff4f",
        "kernel_key": [
            "MatmulMultiCoreProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["pre_transpose", [False, False]],
            ["fp32_acc", True],
        ],
        "covers": {
            "models": ["deepseek-v3", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 9,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:522",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:760",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 3, 3],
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
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 3, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA TP"
            "32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end"
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops); on"
            "e-hot x carry || bucket C=8192 (C_l=256 rows/chip, mode sp); GLM53_PREFILL_BUCKE"
            "TS=2048,8192 from galaxy_defaults; compiled+captured at warmup, replayed per pre"
            "fill chunk; KDA TP32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids ["
            "1,1,C,1] fp32, end_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers"
            " only (no ops); one-hot x carry | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "03_1x1x3x3_bf16_i-dram_61e0b7",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "masked-bucket last-row selector | shrink: shrunk by kernel_keys/matmul.py",
        "id": "04_1x1x1x96_bf16_i-dram_2a53cf",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": [
                "deepseek-v3",
                "glm53-flash",
                "gpt-oss-120b",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 59,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history",
                "models/demos/audio/whisper/tt/whisper_generator.py:1155",
                "models/demos/audio/whisper/tt/whisper_generator.py:1318",
                "models/demos/blackhole/qwen36/tt/model.py",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:522",
                "... +9 more",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["llama3.1-8b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 4, 32],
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
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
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
                "shape": [1, 1, 4, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "one-hot selection matmul; init_device_compute_kernel_config(WH, HiFi4, approx Fa"
            "lse, fp32 True, packer_l1_acc False) | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "05_1x1x4x32_bf16_i-dram_9f6885",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["glm53-flash", "gpt-oss-120b", "llama3.1-8b"],
            "merged_calls": 7,
            "sources": [
                "models/demos/glm53_flash/tt/model_head.py:229",
                "models/demos/gpt_oss/tt/batched_prefill.py:245",
                "models/ttt_compat/tt/model.py:425",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [96, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "pooled EOS rows gathered on host then re-uploaded [B, D] | shrink: shrunk by ker" "nel_keys/matmul.py"
        ),
        "id": "06_1x96_bf16_i-dram_d12aeb",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["dit-encoders", "llama3.1-8b"],
            "merged_calls": 13,
            "sources": ["models/tt_dit/encoders/clip/model_clip.py:180", "models/ttt_compat/tt/model.py:425"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "transpose_a": {"k": "lit", "v": False},
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {"k": "lit", "v": None},
            "activation": {"k": "lit", "v": None},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "TP=4 column/row-parallel weight shard (per device); program config auto | shrink"
            ": shrunk by kernel_keys/matmul.py"
        ),
        "id": "07_32x96_bf16_i-dram_5a160b",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 4,
            "sources": [
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:554",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:630",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:643",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:662",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96, 64],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "decode QKV; wqkv column-parallel [1,1,2880,5120/TP]; L1_WIDTH_SHARDED_MEMORY_CON"
            "FIG (no shard spec; matmul auto-picks) since TP>1; program config auto (shape-de"
            "pendent) | shrink: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP"
            "8_E4M3 (bias, if block-float, -> BFLOAT16)"
        ),
        "id": "08_1x1x1x96_mxfp8_i-dram_8aaecf",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in0"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["WIDTH_SHARDED", "L1"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["global_cb", False],
            ["prefetcher_pipes", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 4,
            "sources": ["models/demos/gpt_oss/tt/attention/decode.py:141"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 6],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 6, 10],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 10],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "validation-tools demo matmul (output metrics computed on host) | shrink: shrunk "
            "by kernel_keys/matmul.py"
        ),
        "id": "09_1x1x8x6_bf16_i-dram_cda57b",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", False],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 5,
            "sources": [
                "models/common/tests/test_validation_tools.py:136",
                "models/common/tests/test_validation_tools.py:149",
                "models/common/tests/test_validation_tools.py:192",
                "models/common/tests/test_validation_tools.py:195",
                "models/common/tests/test_validation_tools.py:262",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "10_1x1x1x96_bf16_i-dram_72b080",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", False],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b"],
            "merged_calls": 1,
            "sources": ["models/demos/gemma4/tt/experts/prefill.py:94 (via experts/decode.py)"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["z-image-turbo"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 32],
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
        "kwargs": {
            "transpose_a": {"k": "lit", "v": False},
            "transpose_b": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "program_config": {"k": "lit", "v": None},
            "activation": {"k": "lit", "v": None},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("nearest-neighbour upsample as one-hot matmul | shrink: shrunk by kernel_keys/mat" "mul.py"),
        "id": "11_64x32_bf16_i-dram_75eca5",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 2,
            "sources": [
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:532",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:554",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
                "shape": [1, 1, 96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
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
        "notes": (
            "0/1 expert_select: this chip's 32 whole experts (ep=1, tp=4) | shrink: shrunk by" " kernel_keys/matmul.py"
        ),
        "id": "12_1x1x64x96_bf16_i-dram_ba4566",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "whisper", "z-image-turbo"],
            "merged_calls": 9,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:397",
                "models/demos/gemma4/tt/experts/prefill.py:94",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:532",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:554",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 24],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                    "math_approx_mode": False,
                },
            },
            "dtype": {"k": "dtype", "v": "FLOAT32"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 24],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; mHC fn"
            " projection (pre4+post4+comb16=24) | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "13_1x1x64x32_f32_i-dram_e10fd3",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mhc_coeffs"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 96, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "compute_kernel_config(init_device_compute_kernel_config)",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                    "math_approx_mode": False,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 96, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "bucket C=8192 (C_l=256 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from"
            " galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; absor"
            "b W_uk | shrink: shrunk by kernel_keys/matmul.py"
        ),
        "id": "14_1x2x96x96_bf16_i-dram_d7afd7",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mla"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [64, 32],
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
        "kwargs": {
            "transpose_a": {"k": "lit", "v": False},
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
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
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "15_64x32_bf16_i-dram_f0f07f",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast1DProgramFactory",
            ["variant", "mcast_in1"],
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["multi_core", True],
            ["extract_shard_sub_blocks", False],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 1,
            "sources": ["models/demos/z_image_turbo/tt/dit/model_ttnn.py:409"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "transpose_a": {"k": "lit", "v": False},
            "transpose_b": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "16_1x2x64x64_bf16_i-dram_1410d1",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "gpt-oss-120b",
                "minimax-m3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 20,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:388",
                "models/demos/gpt_oss/tt/experts_throughput/prefill.py:390",
                "models/demos/gpt_oss/tt/experts_throughput/prefill.py:417",
                "models/demos/minimax_m3/tt/attention/operations.py:161",
                "models/demos/minimax_m3/tt/model.py:423",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [3, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("one-hot row gather x6 (per-token modulation) | shrink: shrunk by kernel_keys/mat" "mul.py"),
        "id": "17_1x1x64x3_bf16_i-dram_8ef61f",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py:336"],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 45, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 64, 45],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 45, 45],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "18_1x2x45x64_bf16_i-dram_867a2d",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["roles", [True, True]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "glm53-flash", "ltx-2.3"],
            "merged_calls": 14,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mla",
                "models/tt_dit/encoders/clip/model_clip.py:486",
                "models/tt_dit/encoders/clip/model_clip.py:497",
                "models/tt_dit/layers/lora.py:370",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "transpose_a": {"k": "lit", "v": False},
            "transpose_b": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "19_1x2x64x64_bf16_i-dram_852e47",
        "kernel_key": [
            "MatmulMultiCoreReuseMcast2DProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, True]],
            ["roles", [True, True]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 3,
            "sources": [
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:375",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:422",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:469",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:503",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["whisper"],
        "phase": "decoder_prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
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
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "20_1x2x32x32_bf16_i-dram_3e882a",
        "kernel_key": [
            "MatmulMultiCoreReuseOptimizedProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["fp32_acc", False],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 4,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:388",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:397",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 96],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 96, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "no program_config (auto-selected, shape-dependent); in1 DRAM interleaved | shrin"
            "k: shrunk by kernel_keys/matmul.py | shrink: block-float -> MXFP8_E4M3 (bias, if"
            " block-float, -> BFLOAT16)"
        ),
        "id": "21_1x2x32x96_bf16_i-dram_4bd4e6",
        "kernel_key": [
            "MatmulMultiCoreReuseOptimizedProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["fp32_acc", False],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:522",
                "models/demos/deepseek_v3/tests/unit/test_matmul.py:760",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 19, 19],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 19, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 19, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "22_1x2x19x19_bf16_i-dram_ebc0ee",
        "kernel_key": [
            "MatmulMultiCoreReuseOptimizedProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["fp32_acc", True],
            ["l1acc", False],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["dit-encoders", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 26,
            "sources": [
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py",
                "models/tt_dit/encoders/clip/model_clip.py:486",
                "models/tt_dit/encoders/clip/model_clip.py:497",
            ],
        },
    },
    {
        "op": "ttnn.matmul",
        "models": ["flux.1-schnell", "flux.1-dev"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 13, 77],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 2, 77, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 2, 13, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shrunk by kernel_keys/matmul.py",
        "id": "23_1x2x13x77_bf16_i-dram_11c4af",
        "kernel_key": [
            "MatmulMultiCoreReuseOptimizedProgramFactory",
            ["in0", ["INTERLEAVED"]],
            ["in1", ["INTERLEAVED"]],
            ["out", ["INTERLEAVED"]],
            ["tile_transpose", [False, False]],
            ["fp32_acc", True],
            ["l1acc", True],
            ["bias", False],
            ["act", None],
        ],
        "covers": {
            "models": ["flux.1-dev", "flux.1-schnell"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/encoders/clip/model_clip.py:497"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_matmul(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
