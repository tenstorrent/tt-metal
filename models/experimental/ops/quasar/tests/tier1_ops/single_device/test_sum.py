# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.sum`` (single device).

16 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 59 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, gemma-4-26b-a4b, glm53-flash, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy,
llama3.3-70b-galaxy, qwen3-32b-galaxy, qwen3.6-35b-a3b, tt-transformers-common, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.sum"

CASES = [
    {
        "op": "ttnn.sum",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "full reduction -> rank-0 scalar (shape inferred) | shrink: shrunk",
        "id": "00_1x1x8x64_f32_i-dram_e6228b",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            ["clone+fill_implicit_tile_padding"],
            [
                ["FastReduceNC", "reduce_nc.cpp", 2, "FLOAT32"],
                ["ReduceMultiCoreW", "SUM", "FLOAT32", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "SUM", "fpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:306"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 2},
            "keepdim": {"k": "lit", "v": True},
            "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]},
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x1x1x32_bf16_i-dram_db0c31",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreH", "", "SUM", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "tt-transformers-common"],
            "merged_calls": 4,
            "sources": ["models/common/sampling/tt_log_probs.py:424", "models/common/sampling/tt_log_probs.py:512"],
        },
    },
    {
        "op": "ttnn.sum",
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
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_1x1x1x8_bf16_i-dram_90f2c8",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreW", "", "SUM", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["gemma-4-26b-a4b", "qwen3.6-35b-a3b", "tt-transformers-common"],
            "merged_calls": 11,
            "sources": [
                "models/common/sampling/tt_log_probs.py:405",
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "models/demos/gemma4/tt/router.py:219",
            ],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
            "keepdim": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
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
        "outs": [],
        "notes": "single `device` fixture (device 0 of T3K) | shrink: shrunk",
        "id": "03_1x1x32x8_bf16_i-l1_53cb8f",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreW", "", "SUM", "BFLOAT16", "fpu", "I:L1", "I:L1"]],
        ],
        "covers": {
            "models": ["deepseek-v3"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_reduce.py:45",
                "models/demos/deepseek_v3/tests/unit/test_reduce.py:97",
            ],
        },
    },
    {
        "op": "ttnn.sum",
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
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; EpMoe."
            "_call_rows on 2048 rows, k=8 (plan/xffn/combine_rm are generic_op) || bucket C=8"
            "192 (C_l=256 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from galaxy_de"
            "faults; compiled+captured at warmup, replayed per prefill chunk; EpMoe._call_row"
            "s on 2048 rows, k=8 (plan/xffn/combine_rm are generic_op) | shrink: shrunk"
        ),
        "id": "04_1x1x32x8_f32_i-dram_24533f",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreW", "", "SUM", "FLOAT32", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 1,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["z-image-turbo"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 16, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [2, 3]},
            {"k": "lit", "v": True},
        ],
        "kwargs": {
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "compute_kernel_config": {"k": "lit", "v": None},
        },
        "outs": [],
        "notes": "manual GroupNorm (32 groups) in fp32 | shrink: shrunk",
        "id": "05_1x2x16x32_f32_i-dram_514283",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreW", "SUM", "FLOAT32", "fpu", "I:DRAM"], ["ReduceMultiCoreH", "SUM", "fpu"]],
        ],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 6,
            "sources": [
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:207",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:215",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:384",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:392",
            ],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 0},
            "keepdim": {"k": "lit", "v": True},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "decode tokens per device = 8; non-ring branch (FABRIC_1D: deepseek_moe_fast_redu"
            "ce_nc / deepseek_moe_reduce_scatter NOT used) | shrink: shrunk"
        ),
        "id": "06_2x1x8x32_bf16_i-l1_2bafff",
        "kernel_key": ["ReduceDeviceOperation", "Sum", [], [["FastReduceNC", "reduce_nc.cpp", 1, "BFLOAT16"]]],
        "covers": {
            "models": ["deepseek-v3-tg", "gpt-oss-120b", "qwen3.6-35b-a3b"],
            "merged_calls": 10,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:171",
                "models/demos/deepseek_v3/tt/decoder_block/moe_decoder_block_2d.py:256",
                "models/demos/deepseek_v3/tt/moe.py:506",
                "models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:229",
            ],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["qwen3-32b-galaxy"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk; bfp->MXFP8_E4M3",
        "id": "07_1x1x32x32_mxfp8_i-dram_c80f56",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["ReduceMultiCoreH", "", "SUM", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_model.py:_select_last_token_row"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 1}},
        "outs": [],
        "notes": " | shrink: shrunk; bfp->BFLOAT16 (MXFP8_E4M3 changes the kernel key on Quasar)",
        "id": "08_1x32x32_bf16_i-l1_d881a4",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["ReduceMultiCoreH", "", "SUM", "BFLOAT16", "fpu", "I:L1", "I:L1"]],
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 3,
            "sources": ["models/demos/gpt_oss/tt/experts/decode.py:166"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 1}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; KDA TP"
            "32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end"
            "_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops) | s"
            "hrink: shrunk"
        ),
        "id": "09_2x32x32_f32_i-dram_8da0c5",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["ReduceMultiCoreH", "", "SUM", "FLOAT32", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:kda_prefill_tp"],
        },
    },
    {
        "op": "ttnn.sum",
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
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "10_1x1x32x32_bf16_i-dram_15f4cc",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["ReduceMultiCoreW", "", "SUM", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "tt-transformers-common"],
            "merged_calls": 6,
            "sources": ["models/common/sampling/tt_log_probs.py:405"],
        },
    },
    {
        "op": "ttnn.sum",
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
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": (
            "bucket C=2048 (C_l=64 rows/chip, mode sp); GLM53_PREFILL_BUCKETS=2048,8192 from "
            "galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk; mean-s"
            "quare norm of the 4 streams | shrink: shrunk"
        ),
        "id": "11_1x1x32x32_f32_i-dram_6daec4",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["ReduceMultiCoreW", "", "SUM", "FLOAT32", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["glm53-flash"],
            "merged_calls": 2,
            "sources": ["models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mhc_coeffs"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "full reduction -> rank-0 scalar (shape inferred) | shrink: shrunk",
        "id": "12_32x64_f32_i-dram_f52ab7",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["ReduceMultiCoreW", "SUM", "FLOAT32", "fpu", "I:DRAM"], ["ReduceMultiCoreH", "SUM", "fpu"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:306"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "full reduction -> rank-0 scalar (shape inferred) | shrink: shrunk",
        "id": "13_32x32_f32_i-dram_ef2578",
        "kernel_key": ["ReduceDeviceOperation", "Sum", [], [["ReduceSingleCoreHw", "SUM", "FLOAT32", "I:DRAM"]]],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:306"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "full reduction -> rank-0 scalar (shape inferred) | shrink: shrunk",
        "id": "14_32x64_f32_i-dram_c76e7e",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [
                ["TilizeWithValPadding"],
                ["ReduceMultiCoreW", "SUM", "FLOAT32", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "SUM", "fpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:306"],
        },
    },
    {
        "op": "ttnn.sum",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "full reduction -> rank-0 scalar (shape inferred) | shrink: shrunk",
        "id": "15_32x32_f32_i-dram_b0167d",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Sum",
            [],
            [["TilizeWithValPadding"], ["ReduceSingleCoreHw", "SUM", "FLOAT32", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:306"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_sum(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
