# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.reshape`` (single device).

9 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 1903 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev,
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, ideogram-4, kimi-k2.7-rmsnorm, llama3.1-8b,
llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v,
ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, resnet50, tt-transformers-
common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.reshape"

CASES = [
    {
        "op": "ttnn.reshape",
        "models": ["gemma-4-31b", "gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "demo token [[tok]] uint32",
        "id": "00_1x1_u32_i-dram_fce0fc",
        "kernel_key": ["ttnn.reshape", "NO_DEVICE_OP", "same_shape"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "resnet50",
                "tt-transformers-common",
                "z-image-turbo",
            ],
            "merged_calls": 188,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:kda_prefill_tp",
                "models/demos/blackhole/qwen36/tt/attention/rope_tp.py",
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/deepseek_v3/tt/moe.py:477",
                "models/demos/gemma4/tt/attention/operations.py:188",
                "... +53 more",
            ],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "01_1_u32_i-dram_3869d2",
        "kernel_key": ["ttnn.reshape", "NO_DEVICE_OP", "view"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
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
                "resnet50",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 1435,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_src",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_to",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_beta_logits",
                "... +205 more",
            ],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["deepseek-v3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 8],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 4, 4]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "replicated (ReplicateTensorToMesh) -> per-device shape = full shape | shrink: sh"
            "apes reduced, key-preserving (outs dropped; recompute)"
        ),
        "id": "02_1x1x2x8_bf16_i-dram_09e420",
        "kernel_key": ["ttnn.reshape", "ReshapeViewRM", "src16", "", "1kernel"],
        "covers": {
            "models": ["deepseek-v3", "ltx-2.3", "z-image-turbo"],
            "merged_calls": 4,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_reshape.py:49",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:693",
                "models/tt_dit/models/vae/vae_ltx.py:985",
            ],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["z-image-turbo"],
        "phase": "dit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 1, 2, 8],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 16]},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "03_1x1x1x1x1x2x8_bf16_i-dram_8dafa7",
        "kernel_key": ["ttnn.reshape", "ReshapeViewRM", "src16", "", "2kernels"],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 1,
            "sources": ["models/demos/z_image_turbo/tt/dit/model_ttnn.py:436"],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["gpt-oss-120b"],
        "phase": "decode/sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 3, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 32, 3]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "LogProbsCalculator (top-K path, use_topk_logprobs), tp_axis=1, D=8; only on 8/32"
            "-device meshes | LogProbsCalculator (old single-token path), tp_axis=1, D=8; onl"
            "y on 8/32-device meshes | LogProbsCalculator (top-K path, use_topk_logprobs), tp"
            "_axis=1, D=8; only on 8/32-device meshes | shrink: shapes reduced, key-preservin"
            "g (outs dropped; recompute)"
        ),
        "id": "04_1x1x3x32_bf16_i-dram_60e8fd",
        "kernel_key": ["ttnn.reshape", "ReshapeViewRM", "src16", "src64", "1kernel"],
        "covers": {
            "models": [
                "flux.2-dev",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "ltx-2.3",
                "tt-transformers-common",
                "z-image-turbo",
            ],
            "merged_calls": 26,
            "sources": [
                "models/common/sampling/tt_log_probs.py:397",
                "models/common/sampling/tt_log_probs.py:463",
                "models/common/sampling/tt_log_probs.py:603",
                "models/common/sampling/tt_log_probs.py:609",
                "models/common/sampling/tt_penalties.py:350",
                "... +6 more",
            ],
        },
    },
    {
        "models": ["kimi-k2.7-rmsnorm"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "op": "ttnn.reshape",
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 1, 64]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "gamma [E] -> [1,1,E/32,32] RM bf16 DRAM, ShardTensor2dMesh dims (None,2) over cl"
            "uster_axis=1 (4) -> per-device [1,1,E/128,32]; reshaped to a tiled affine row fo"
            "r the fused op | shrink: shapes reduced, key-preserving (outs dropped; recompute"
            ")"
        ),
        "id": "05_1x1x2x32_bf16_i-dram_d1d4c5",
        "kernel_key": ["ttnn.reshape", "ReshapeViewRM", "src16", "src64", "2kernels"],
        "covers": {
            "models": [
                "deepseek-v3",
                "dit-encoders",
                "glm53-flash",
                "kimi-k2.7-rmsnorm",
                "ltx-2.3",
                "minimax-h3",
                "minimax-m3",
                "qwen3.6-27b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 68,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._pooled",
                "models/common/sampling/tt_sampling.py:592",
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/deepseek_v3/tests/unit/test_reshape.py:49",
                "models/demos/deepseek_v3_d_p/tt/tt_distributed_rms_norm.py:246",
                "... +9 more",
            ],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [3],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [3, 1]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "06_3_u32_i-dram_2b0ae4",
        "kernel_key": ["ttnn.reshape", "ReshapeViewRM", "src_unal", "", "1kernel"],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 2,
            "sources": ["models/tt_dit/encoders/transformer.py:365", "models/tt_dit/utils/tensor.py:982"],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["gpt-oss-120b"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 1],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 1, 32]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("LogProbsCalculator (old single-token path), tp_axis=1, D=8; only on 8/32-device " "meshes"),
        "id": "07_1x1x32x1_bf16_i-dram_aa10cc",
        "kernel_key": ["ttnn.reshape", "ReshapeViewRM", "src_unal", "", "2kernels"],
        "covers": {
            "models": ["gpt-oss-120b", "llama3.1-8b", "llama3.1-8b-dp-galaxy", "ltx-2.3", "tt-transformers-common"],
            "merged_calls": 34,
            "sources": [
                "models/common/sampling/tt_log_probs.py:391",
                "models/common/sampling/tt_log_probs.py:421",
                "models/common/sampling/tt_log_probs.py:472",
                "models/tt_dit/models/vae/vae_ltx.py:1094",
                "models/tt_dit/models/vae/vae_ltx.py:1101",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.reshape",
        "models": ["z-image-turbo"],
        "phase": "vae_setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [1, 1, 1, 1]},
        ],
        "kwargs": {"memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "08__f32_i-dram_b8858a",
        "kernel_key": ["ttnn.reshape", "ReshapeViewTiled", "I", "I"],
        "covers": {
            "models": [
                "deepseek-v3",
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
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 145,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:EpMoe._call_rows",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_conv_history",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:kda_prefill_tp",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:436",
                "models/demos/blackhole/qwen36/demo/text_demo.py",
                "... +43 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_reshape(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
