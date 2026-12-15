# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.Tensor.__getitem__`` (single device).

8 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 967 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, gemma-4-12b,
gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b, ideogram-4, llama3.1-8b, llama3.1-8b-dp-galaxy, ltx-2.3, minimax-m3,
qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.Tensor.__getitem__"

CASES = [
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 1024],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": "[:, :1]"},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 1024],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": " | shrink: shapes unchanged (KEY_ERROR)",
        "id": "00_1x1x1x1x1024_bf16_i-dram_ca3fc5",
        "kernel_key": ["ttnn.Tensor.__getitem__", "KEY_ERROR", "TypeError"],
        "covers": {
            "models": ["dit-common", "ltx-2.3"],
            "merged_calls": 85,
            "sources": [
                "models/tt_dit/layers/conv3d.py:156",
                "models/tt_dit/models/audio_vae/mel_decoder_ltx.py:126",
                "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:48",
                "models/tt_dit/models/vae/vae_ltx.py:1117",
                "models/tt_dit/models/vae/vae_ltx.py:1208",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "slices", "v": [[None, None, None], [None, None, None]]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_2x32_bf16_i-dram_0ce623",
        "kernel_key": ["ttnn.Tensor.__getitem__", "NO_DEVICE_OP", "full_slice"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "minimax-m3",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 23,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:872",
                "models/demos/deepseek_v3/tt/moe_gate.py:408",
                "models/demos/deepseek_v3/tt/rope.py:298",
                "models/demos/deepseek_v3/tt/rope.py:299",
                "models/demos/gpt_oss/tests/unit/test_rope.py:59",
                "... +11 more",
            ],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["llama3.1-8b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [4],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "slices", "v": [[None, 2, None]]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "z[0:2] of _tt_slice_start_zeros_4 | shrink: shapes reduced, key-preserving (outs" " dropped; recompute)"
        ),
        "id": "02_4_i32_i-dram_77d253",
        "kernel_key": ["ttnn.Tensor.__getitem__", "SliceRm", "", "I", "I"],
        "covers": {
            "models": ["deepseek-v3-tg", "gpt-oss-120b", "llama3.1-8b", "wan-2.2-i2v", "wan-2.2-t2v", "whisper"],
            "merged_calls": 354,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:960",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:962",
                "models/demos/deepseek_v3/tt/moe_gate.py:355",
                "models/demos/deepseek_v3/tt/moe_gate.py:443",
                "models/demos/deepseek_v3/tt/moe_gate.py:444",
                "... +18 more",
            ],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["wan-2.2-i2v"],
        "phase": "vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 32]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 5, 5, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "slices",
                "v": [[None, None, None], [None, None, None], [1, None, 2], [1, None, 2], [None, None, None]],
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "03_1x1x5x5x32_bf16_i-dram_a25dbf",
        "kernel_key": ["ttnn.Tensor.__getitem__", "SliceRmStrideNd", "", "I", "I"],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 51,
            "sources": ["models/tt_dit/models/vae/vae_wan2_1.py:1075"],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [2, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "slices", "v": [[None, 1, None], [None, None, None], [None, None, None], [None, None, None]]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "unpack_rope: packed cos/sin -> cos / sin | shrink: shapes reduced, key-preservin"
            "g (outs dropped; recompute)"
        ),
        "id": "04_2x1x1x32_bf16_i-dram_8b28e9",
        "kernel_key": ["ttnn.Tensor.__getitem__", "SliceTile", "", "I", "I"],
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
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "whisper",
            ],
            "merged_calls": 320,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:147",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:148",
                "models/demos/blackhole/qwen36/tt/attention/rope_tp.py",
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "... +28 more",
            ],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["qwen3.6-27b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8192, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "slices", "v": [[None, None, None], [None, None, None], [None, None, None], [32, None, None]]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "05_1x1x8192x64_bf16_i-dram_110172",
        "kernel_key": ["ttnn.Tensor.__getitem__", "SliceTile(qsr_batched)", "", "I", "I"],
        "covers": {
            "models": [
                "dit-common",
                "dit-encoders",
                "flux.2-dev",
                "gpt-oss-120b",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
            ],
            "merged_calls": 117,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:147",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:148",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:872",
                "models/demos/blackhole/qwen36/tt/attention/rope_tp.py",
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "... +13 more",
            ],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 3088],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            {"k": "slices", "v": [[0, 1, 1], [0, 1, 1], [3080, 3088, 1]]},
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": "_project_qkvzab decode slice b",
        "id": "06_1x1x3088_bf16_i-l1_02325a",
        "kernel_key": [
            "ttnn.Tensor.__getitem__",
            (
                "[untilize_with_unpadding|UntilizeWithUnpaddingMultiCoreBlockInterleaved|I|I|bf16"
                "acc]>SliceRm>[tilize_with_val_padding|TilizeWithValPaddingMultiCoreDefault|I|I|b"
                "f16acc]"
            ),
            "",
        ],
        "covers": {
            "models": ["qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 8,
            "sources": ["models/demos/blackhole/qwen36/tt/gdn/tp.py"],
        },
    },
    {
        "op": "ttnn.Tensor.__getitem__",
        "models": ["dit-encoders"],
        "phase": "unit",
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
            {"k": "slices", "v": [[None, None, None], [None, None, None], [None, None, None], [16, None, None]]},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_1x1x32x32_bf16_i-dram_df5394",
        "kernel_key": [
            "ttnn.Tensor.__getitem__",
            (
                "[untilize|UntilizeMultiCore|I|I|bf16acc]>SliceRm>[tilize_with_val_padding|Tilize"
                "WithValPaddingMultiCoreDefault|I|I|bf16acc]"
            ),
            "",
        ],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 9,
            "sources": ["models/tt_dit/encoders/transformer.py:1449"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_tensor_getitem(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
