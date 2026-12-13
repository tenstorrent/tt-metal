# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.pad`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 189 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, dit-encoders, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-
oss-120b, ideogram-4, llama3.1-8b, llama3.1-8b-dp-galaxy, ltx-2.3, minimax-m3, qwen3.6-27b, qwen3.6-35b-a3b, tt-
transformers-common, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.pad"

CASES = [
    {
        "op": "ttnn.pad",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 18],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [[0, 14]]},
        ],
        "kwargs": {"value": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "00_1x18_u32_i-dram_49077a",
        "kernel_key": ["ttnn.pad", "FillPad(view)", "within_tile_padding"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "dit-encoders",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 31,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2437",
                "models/demos/gemma4/tt/dram_sharded.py:745",
                "models/demos/gemma4/tt/model.py:3465",
                "models/demos/gpt_oss/tt/model.py:847",
                "... +5 more",
            ],
        },
    },
    {
        "op": "ttnn.pad",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [[0, 62]]},
        ],
        "kwargs": {"value": {"k": "lit", "v": 0}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "01_1x2_u32_i-dram_ef82a7",
        "kernel_key": ["ttnn.pad", "FillPad>PadTileMulticore", "I"],
        "covers": {
            "models": ["deepseek-v3", "dit-encoders", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 15,
            "sources": [
                "models/demos/blackhole/qwen36/demo/text_demo.py",
                "models/demos/deepseek_v3/tests/unit/test_pad.py:51",
                "models/tt_dit/encoders/transformer.py:281",
                "models/tt_dit/encoders/transformer.py:282",
                "models/tt_dit/encoders/transformer.py:296",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.pad",
        "models": ["llama3.1-8b-dp-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [[0, 0], [0, 0], [0, 0], [0, 31]]},
        ],
        "kwargs": {"value": {"k": "lit", "v": 0}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "02_1x1x1x1_u32_i-dram_d27c32",
        "kernel_key": ["ttnn.pad", "PadRmReaderWriterMultiCoreDefault", "I", "I", ""],
        "covers": {
            "models": ["llama3.1-8b-dp-galaxy", "ltx-2.3", "tt-transformers-common", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 46,
            "sources": [
                "models/common/sampling/tt_sampling.py:1061",
                "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:55",
                "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:57",
                "models/tt_dit/models/vae/vae_ltx.py:1184",
                "models/tt_dit/models/vae/vae_wan2_1.py:222",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.pad",
        "models": ["minimax-m3"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [[1, 1], [0, 0]]},
        ],
        "kwargs": {"value": {"k": "lit", "v": 0.0}},
        "outs": [],
        "notes": (
            "2D embedding: sentinel zero rows on each vocab shard at load | shrink: shapes re"
            "duced, key-preserving (outs dropped; recompute)"
        ),
        "id": "03_1x32_bf16_i-dram_bdc80a",
        "kernel_key": ["ttnn.pad", "PadRmReaderWriterMultiCoreDefault", "I", "I", "PAD_ALIGN_DFB"],
        "covers": {
            "models": ["ltx-2.3", "minimax-m3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 65,
            "sources": [
                "models/demos/minimax_m3/tt/parallel_embedding.py:172",
                "models/tt_dit/layers/audio_ops.py:950",
                "models/tt_dit/models/vae/vae_wan2_1.py:1014",
                "models/tt_dit/models/vae/vae_wan2_1.py:433",
            ],
        },
    },
    {
        "op": "ttnn.pad",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": [[0, 1], [0, 0], [0, 0]]},
            {"k": "lit", "v": 0.0},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "04_1x32x32_bf16_i-dram_82e8d0",
        "kernel_key": ["ttnn.pad", "PadTileMulticore", "I"],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "dit-common",
                "dit-encoders",
                "glm53-flash",
                "ideogram-4",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
            ],
            "merged_calls": 32,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_src",
                "models/common/sampling/tt_sampling.py:1338",
                "models/demos/deepseek_v3/tests/unit/test_pad.py:51",
                "models/tt_dit/encoders/vision.py:286",
                "models/tt_dit/pipelines/ideogram4/pipeline_ideogram4.py:800",
                "... +5 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_pad(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
