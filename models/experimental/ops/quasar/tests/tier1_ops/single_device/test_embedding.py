# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.embedding`` (single device).

9 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 292 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev,
gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, ideogram-4, kimi-k3.1, llama3.1-8b,
llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v,
ltx-2.3-pro-t2v, minimax-h3, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common,
wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.embedding"

CASES = [
    {
        "op": "ttnn.embedding",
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
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "layout": {"k": "layout", "v": "TILE"},
        },
        "outs": [],
        "notes": (
            "Embedding2D: weight [vocab, 7168/32] per device (rows x cols sharded hidden); se"
            "q%32==0 so no pad | shrink: shapes reduced, key-preserving (outs dropped; recomp"
            "ute)"
        ),
        "id": "00_1x1x32_u32_i-dram_30abb2",
        "kernel_key": ["ttnn.embedding", "EmbeddingsFused", "GENERIC", "UINT32", "I"],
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
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "gpt-oss-120b",
                "ideogram-4",
                "kimi-k3.1",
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
                "tt-transformers-common",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "whisper",
                "z-image-turbo",
            ],
            "merged_calls": 165,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._ring_to",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:embed",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:947",
                "models/demos/common/prefill/media/splice.py:153",
                "... +25 more",
            ],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["llama3.1-8b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 1024, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "layout": {"k": "layout", "v": "TILE"},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "RotarySetup.get_rot_mats rot_idxs padded to 32 | fix: prefetcher HEIGHT shard sp"
            "ec (TILE_SIZE, head_dim) restored (rope.py:985); grid = the cores holding the 32"
            " rows (model: batch_size_per_device_group prefetcher worker cores)"
        ),
        "id": "01_1x32_u32_i-dram_20303b",
        "kernel_key": ["ttnn.embedding", "EmbeddingsFused(OUT_SELF_LOOP)", "GENERIC", "UINT32", "HS-L1"],
        "covers": {
            "models": ["llama3.1-8b"],
            "merged_calls": 1,
            "sources": ["models/ttt_compat/tt/rope.py:1001", "models/ttt_compat/tt/rope.py:998"],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "hand-authored: 32 uint32 indices into 64x256 RM table, TILE out width-sharded [3"
            "2,128] on 2 cores (fused OUT_SELF_LOOP path) || original: token embedding straig"
            "ht into DECODE_RESIDUAL_MEMCFG; weight column-split (dim/4) | fix: out shape [1,"
            "32,256] (embedding.cpp reshapes to [batch, seq, hidden])"
        ),
        "id": "02_1x1x1x32_u32_i-dram_87c801",
        "kernel_key": ["ttnn.embedding", "EmbeddingsFused(OUT_SELF_LOOP)", "GENERIC", "UINT32", "WS-L1"],
        "covers": {
            "models": ["llama3.1-8b", "llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 5,
            "sources": [
                "models/demos/llama3_70b_galaxy/tt/llama_embedding.py:40",
                "models/ttt_compat/tt/embedding.py:70",
            ],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "ccl": None,
        "args": [
            {
                "k": "t",
                "shape": [2, 8],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {
            "layout": {"k": "layout", "v": "ROW_MAJOR"},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [8, 128], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [2, 8, 128],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [8, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "hand-authored: 2x8 position indices into 64-row cos/sin RM table, RM out height-"
            "sharded [8,128] on 2 cores || original: cos and sin lookup (x2); cos/sin table r"
            "ows = max_seq_len of the run (256..4096; approximate)"
        ),
        "id": "03_2x8_u32_i-dram_fe94fa",
        "kernel_key": ["ttnn.embedding", "EmbeddingsRM", "GENERIC", "UINT32", "HS-L1"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 3,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_rope.py:get_rm_rot_mats"],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"layout": {"k": "layout", "v": "ROW_MAJOR"}},
        "outs": [],
        "notes": (
            "prepared-modulation row lookup | shrink: shapes reduced, key-preserving (outs dr" "opped; recompute)"
        ),
        "id": "04_1x1_u32_i-dram_04831b",
        "kernel_key": ["ttnn.embedding", "EmbeddingsRM", "GENERIC", "UINT32", "I"],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "minimax-h3", "z-image-turbo"],
            "merged_calls": 14,
            "sources": [
                "models/demos/gemma4/tt/model.py:1828",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:685",
                "models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py:291",
            ],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"layout": {"k": "layout", "v": "TILE"}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "05_1x1_u32_i-dram_d886f5",
        "kernel_key": ["ttnn.embedding", "EmbeddingsRM>to_layout_TILE", "GENERIC", "UINT32", "I"],
        "covers": {
            "models": [
                "dit-encoders",
                "gpt-oss-120b",
                "llama3.1-8b",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "whisper",
            ],
            "merged_calls": 29,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:947",
                "models/demos/audio/whisper/tt/whisper_generator.py:498",
                "models/demos/audio/whisper/tt/whisper_generator.py:506",
                "models/demos/common/prefill/media/splice.py:194",
                "models/demos/gpt_oss/tt/model.py:812",
                "... +9 more",
            ],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"layout": {"k": "layout", "v": "TILE"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "06_1x32_u32_i-dram_f7380b",
        "kernel_key": ["ttnn.embedding", "EmbeddingsTilizedIndices", "GENERIC", "UINT32", "I"],
        "covers": {
            "models": ["dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 37,
            "sources": [
                "models/tt_dit/encoders/clip/model_clip.py:586",
                "models/tt_dit/encoders/clip/model_clip.py:590",
                "models/tt_dit/layers/embeddings.py:646",
            ],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"layout": {"k": "layout", "v": "TILE"}},
        "outs": [],
        "notes": " | shrink: shapes reduced, key-preserving (outs dropped; recompute)",
        "id": "07_1x32_u32_i-dram_4acad3",
        "kernel_key": ["ttnn.embedding", "untilize_weight>EmbeddingsFused", "GENERIC", "UINT32", "I"],
        "covers": {
            "models": ["deepseek-v3-tg", "dit-encoders", "minimax-h3", "tt-transformers-common"],
            "merged_calls": 32,
            "sources": [
                "models/demos/deepseek_v3/tt/rope.py:288",
                "models/demos/deepseek_v3/tt/rope.py:289",
                "models/tt_dit/encoders/qwen25vl/vision_qwen25vl.py:473",
                "models/tt_dit/encoders/transformer.py:311",
                "models/tt_dit/encoders/transformer.py:327",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.embedding",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [64, 3],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {"layout": {"k": "layout", "v": "TILE"}},
        "outs": [],
        "notes": (
            "one-hot selector from identity table | shrink: shapes reduced, key-preserving (o" "uts dropped; recompute)"
        ),
        "id": "08_1x32_u32_i-dram_42e67b",
        "kernel_key": ["ttnn.embedding", "untilize_weight>EmbeddingsRM>to_layout_TILE", "GENERIC", "UINT32", "I"],
        "covers": {
            "models": ["deepseek-v3-tg", "dit-encoders", "minimax-h3"],
            "merged_calls": 6,
            "sources": [
                "models/demos/deepseek_v3/tt/rope.py:288",
                "models/demos/deepseek_v3/tt/rope.py:289",
                "models/tt_dit/encoders/qwen25vl/vision_qwen25vl.py:473",
                "models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py:353",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_embedding(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
