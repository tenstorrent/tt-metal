# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.layer_norm`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 67 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, glm53-flash, ideogram-4, minimax-m3,
qwen3.6-27b, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.layer_norm"

CASES = [
    {
        "op": "ttnn.layer_norm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [8, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-05},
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
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "LayerNorm row-major weight workaround",
        "id": "00_1x1x64x256_bf16_i-dram_8cb938",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "LN",
            False,
            "RM",
            None,
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/layers/normalization.py:166"],
        },
    },
    {
        "op": "ttnn.layer_norm",
        "models": ["whisper"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {"math_fidelity": "HiFi4"},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "01_1x1x1x256_bf16_i-dram_37051d",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "LN",
            False,
            "TILE",
            "TILE",
            False,
            False,
            False,
            False,
            False,
            None,
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 16,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:585",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:600",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:627",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:674",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:695",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.layer_norm",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 19, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 19, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "no epsilon/compute_kernel_config passed (defaults)",
        "id": "02_1x19x256_bf16_i-dram_618e05",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "LN",
            False,
            "TILE",
            "TILE",
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "glm53-flash",
                "minimax-m3",
                "qwen3.6-27b",
            ],
            "merged_calls": 35,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:DsaIndexer._kg_rm",
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/minimax_m3/tt/vision/layernorm.py:74",
                "models/tt_dit/encoders/clip/model_clip.py:148",
                "models/tt_dit/encoders/clip/model_clip.py:350",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.layer_norm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-05},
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
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "LayerNorm",
        "id": "03_1x1x64x256_bf16_i-dram_6a5944",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "LN",
            False,
            "TILE",
            None,
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/layers/normalization.py:166"],
        },
    },
    {
        "op": "ttnn.layer_norm",
        "models": ["glm53-flash"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"epsilon": {"k": "lit", "v": 1e-06}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_"
            "pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over co"
            "ls (axis 1); decode B=4 users per mesh row (padded to 32-row tile); indexer key "
            "norm (decode: indexer.py:712)"
        ),
        "id": "04_1x1x32x128_f32_i-dram_b16adb",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "LN",
            False,
            None,
            None,
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": ["glm53-flash", "ideogram-4", "qwen3.6-27b", "z-image-turbo"],
            "merged_calls": 7,
            "sources": [
                "models/demos/blackhole/qwen36/tt/vision/",
                "models/demos/glm53_flash/tt/indexer.py:474",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:395",
                "models/tt_dit/layers/normalization.py:165",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_layer_norm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
