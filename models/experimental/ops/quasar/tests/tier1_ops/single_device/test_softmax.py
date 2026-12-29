# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.softmax`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 52 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, gemma-4-26b-a4b, gpt-oss-120b, qwen3.6-35b-a3b, tt-
transformers-common, wan-2.2-i2v, wan-2.2-t2v, whisper, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.softmax"

CASES = [
    {
        "op": "ttnn.softmax",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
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
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "00_1x1x64x256_f32_i-dram_003bf7",
        "kernel_key": ["SoftmaxProgramFactoryAttentionOptimized", False, False, False, False, True, True, False],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 6,
            "sources": ["models/tt_dit/encoders/t5/model_t5.py:439"],
        },
    },
    {
        "op": "ttnn.softmax",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "01_1x1x1x128_bf16_i-dram_1507a5",
        "kernel_key": ["SoftmaxProgramFactoryAttentionOptimized", False, False, False, False, True, True, True],
        "covers": {
            "models": ["gemma-4-26b-a4b", "qwen3.6-35b-a3b", "whisper", "z-image-turbo"],
            "merged_calls": 15,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:393",
                "models/demos/blackhole/qwen36/tt/moe/router.py",
                "models/demos/gemma4/tt/router.py:210",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:530",
            ],
        },
    },
    {
        "op": "ttnn.softmax",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 4],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": 1},
            "numeric_stable": {"k": "lit", "v": True},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi3",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 4],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": (
            "compute config from ttnn.init_device_compute_kernel_config(arch, HiFi3, approx=F"
            "alse, fp32_dest_acc_en=True, packer_l1_acc=False)"
        ),
        "id": "02_1x4_bf16_i-l1_5acda9",
        "kernel_key": ["SoftmaxProgramFactoryAttentionOptimized", False, False, False, True, True, True, False],
        "covers": {
            "models": ["dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "gpt-oss-120b"],
            "merged_calls": 28,
            "sources": ["models/demos/gpt_oss/tt/topk.py:46", "models/tt_dit/encoders/clip/model_clip.py:493"],
        },
    },
    {
        "op": "ttnn.softmax",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 8, 8],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "03_1x1x8x8_bf16_i-dram_190f61",
        "kernel_key": ["SoftmaxProgramFactoryAttentionOptimized", False, False, False, True, True, True, True],
        "covers": {
            "models": ["tt-transformers-common", "whisper"],
            "merged_calls": 3,
            "sources": [
                "models/common/tests/test_validation_tools.py:194",
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:393",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_softmax(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
