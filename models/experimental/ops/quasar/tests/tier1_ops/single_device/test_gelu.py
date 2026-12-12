# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.gelu`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 28 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b,
minimax-m3, whisper.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.gelu"

CASES = [
    {
        "op": "ttnn.gelu",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
        "kwargs": {"variant": {"k": "lit", "v": "Accurate"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x1x1x32_bf16_i-dram_3760ef",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["GELU", 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["dit-encoders", "gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "minimax-m3", "whisper"],
            "merged_calls": 20,
            "sources": [
                "models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:923",
                "models/demos/gemma4/tt/experts/operations.py:16",
                "models/demos/gemma4/tt/shared_mlp.py:373",
                "models/demos/minimax_m3/tt/vision/mlp.py:31",
                "models/tt_dit/encoders/qwen25vl/vision_qwen25vl.py:331",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.gelu",
        "models": ["minimax-m3"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "fast_and_approximate_mode": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": "exact erf GELU as a separate op (fuse_gelu off) | shrink: shrunk",
        "id": "01_1x1x32x32_bf16_i-l1_1ff827",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["GELU", 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:L1",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 2,
            "sources": ["models/demos/minimax_m3/tt/vision/mlp.py:31"],
        },
    },
    {
        "op": "ttnn.gelu",
        "models": ["minimax-m3"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 48, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "BLOCK_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {"fast_and_approximate_mode": {"k": "lit", "v": False}, "memory_config": {"k": "lit", "v": None}},
        "outs": [],
        "notes": "exact erf GELU as a separate op (fuse_gelu off) | shrink: shrunk",
        "id": "02_1x1x48x32_bf16_bs-l1_4ff0fb",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["GELU", 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "S:BLOCK_SHARDED:L1:ROW_MAJOR",
            "S:BLOCK_SHARDED:L1:ROW_MAJOR",
            "native_l1_shard",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["minimax-m3"],
            "merged_calls": 1,
            "sources": ["models/demos/minimax_m3/tt/vision/mlp.py:31"],
        },
    },
    {
        "op": "ttnn.gelu",
        "models": ["whisper"],
        "phase": "encoder_frontend",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 56, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": "shard spec from conv1d output (auto) | shrink: shrunk",
        "id": "03_1x1x56x32_bf16_hs-l1_014307",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["GELU", 0.0]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "S:HEIGHT_SHARDED:L1:ROW_MAJOR",
            "S:HEIGHT_SHARDED:L1:ROW_MAJOR",
            "native_l1_shard",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["whisper"],
            "merged_calls": 1,
            "sources": ["models/demos/audio/whisper/tt/ttnn_optimized_functional_whisper.py:894"],
        },
    },
    {
        "op": "ttnn.gelu",
        "models": ["flux-multihost-tests", "flux.1-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"output_tensor": {"k": "lit", "v": "in-place"}, "variant": {"k": "lit", "v": "GeluVariant.Tanh"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "04_1x32x32_bf16_i-dram_03525a",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["GELU_TANH"]],
            "BFLOAT16",
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/models/transformers/transformer_flux1.py:175"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_gelu(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
