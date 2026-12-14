# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.add_`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 28 statically extracted call(s) made by the tier-1 model tests of:
flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, resnet50, tt-
transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.add_"

CASES = [
    {
        "op": "ttnn.add_",
        "models": ["flux.1-schnell", "flux.1-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
        ],
        "kwargs": {},
        "outs": [],
        "notes": "output += text_emb (in-place __iadd__) | shrink: shrunk",
        "id": "00_1x1x1x32_bf16_i-dram_1de653",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "ADD",
            "TT",
            "NONE",
            "TILE",
            "FPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["I:DRAM", "I:DRAM", "I:DRAM"],
            "interleaved",
            [],
            [],
            [],
            [],
        ],
        "covers": {
            "models": [
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "tt-transformers-common",
            ],
            "merged_calls": 16,
            "sources": [
                "models/common/sampling/tt_sampling.py:617",
                "models/tt_dit/layers/embeddings.py:240",
                "models/tt_dit/layers/embeddings.py:247",
                "models/tt_dit/models/transformers/transformer_flux1.py:197",
                "models/tt_dit/pipelines/ltx/pipeline_ltx_distilled.py:557",
                "... +1 more",
            ],
        },
    },
    {
        "op": "ttnn.add_",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 48, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 48, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "BLOCK_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {"activations": {"k": "acts", "v": ["relu"]}},
        "outs": [],
        "notes": (
            "layer4_module1 residual in-place add + fused relu (UnaryWithParam RELU) | shrink"
            ": shrunk; bfp->BFLOAT16 (op does not accept MX on Quasar)"
        ),
        "id": "01_1x1x48x32_bf16_bs-l1_c5a47b",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "ADD",
            "TT",
            "NONE",
            "TILE",
            "FPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["S:BLOCK_SHARDED:L1:ROW_MAJOR", "S:BLOCK_SHARDED:L1:ROW_MAJOR", "S:BLOCK_SHARDED:L1:ROW_MAJOR"],
            "native_l1_shard",
            [],
            [],
            ["RELU"],
            [],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 6,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:329"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:383"),
            ],
        },
    },
    {
        "op": "ttnn.add_",
        "models": ["resnet50"],
        "phase": "vision",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "kwargs": {"activations": {"k": "acts", "v": ["relu"]}},
        "outs": [],
        "notes": (
            "layer2_module1 residual in-place add + fused relu (UnaryWithParam RELU) | shrink"
            ": shrunk; bfp->BFLOAT16 (op does not accept MX on Quasar)"
        ),
        "id": "02_1x1x32x32_bf16_hs-l1_4796d9",
        "kernel_key": [
            "BinaryNgDeviceOperation::ProgramFactory",
            "ADD",
            "TT",
            "NONE",
            "TILE",
            "FPU",
            ["BFLOAT16", "BFLOAT16", "BFLOAT16"],
            ["S:HEIGHT_SHARDED:L1:ROW_MAJOR", "S:HEIGHT_SHARDED:L1:ROW_MAJOR", "S:HEIGHT_SHARDED:L1:ROW_MAJOR"],
            "native_l1_shard",
            [],
            [],
            ["RELU"],
            [],
        ],
        "covers": {
            "models": ["resnet50"],
            "merged_calls": 6,
            "sources": [
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50.py:329"),
                ("models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resne" "t50_large.py:383"),
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_add_inplace(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
