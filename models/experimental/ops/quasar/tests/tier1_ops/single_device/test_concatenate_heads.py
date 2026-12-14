# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.transformer.concatenate_heads`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/sdpa.md``),
merged from 84 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ideogram-4, ltx-2.3, ltx-2.3-fast-i2v,
ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, wan-2.2-i2v, wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.transformer.concatenate_heads"

CASES = [
    {
        "op": "ttnn.transformer.concatenate_heads",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [
            {
                "k": "t",
                "shape": [1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "00_1x2x32x32_bf16_i-dram_f05a12",
        "kernel_key": ["NLPConcatHeadsProgramFactory", "inI", "outI"],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 83,
            "sources": [
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:314",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:544",
                "models/tt_dit/blocks/attention.py:336",
                "models/tt_dit/blocks/attention.py:338",
                "models/tt_dit/blocks/attention_opt.py:679",
                "... +11 more",
            ],
        },
    },
    {
        "op": "ttnn.transformer.concatenate_heads",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"runtime_rows": {"k": "lit", "v": True}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 256, 1792],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "01_1x2x32x128_bf16_i-dram_8638da",
        "kernel_key": ["NLPConcatHeadsRuntimeRowsProgramFactory"],
        "covers": {
            "models": ["minimax-h3"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:765"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_concatenate_heads(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
