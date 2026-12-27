# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.upsample`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/data_movement.md``),
merged from 102 statically extracted call(s) made by the tier-1 model tests of:
flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ltx-2.3, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.upsample"

CASES = [
    {
        "op": "ttnn.upsample",
        "models": ["wan-2.2-t2v", "wan-2.2-i2v"],
        "phase": "unit_vae/vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 384],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"scale_factor": {"k": "lit", "v": 2}},
        "outs": [],
        "notes": (
            "nearest 2x spatial upsample (RM, DRAM interleaved) | shrink: shapes reduced, key"
            "-preserving (outs dropped; recompute)"
        ),
        "id": "00_1x1x1x384_bf16_i-dram_261a7d",
        "kernel_key": ["ttnn.upsample", "UpsampleMultiCoreInterleaved", "ROW_MAJOR", "I"],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "ltx-2.3", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 93,
            "sources": [
                "models/tt_dit/models/audio_vae/mel_decoder_ltx.py:124",
                "models/tt_dit/models/vae/vae_sd35.py:171",
                "models/tt_dit/models/vae/vae_wan2_1.py:1066",
            ],
        },
    },
    {
        "op": "ttnn.upsample",
        "models": ["flux.2-dev"],
        "phase": "unit_vae/vae",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"scale_factor": {"k": "lit", "v": 2}},
        "outs": [],
        "notes": (
            "tensor.upsample: no layout change (shape == padded_shape) | shrink: shapes reduc"
            "ed, key-preserving (outs dropped; recompute)"
        ),
        "id": "01_1x1x32x128_bf16_i-dram_b89400",
        "kernel_key": ["ttnn.upsample", "UpsampleMultiCoreInterleaved", "TILE", "I"],
        "covers": {
            "models": ["flux.2-dev"],
            "merged_calls": 9,
            "sources": ["models/tt_dit/models/vae/vae.py:416 -> models/tt_dit/utils/tensor.py:847"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_upsample(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
