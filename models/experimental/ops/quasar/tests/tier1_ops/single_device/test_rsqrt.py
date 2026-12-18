# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.rsqrt`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 9 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, glm53-flash, wan-2.2-i2v, wan-2.2-t2v, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.rsqrt"

CASES = [
    {
        "op": "ttnn.rsqrt",
        "models": ["z-image-turbo"],
        "phase": "vae",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2, 1, 1],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "fast_and_approximate_mode": {"k": "lit", "v": False},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_1x2x1x1_f32_i-dram_fd7fdb",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["RSQRT", 0.0]],
            "FLOAT32",
            "FLOAT32",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "glm53-flash",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
                "z-image-turbo",
            ],
            "merged_calls": 9,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mhc_coeffs",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:221",
                "models/demos/z_image_turbo/tt/vae/model_ttnn.py:398",
                "models/tt_dit/encoders/t5/model_t5.py:209",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rsqrt(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
