# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.full`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 13 statically extracted call(s) made by the tier-1 model tests of:
flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, gpt-oss-120b, z-image-turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.full"

CASES = [
    {
        "op": "ttnn.full",
        "models": ["z-image-turbo"],
        "phase": "vae_setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "shape": {"k": "lit", "v": []},
            "fill_value": {"k": "lit", "v": 1.0},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "device": {"k": "lit", "v": "<mesh_device>"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": "0-d scalar constants (gn eps / 1/N / ones) | shrink: shrunk",
        "id": "00_ca1fe2",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "BFLOAT16", "TILE", "I:DRAM"],
        "covers": {
            "models": ["z-image-turbo"],
            "merged_calls": 1,
            "sources": ["models/demos/z_image_turbo/tt/vae/consteval.py:199"],
        },
    },
    {
        "op": "ttnn.full",
        "models": ["gpt-oss-120b"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [{"k": "lit", "v": [32, 32]}],
        "kwargs": {
            "fill_value": {"k": "lit", "v": "nan"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "device": {"k": "lit", "v": "MeshDevice[1, 4]"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": ("L1 poisoning loop: repeated until allocation fails (count unknown) | shrink: shr" "unk"),
        "id": "01_60e5e9",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "BFLOAT16", "TILE", "I:L1"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 4,
            "sources": ["models/demos/gpt_oss/tests/unit/test_ccl_manager.py:37"],
        },
    },
    {
        "op": "ttnn.full",
        "models": ["flux.1-schnell", "flux.1-dev", "flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "shape": {"k": "lit", "v": [1, 1]},
            "fill_value": {"k": "lit", "v": 0.5},
            "layout": {"k": "layout", "v": "TILE"},
            "dtype": {"k": "dtype", "v": "FLOAT32"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "timestep per step (fill_value=t, a python float timestep; 0.5 representative) | "
            "device=mesh_device restored (dropped by extraction) | shrink: shrunk"
        ),
        "id": "02_01bb3e",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "FLOAT32", "TILE", "I:DRAM"],
        "covers": {
            "models": ["flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "flux.2-dev", "z-image-turbo"],
            "merged_calls": 4,
            "sources": [
                "models/demos/z_image_turbo/tt/vae/consteval.py:181",
                "models/tt_dit/pipelines/flux1/pipeline_flux1.py:316",
            ],
        },
    },
    {
        "op": "ttnn.full",
        "models": ["gpt-oss-120b"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [{"k": "lit", "v": [32, 2048]}],
        "kwargs": {
            "fill_value": {"k": "lit", "v": "nan"},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "device": {"k": "lit", "v": "MeshDevice[1, 4]"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": ("L1 poisoning loop: repeated until allocation fails (count unknown) | shrink: shr" "unk"),
        "id": "03_8dff42",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "BFLOAT16",
            "TILE",
            "I:L1",
            "full_impl_device_fill",
        ],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 4,
            "sources": ["models/demos/gpt_oss/tests/unit/test_ccl_manager.py:37"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_full(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
