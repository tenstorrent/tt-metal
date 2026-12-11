# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.arange`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 17 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-common, dit-encoders, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.arange"

CASES = [
    {
        "op": "ttnn.arange",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [{"k": "lit", "v": 0}, {"k": "lit", "v": 16}],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "FLOAT32"},
            "layout": {"k": "layout", "v": "TILE"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": " | device=mesh_device restored (dropped by extraction) | shrink: shrunk",
        "id": "00_7ec6c6",
        "kernel_key": ["HOST_ONLY:arange(host build + upload)", "FLOAT32", "TILE"],
        "covers": {
            "models": ["dit-common", "dit-encoders", "flux.2-dev"],
            "merged_calls": 12,
            "sources": ["models/tt_dit/blocks/rope.py", "models/tt_dit/blocks/rope.py:87"],
        },
    },
    {
        "op": "ttnn.arange",
        "models": ["deepseek-v3-tg"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "start": {"k": "lit", "v": 0},
            "end": {"k": "lit", "v": 64},
            "step": {"k": "lit", "v": 1},
            "dtype": {"k": "dtype", "v": "INT32"},
            "device": {"k": "lit", "v": "MeshDevice[4, 8]"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
            "layout": {"k": "layout", "v": "TILE"},
        },
        "outs": [],
        "notes": (
            "MoEGate.create_shared_state: preallocated gate routing buffers on 32 cores (num_"
            "cores_to_corerangeset(32, 7x10)) | shrink: shrunk"
        ),
        "id": "01_9cae7d",
        "kernel_key": ["HOST_ONLY:arange(host build + upload)", "INT32", "TILE"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:159"],
        },
    },
    {
        "op": "ttnn.arange",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [{"k": "lit", "v": "index % 32"}, {"k": "lit", "v": 64}, {"k": "lit", "v": 32}],
        "kwargs": {"dtype": {"k": "dtype", "v": "UINT32"}, "device": {"k": "lit", "v": "mesh_device"}},
        "outs": [],
        "notes": " | device=mesh_device restored (dropped by extraction) | shrink: shrunk",
        "id": "02_bdb7c9",
        "kernel_key": ["HOST_ONLY:arange(host build + upload)", "UINT32", "ROW_MAJOR"],
        "covers": {"models": ["dit-encoders"], "merged_calls": 4, "sources": ["models/tt_dit/utils/tensor.py:981"]},
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_arange(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
