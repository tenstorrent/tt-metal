# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.zeros`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 34 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, dit-encoders, minimax-h3, minimax-m3, wan-2.2-i2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.zeros"

CASES = [
    {
        "op": "ttnn.zeros",
        "models": ["minimax-h3"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [{"k": "lit", "v": [1, 1, 32, 32]}],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "ROW_MAJOR"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "source table (allocated once per size) | device=mesh_device restored (dropped by"
            " extraction) | shrink: shrunk"
        ),
        "id": "00_c396d1",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "BFLOAT16", "ROW_MAJOR", "I:DRAM"],
        "covers": {
            "models": ["minimax-h3", "wan-2.2-i2v"],
            "merged_calls": 7,
            "sources": [
                "models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py:456",
                "models/tt_dit/pipelines/wan/pipeline_wan_i2v.py:385",
            ],
        },
    },
    {
        "op": "ttnn.zeros",
        "models": ["deepseek-v3-tg"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "shape": {"k": "lit", "v": [1, 32, 32]},
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "ROW_MAJOR"},
            "device": {"k": "lit", "v": "MeshDevice[4, 8]"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "MoEGate.create_shared_state: preallocated gate routing buffers on 32 cores (num_"
            "cores_to_corerangeset(32, 7x10)) | shrink: shrunk"
        ),
        "id": "01_559bfa",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "BFLOAT16", "ROW_MAJOR", "I:L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:135"],
        },
    },
    {
        "op": "ttnn.zeros",
        "models": ["minimax-m3"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [{"k": "lit", "v": [1, 1, 32, 32]}],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "persistent high_bw gather buffer, allocated once per (key, shape, dtype) | devic"
            "e=mesh_device restored (dropped by extraction) | shrink: shrunk"
        ),
        "id": "02_ca1fe2",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "BFLOAT16", "TILE", "I:DRAM"],
        "covers": {
            "models": ["dit-encoders", "minimax-m3"],
            "merged_calls": 4,
            "sources": ["models/demos/minimax_m3/tt/ccl.py:173", "models/tt_dit/encoders/transformer.py:1369"],
        },
    },
    {
        "op": "ttnn.zeros",
        "models": ["deepseek-v3-tg"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "shape": {"k": "lit", "v": [1, 32, 32]},
            "dtype": {"k": "dtype", "v": "UINT16"},
            "layout": {"k": "layout", "v": "ROW_MAJOR"},
            "device": {"k": "lit", "v": "MeshDevice[4, 8]"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [],
        "notes": (
            "MoEGate.create_shared_state: preallocated gate routing buffers on 32 cores (num_"
            "cores_to_corerangeset(32, 7x10)) | shrink: shrunk"
        ),
        "id": "03_617fc5",
        "kernel_key": ["HOST_ONLY:full_impl(host build + upload)", "UINT16", "ROW_MAJOR", "I:L1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 1,
            "sources": ["models/demos/deepseek_v3/tt/moe_gate.py:147"],
        },
    },
    {
        "op": "ttnn.zeros",
        "models": ["minimax-m3"],
        "phase": "setup",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [{"k": "lit", "v": [1, 1, 32, 2048]}],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "layout": {"k": "layout", "v": "TILE"},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "device": {"k": "lit", "v": "mesh_device"},
        },
        "outs": [],
        "notes": (
            "persistent high_bw gather buffer, allocated once per (key, shape, dtype) | devic"
            "e=mesh_device restored (dropped by extraction) | shrink: shrunk"
        ),
        "id": "04_fc033b",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "BFLOAT16",
            "TILE",
            "I:DRAM",
            "full_impl_device_fill",
        ],
        "covers": {
            "models": ["dit-encoders", "minimax-m3"],
            "merged_calls": 21,
            "sources": ["models/demos/minimax_m3/tt/ccl.py:173", "models/tt_dit/encoders/transformer.py:1369"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_zeros(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
