# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.fill`` (single device).

5 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 52 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.fill"

CASES = [
    {
        "op": "ttnn.fill",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [5],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 2},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "00_5_bf16_i-dram_a454a9",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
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
            "models": ["dit-common", "dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 19,
            "sources": [
                "models/tt_dit/utils/tensor.py",
                (
                    "models/tt_dit/utils/tensor.py:904 (tensor.full via models/tt_dit/encoders/clip/m"
                    "odel_clip.py:596)"
                ),
                (
                    "models/tt_dit/utils/tensor.py:904 (tensor.full via models/tt_dit/encoders/qwen3v"
                    "l/model_qwen3vl.py:1071)"
                ),
            ],
        },
    },
    {
        "op": "ttnn.fill",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [50],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {"output_tensor": {"k": "lit", "v": "in-place"}},
        "outs": [],
        "notes": "tt_dit tensor.full = allocate_tensor_on_device + ttnn.fill | shrink: shrunk",
        "id": "01_50_f32_i-dram_809324",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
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
            "models": ["dit-encoders", "flux.2-dev"],
            "merged_calls": 19,
            "sources": [
                "models/tt_dit/utils/tensor.py:904 (tensor.full via models/tt_dit/encoders/transf" "ormer.py:1466)"
            ],
        },
    },
    {
        "op": "ttnn.fill",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1],
                "dtype": "INT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {"output_tensor": {"k": "lit", "v": "in-place"}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "02_1_i32_i-dram_de8a85",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "INT32",
            "INT32",
            "ROW_MAJOR",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["dit-encoders"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/encoders/transformer.py:1408"],
        },
    },
    {
        "op": "ttnn.fill",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [8],
                "dtype": "INT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "03_8_i32_i-dram_7997a5",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "INT32",
            "INT32",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {"models": ["dit-common"], "merged_calls": 2, "sources": ["models/tt_dit/utils/tensor.py"]},
    },
    {
        "op": "ttnn.fill",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [19],
                "dtype": "UINT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {"output_tensor": {"k": "lit", "v": "in-place"}},
        "outs": [],
        "notes": "tt_dit tensor.full = allocate_tensor_on_device + ttnn.fill | shrink: shrunk",
        "id": "04_19_u32_i-dram_6e29e3",
        "kernel_key": [
            "UnaryDeviceOperation::ProgramFactory",
            [["FILL"]],
            "UINT32",
            "UINT32",
            "TILE",
            "I:DRAM",
            "I:DRAM",
            "",
            "",
            "eltwise_sfpu (generic chain)",
            [],
        ],
        "covers": {
            "models": ["dit-common", "dit-encoders", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell"],
            "merged_calls": 8,
            "sources": [
                "models/tt_dit/utils/tensor.py",
                (
                    "models/tt_dit/utils/tensor.py:904 (tensor.full via models/tt_dit/encoders/clip/m"
                    "odel_clip.py:588)"
                ),
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_fill(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
