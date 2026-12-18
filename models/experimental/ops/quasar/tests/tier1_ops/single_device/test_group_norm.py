# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.group_norm`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 38 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ltx-2.3.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.group_norm"

CASES = [
    {
        "op": "ttnn.group_norm",
        "models": ["ltx-2.3"],
        "phase": "unit_upsampler",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_groups": {"k": "lit", "v": 1},
            "num_out_blocks": {"k": "lit", "v": -1},
            "weight": {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-05},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_layout": {"k": "layout", "v": "TILE"},
            "core_grid": {"k": "lit", "v": [2, 1]},
            "inplace": {"k": "lit", "v": False},
            "use_welford": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "GroupNorm3D: grid from determine_expected_group_norm_dram_grid_size (nvc=8); no "
            "input_mask | QUASAR: group_norm use_welford TT_FATALs (groupnorm_device_operatio"
            "n.cpp:191)"
        ),
        "id": "00_1x1x64x32_bf16_i-dram_e5b16b",
        "kernel_key": ["GroupNormMcastProgramFactory", False, False, True, True, False, False, True, True, True],
        "covers": {"models": ["ltx-2.3"], "merged_calls": 2, "sources": ["models/tt_dit/layers/normalization.py:1067"]},
    },
    {
        "op": "ttnn.group_norm",
        "models": ["ltx-2.3"],
        "phase": "unit_upsampler",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 58, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "num_groups": {"k": "lit", "v": 1},
            "num_out_blocks": {"k": "lit", "v": -1},
            "weight": {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-05},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "output_layout": {"k": "layout", "v": "TILE"},
            "core_grid": {"k": "lit", "v": [2, 1]},
            "inplace": {"k": "lit", "v": False},
            "use_welford": {"k": "lit", "v": True},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 58, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("GroupNorm3D: grid from determine_expected_group_norm_dram_grid_size (nvc=8); no " "input_mask"),
        "id": "01_1x1x58x32_bf16_i-dram_7fe2eb",
        "kernel_key": ["GroupNormMcastProgramFactory", False, False, True, True, False, True, False, False, False],
        "covers": {"models": ["ltx-2.3"], "merged_calls": 2, "sources": ["models/tt_dit/layers/normalization.py:1067"]},
    },
    {
        "op": "ttnn.group_norm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "input_mask": {
                "k": "t",
                "shape": [1, 4, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "num_groups": {"k": "lit", "v": 4},
            "epsilon": {"k": "lit", "v": 1e-05},
            "core_grid": {"k": "lit", "v": [2, 1]},
            "inplace": {"k": "lit", "v": False},
            "num_out_blocks": {"k": "lit", "v": -1},
            "output_layout": {"k": "layout", "v": "TILE"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "GroupNorm mesh_axis=1; nvc=2",
        "id": "02_1x1x64x32_bf16_i-dram_0e76ba",
        "kernel_key": ["GroupNormMcastProgramFactory", False, False, True, True, True, False, False, False, False],
        "covers": {
            "models": ["dit-common", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "flux.2-dev"],
            "merged_calls": 34,
            "sources": ["models/tt_dit/layers/normalization.py:741"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_group_norm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
