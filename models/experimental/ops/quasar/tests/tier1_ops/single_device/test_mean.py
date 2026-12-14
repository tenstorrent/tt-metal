# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.mean`` (single device).

9 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/eltwise.md``),
merged from 41 statically extracted call(s) made by the tier-1 model tests of:
dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, ltx-2.3, tt-transformers-common, wan-2.2-i2v,
wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.mean"

CASES = [
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "00_1x1x8x64_bf16_i-dram_6a2289",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            ["clone+fill_implicit_tile_padding"],
            [
                ["FastReduceNC", "reduce_nc.cpp", 2, "BFLOAT16"],
                ["ReduceMultiCoreW", "AVG", "BFLOAT16", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "AVG", "fpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:471"],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": -1}, "keepdim": {"k": "lit", "v": True}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "01_1x1x8x32_bf16_i-dram_6dc5e2",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceMultiCoreW", "", "AVG", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": [
                "models/common/tests/test_validation_tools.py:102",
                "models/common/tests/test_validation_tools.py:114",
                "models/common/tests/test_validation_tools.py:77",
            ],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "02_1x2_bf16_i-dram_e2cdfc",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            ["clone+fill_implicit_tile_padding"],
            [["ReduceSingleCoreHw", "AVG", "BFLOAT16", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 5,
            "sources": ["models/common/metrics.py:471"],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["flux.1-schnell", "flux.1-dev", "wan-2.2-t2v"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [2, 2]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 32],
                "dtype": "FLOAT32",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dim": {"k": "lit", "v": -1},
            "keepdim": {"k": "lit", "v": True},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "03_1x32x32_f32_i-dram_cee371",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            [],
            [["ReduceMultiCoreW", "", "AVG", "FLOAT32", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": [
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 6,
            "sources": ["models/tt_dit/encoders/t5/model_t5.py:208"],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "04_32x64_bf16_i-dram_9a2e19",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            [],
            [["ReduceMultiCoreW", "AVG", "BFLOAT16", "fpu", "I:DRAM"], ["ReduceMultiCoreH", "AVG", "fpu"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:471"],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 2, 32, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 5}},
        "outs": [],
        "notes": " | shrink: shrunk",
        "id": "05_1x1x2x2x32x2_bf16_i-dram_58f5ae",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            [],
            [["ReduceMultiCoreW", "rm_dense", "AVG", "BFLOAT16", "fpu", "I:DRAM", "I:DRAM"]],
        ],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 17,
            "sources": [
                "models/tt_dit/models/audio_vae/mel_decoder_ltx.py:27",
                "models/tt_dit/models/vae/vae_ltx.py:1104",
            ],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "06_32x32_bf16_i-dram_22f4d8",
        "kernel_key": ["ReduceDeviceOperation", "Mean", [], [["ReduceSingleCoreHw", "AVG", "BFLOAT16", "I:DRAM"]]],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 1,
            "sources": ["models/common/metrics.py:471"],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [32, 64],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "07_32x64_bf16_i-dram_e91200",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            [],
            [
                ["TilizeWithValPadding"],
                ["ReduceMultiCoreW", "AVG", "BFLOAT16", "fpu", "I:DRAM"],
                ["ReduceMultiCoreH", "AVG", "fpu"],
            ],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 2,
            "sources": ["models/common/metrics.py:471"],
        },
    },
    {
        "op": "ttnn.mean",
        "models": ["tt-transformers-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 2],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {},
        "outs": [],
        "notes": (
            "full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item(" ") | shrink: shrunk"
        ),
        "id": "08_1x2_bf16_i-dram_b7a181",
        "kernel_key": [
            "ReduceDeviceOperation",
            "Mean",
            [],
            [["TilizeWithValPadding"], ["ReduceSingleCoreHw", "AVG", "BFLOAT16", "I:DRAM"]],
        ],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 6,
            "sources": ["models/common/metrics.py:471"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_mean(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
