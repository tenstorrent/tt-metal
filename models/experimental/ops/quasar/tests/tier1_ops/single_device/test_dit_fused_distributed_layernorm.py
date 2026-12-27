# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_fused_distributed_layernorm`` (single device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 90 statically extracted call(s) made by the tier-1 model tests of:
dit-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_fused_distributed_layernorm"

CASES = [
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-05},
            "weight": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 1},
            "reciprocals": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "DistributedLayerNorm static affine; dynamic weight shape assumed [1,1,D/tp]",
        "id": "00_1x1x64x64_bf16_i-dram_30f3d6",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            True,
            False,
            False,
            False,
            "bcast",
            "bcast",
            False,
            False,
            True,
            False,
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 12,
            "sources": ["models/tt_dit/layers/normalization.py:458"],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-05},
            "weight": {
                "k": "t",
                "shape": [1, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "num_preferred_links": {"k": "lit", "v": 1},
            "reciprocals": {
                "k": "t",
                "shape": [1, 1, 1, 2048],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "DistributedLayerNorm static affine; dynamic weight shape assumed [1,1,D/tp]",
        "id": "01_1x1x64x2048_bf16_i-dram_d7c13b",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            True,
            False,
            False,
            False,
            "bcast",
            "bcast",
            False,
            False,
            True,
            True,
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 48,
            "sources": ["models/tt_dit/layers/normalization.py:458"],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-05},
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
            "num_preferred_links": {"k": "lit", "v": 1},
            "reciprocals": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "DistributedLayerNorm none affine; dynamic weight shape assumed [1,1,D/tp]",
        "id": "02_1x1x64x64_bf16_i-dram_84255b",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            True,
            False,
            False,
            False,
            None,
            None,
            False,
            False,
            True,
            False,
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 6,
            "sources": ["models/tt_dit/layers/normalization.py:458"],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 0},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-05},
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
            "num_preferred_links": {"k": "lit", "v": 1},
            "reciprocals": {
                "k": "t",
                "shape": [1, 1, 1, 2048],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 2048],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "DistributedLayerNorm none affine; dynamic weight shape assumed [1,1,D/tp]",
        "id": "03_1x1x64x2048_bf16_i-dram_eb6ed9",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            True,
            False,
            False,
            False,
            None,
            None,
            False,
            False,
            True,
            True,
        ],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 24,
            "sources": ["models/tt_dit/layers/normalization.py:458"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_fused_distributed_layernorm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
