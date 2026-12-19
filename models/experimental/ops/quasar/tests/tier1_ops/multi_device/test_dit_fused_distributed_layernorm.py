# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_fused_distributed_layernorm`` (multi-device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 135 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ltx-2.3, ltx-2.3-fast-i2v,
ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_fused_distributed_layernorm"

CASES = [
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["ltx-2.3", "ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-fast-i2v", "ltx-2.3-pro-i2v"],
        "phase": "unit/denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1, 64],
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "reciprocals": {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "dtype": {"k": "dtype", "v": "FLOAT32"},
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | mesh normalized from [4, 8] (axis 0) | shrink: mesh [8, 4] -> [1, 2], ring 4 "
            "-> 2 (ring size is a numeric CT arg) | multi-device: fused all-gather of stats ("
            "ring>1) needs fabric; not single-device"
        ),
        "id": "00_1x1x32x64_bf16_i-dram_mesh1x2_2136b2",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            False,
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
            "models": [
                "dit-common",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "wan-2.2-i2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 95,
            "sources": [
                "models/tt_dit/layers/normalization.py:458",
                "models/tt_dit/layers/normalization.py:463 (audio_norm_out)",
                "models/tt_dit/layers/normalization.py:463 (norm1/norm2)",
                "models/tt_dit/layers/normalization.py:463 (norm1/norm2/context)",
                "models/tt_dit/layers/normalization.py:463 (norm1/norm3)",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["flux.2-dev"],
        "phase": "denoise",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Linear"},
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {
                "k": "t",
                "shape": [1, 1, 3072],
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
            "num_preferred_links": {"k": "lit", "v": 2},
            "reciprocals": {
                "k": "t",
                "shape": [1, 1, 1, 3072],
                "dtype": "FLOAT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer (create_stats_buffer)"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 3072],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            " | shrink: mesh [2, 2] -> [1, 2], ring 2 -> 2 (ring size is a numeric CT arg) | "
            "multi-device: fused all-gather of stats (ring>1) needs fabric; not single-device"
        ),
        "id": "01_1x1x64x3072_bf16_i-dram_mesh1x2_741079",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            False,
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
            "models": ["flux.2-dev", "wan-2.2-t2v"],
            "merged_calls": 6,
            "sources": [
                "models/tt_dit/layers/normalization.py:463 (norm1/norm2)",
                "models/tt_dit/layers/normalization.py:463 (norm1/norm3)",
                "models/tt_dit/layers/normalization.py:463 (norm2, elementwise affine)",
                "models/tt_dit/layers/normalization.py:463 (norm_out)",
                "models/tt_dit/layers/normalization.py:463 (single norm)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_layernorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 1},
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
        "notes": (
            "DistributedLayerNorm none affine; dynamic weight shape assumed [1,1,D/tp] | shri"
            "nk: mesh [1, 4] -> [1, 2], ring 4 -> 2 (ring size is a numeric CT arg) | multi-d"
            "evice: fused all-gather of stats (ring>1) needs fabric; not single-device"
        ),
        "id": "02_1x1x64x64_bf16_i-dram_mesh1x2_d04f8a",
        "kernel_key": [
            "DitFusedDistributedRmsnormMeshWorkloadFactory",
            "LN",
            False,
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
            "models": ["dit-common", "flux-multihost-tests", "flux.1-dev", "flux.1-schnell", "ltx-2.3-fast-i2v"],
            "merged_calls": 34,
            "sources": [
                "models/tt_dit/layers/normalization.py:458",
                "models/tt_dit/layers/normalization.py:463 (norm_out)",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_fused_distributed_layernorm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
