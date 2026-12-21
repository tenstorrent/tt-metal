# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_fused_distributed_groupnorm`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 28 statically extracted call(s) made by the tier-1 model tests of:
dit-common, flux.2-dev.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_fused_distributed_groupnorm"

CASES = [
    {
        "op": "ttnn.experimental.dit_fused_distributed_groupnorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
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
            "num_groups": {"k": "lit", "v": 2},
            "epsilon": {"k": "lit", "v": 1e-05},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "input_mask": {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer"},
            "activation": {"k": "lit", "v": "silu"},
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
            "DistributedGroupNorm fused path (H sharded on cluster_axis); eps assumed torch d"
            "efault 1e-5 | shrink: mesh [1, 4] -> [1, 2], ring 4 -> 2 (ring size is a numeric"
            " CT arg) | QUASAR: not ported. It builds legacy DataMovementKernels, which Quasa"
            "r refuses, and its compute kernel welford_groupnorm.cpp has no Quasar fixes (ttn"
            "n.group_norm welford runs welford_groupnorm_metal2.cpp / welford_groupnorm_shard"
            "ed_v2.cpp). fp32_dest_acc_en=true is required (factory :188) | multi-device: sta"
            "ts all-gather over fabric (ring>1); needs persistent_output_buffer from create_s"
            "tats_buffer"
        ),
        "id": "00_1x1x64x32_bf16_i-dram_mesh1x2_bb6b70",
        "kernel_key": ["DitFusedDistributedGroupnormProgramFactory", True, True, True, True, True, True, False, "silu"],
        "covers": {
            "models": ["dit-common", "flux.2-dev"],
            "merged_calls": 25,
            "sources": [
                "models/tt_dit/layers/normalization.py:951",
                "models/tt_dit/models/vae/vae.py:826 -> models/tt_dit/layers/normalization.py:951",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_fused_distributed_groupnorm",
        "models": ["dit-common"],
        "phase": "unit",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2, "wraps": False},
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
            "num_groups": {"k": "lit", "v": 2},
            "epsilon": {"k": "lit", "v": 1e-05},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "input_mask": {
                "k": "t",
                "shape": [1, 2, 32, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer"},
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
            "DistributedGroupNorm fused path (H sharded on cluster_axis); eps assumed torch d"
            "efault 1e-5 | shrink: mesh [1, 4] -> [1, 2], ring 4 -> 2 (ring size is a numeric"
            " CT arg) | QUASAR: not ported. It builds legacy DataMovementKernels, which Quasa"
            "r refuses, and its compute kernel welford_groupnorm.cpp has no Quasar fixes (ttn"
            "n.group_norm welford runs welford_groupnorm_metal2.cpp / welford_groupnorm_shard"
            "ed_v2.cpp). fp32_dest_acc_en=true is required (factory :188) | multi-device: sta"
            "ts all-gather over fabric (ring>1); needs persistent_output_buffer from create_s"
            "tats_buffer"
        ),
        "id": "01_1x1x64x32_bf16_i-dram_mesh1x2_02aade",
        "kernel_key": ["DitFusedDistributedGroupnormProgramFactory", True, True, True, True, True, True, False, None],
        "covers": {
            "models": ["dit-common"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/layers/normalization.py:951"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_fused_distributed_groupnorm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
