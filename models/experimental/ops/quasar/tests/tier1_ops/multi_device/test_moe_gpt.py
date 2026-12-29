# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.moe_gpt`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 1 statically extracted call(s) made by the tier-1 model tests of:
gpt-oss-120b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.moe_gpt"

CASES = [
    {
        "op": "ttnn.experimental.moe_gpt",
        "models": ["gpt-oss-120b"],
        "phase": "decode",
        "mesh": {"shape": [1, 2], "skus": ["wh_galaxy", "wh_galaxy_perf"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [128, 2880],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "expert_indices": {
                "k": "t",
                "shape": [1, 128, 4],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 4], "orientation": "ROW_MAJOR"},
                },
            },
            "expert_scores": {
                "k": "t",
                "shape": [1, 128, 4],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [128, 4], "orientation": "ROW_MAJOR"},
                },
            },
            "expert_mapping": {
                "k": "t",
                "shape": [2, 2],
                "dtype": "UINT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            },
            "w0_w1_tensor": {
                "k": "t",
                "shape": [12, 1, 1, 4, 2912, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 11, 0]], "shape": [11648, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "w2_tensor": {
                "k": "t",
                "shape": [12, 1, 1, 2, 2912, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 11, 0]], "shape": [5824, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [],
        "notes": (
            "fused W0/W1/SwiGLU/A2A-ring/W2/combine; 4 experts per device; packed weight shap"
            "es inferred from create_fused_moe_gpt_config (12 WH DRAM banks) | mesh normalize"
            "d from [4, 8] (axis 0) | shrink: experts_per_device 4 -> 1 (w0_w1/w2 dim 2, expe"
            "rt_mapping experts = num_devices) | shrink: mesh [8, 4] -> [1, 2] (expert_mappin"
            "g [2, 2]: one expert per device) | shrink: cannot fit 8x4 device -- needs one DR"
            "AM bank per weight slab (12 on WH) | shrink: cannot shrink -- weights are packed"
            " one slab per DRAM-bank matmul core (w0_w1 dim0 == #DRAM banks: 12 WH / 8 BH; va"
            "lidate moe_gpt_device_operation.cpp:28-48), shapes come from create_fused_moe_gp"
            "t_config, and the w0 CB is hard-coded Bfp4_b (program_factory.cpp:94): BFLOAT16 "
            "weights here are a placeholder | dtype BFLOAT4_B -> BFLOAT16 (Quasar has no bloc"
            "k-float; validate accepts BFLOAT16, not MX) | merge: leftover block-float -> BFL"
            "OAT16"
        ),
        "ccl": {"cluster_axis": 1, "topology": None, "num_links": None, "dim": None, "ring_size": 2},
        "quasar_status": (
            "UNPORTED: factory is Gen1 ProgramDescriptor/KernelDescriptor (also in the Quasar"
            " copy) -> TT_FATAL 'DataMovementKernel is not supported on Quasar' (tt_metal/imp"
            "l/kernels/kernel.hpp:671-673); Bfp4_b weight CB hard-coded (moe_gpt_program_fact"
            "ory.cpp:94) and one matmul core per DRAM bank (12 WH) -> unreachable on Quasar"
        ),
        "id": "00_128x2880_bf16_i-l1_mesh1x2_15a7e1",
        "kernel_key": ["MoEGPTMeshWorkloadFactory", "TILIZE_FUSED"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tt/experts_throughput/fused_decode.py:158"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_moe_gpt(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
