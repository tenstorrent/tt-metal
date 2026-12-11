# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.llama_rs_matmul`` (multi-device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 2 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.llama_rs_matmul"

CASES = [
    {
        "op": "ttnn.experimental.llama_rs_matmul",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 2, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 256],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0], [4, 0, 6, 0]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 256, 640],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [256, 320], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 2560],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {
                        "grid": [[1, 1, 3, 1], [1, 2, 3, 2], [1, 3, 2, 3]],
                        "shape": [32, 512],
                        "orientation": "ROW_MAJOR",
                    },
                },
            },
            {"k": "lit", "v": 3},
            {"k": "lit", "v": "global_semaphore"},
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
            {"k": "lit", "v": 4},
            {"k": "lit", "v": "worker SubDeviceId"},
        ],
        "kwargs": {
            "second_weight_tensor": {
                "k": "t",
                "shape": [1, 1, 256, 640],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "DRAM",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [256, 320], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config_rs": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[1, 0, 3, 0], [1, 1, 2, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                    "dst_full_sync_en": True,
                },
            },
            "dtype": {"k": "dtype", "v": "MXFP8_E4M3"},
            "program_config": {
                "k": "cfg",
                "kind": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [4, 1],
                    "in0_block_w": 1,
                    "out_subblock_h": 1,
                    "out_subblock_w": 5,
                    "per_core_M": 1,
                    "per_core_N": 5,
                    "fuse_batch": True,
                    "fused_activation": None,
                    "mcast_in0": False,
                    "gather_in0": True,
                    "hop_cores": [[7, 0, 7, 0]],
                    "num_global_cb_receivers": 2,
                    "untilize_out": False,
                },
            },
            "memory_config_mm": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 0, 0], [4, 0, 6, 0]], "shape": [32, 160], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "global_cb": {"k": "lit", "v": "prefetcher GlobalCircularBuffer"},
            "topology": {"k": "lit", "v": "Ring"},
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 640],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0], [4, 0, 6, 0]], "shape": [32, 160], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 640],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0], [4, 0, 6, 0]], "shape": [32, 160], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "t",
                "shape": [1, 1, 32, 160],
                "dtype": "MXFP8_E4M3",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[1, 0, 3, 0], [1, 1, 2, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            },
        ],
        "notes": (
            "fused FF1+FF3 prefetcher ring matmul + reduce-scatter(FF1) over 4 columns; w1/w3"
            " BFLOAT16 (bfp4_mlp: Llama-70B accuracy AND performance both true since model na"
            "me contains '70B'); WH global CB: 12 sender cores x 2 receivers (24-core ring), "
            "size 728*1088=792064 B (Qwen3-32B dims; derived from qwen_model_config.py) | shr"
            "ink: mesh [8, 4]->[1, 4] ring 4->4; bfp->MXFP8_E4M3 (MX acceptance of this op no"
            "t verified on device); per-device shapes kept (coupled op) | shrink: sharded wid"
            "ths cut to a few cores per device, grids remapped into 8x4 (_shape_llama_rs_matm"
            "ul)"
        ),
        "id": "00_1x1x32x256_mxfp8_ws-l1_mesh1x4_f1dbe5",
        "kernel_key": ["RSMatmulProgramFactory", "fused_second_weight", "DEVICE_ORDER:Ring", "n4", "axis1"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1107"],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_llama_rs_matmul(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
