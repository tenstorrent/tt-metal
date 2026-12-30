# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.dram_prefetcher`` (single device).

1 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 7 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.dram_prefetcher"

CASES = [
    {
        "op": "ttnn.dram_prefetcher",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "tlist",
                "v": [
                    {
                        "k": "t",
                        "shape": [1, 1, 64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {
                            "layout": "WIDTH_SHARDED",
                            "buffer": "DRAM",
                            "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 64], "orientation": "ROW_MAJOR"},
                        },
                    },
                    {
                        "k": "t",
                        "shape": [1, 1, 64, 64],
                        "dtype": "BFLOAT16",
                        "layout": "TILE",
                        "mem": {
                            "layout": "WIDTH_SHARDED",
                            "buffer": "DRAM",
                            "shard": {"grid": [[0, 0, 0, 0]], "shape": [64, 64], "orientation": "ROW_MAJOR"},
                        },
                    },
                    {
                        "k": "t",
                        "shape": [1, 2],
                        "dtype": "UINT32",
                        "layout": "ROW_MAJOR",
                        "mem": {
                            "layout": "HEIGHT_SHARDED",
                            "buffer": "L1",
                            "shard": {"grid": [[0, 0, 0, 0]], "shape": [1, 2], "orientation": "ROW_MAJOR"},
                        },
                    },
                ],
            }
        ],
        "kwargs": {"num_layers": {"k": "lit", "v": 1}, "global_cb": {"k": "lit", "v": "GlobalCircularBuffer"}},
        "outs": [],
        "notes": (
            "dram_prefetcher streams the per-layer ring-matmul weights into the global CB; WH"
            " global CB: 12 sender cores x 2 receivers (24-core ring), size 728*1088=792064 B"
            "; last tlist entry = tensor-address table (uint32, height-sharded on the sender "
            "cores; grid/shape approximate) | shrink: 1 DRAM bank (1 reader), weights [64,64]"
            " WIDTH_SHARDED DRAM, addrs [1,2] HEIGHT_SHARDED L1 on the sender core, 1 layer, "
            "1 receiver; see record['prefetch_setup'] (global CB / pipes + sub-devices) and m"
            "oe.md | dtype BFLOAT8_B -> BFLOAT16 (Quasar has no block-float; validate accepts"
            " BFLOAT16, not MX) | merge: leftover block-float -> BFLOAT16"
        ),
        "prefetch_setup": {
            "num_dram_banks": 1,
            "sender_cores": [[1, 0]],
            "receiver_cores_per_sender": [[[0, 0]]],
            "global_cb_size_bytes": 32768,
            "sub_devices": (
                "prefetcher=[sender], worker=[receivers]; set_sub_device_stall_group([worker]) af" "ter the call"
            ),
        },
        "quasar_status": (
            "global_cb path = DramPrefetcherProgramFactory (Gen1 KernelDescriptor) -> FATAL o"
            "n Quasar; the prefetcher_pipes path (DramPrefetcherPipeSpecFactory, Metal 2.0) i"
            "s the Quasar route"
        ),
        "id": "00_1x1x64x64_bf16_ws-dram_6702a8",
        "kernel_key": ["DramPrefetcherProgramFactory", "counted"],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 7,
            "sources": [
                "models/demos/llama3_70b_galaxy/tests/unit_tests/test_*.py",
                "models/demos/llama3_70b_galaxy/tt/llama_model.py:1004",
            ],
        },
    }
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dram_prefetcher(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
