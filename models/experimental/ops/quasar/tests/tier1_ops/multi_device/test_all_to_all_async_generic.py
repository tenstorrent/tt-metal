# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.all_to_all_async_generic`` (multi-device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 9 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.all_to_all_async_generic"

CASES = [
    {
        "op": "ttnn.experimental.all_to_all_async_generic",
        "models": ["gemma-4-26b-a4b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 128, 704],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "in_dim": {"k": "lit", "v": 3},
            "out_dim": {"k": "lit", "v": 2},
            "persistent_output_buffer": {"k": "lit", "v": None},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "topology": {"k": "lit", "v": "Linear"},
            "cluster_axis": {"k": "lit", "v": 1},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 2816],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: per-device shapes kept (coupled op); mesh kept (axis)",
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": 4, "wraps": True},
        "id": "00_1x1x128x704_bf16_i-dram_mesh1x4_b31597",
        "kernel_key": ["AllToAllAsyncGenericProgram", "bank_owned", "1D", "Linear", "line3+", "axis1"],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "glm53-flash"],
            "merged_calls": 7,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:_sparse_sdpa",
                "models/demos/gemma4/tt/ccl.py:918",
            ],
        },
    },
    {
        "op": "ttnn.experimental.all_to_all_async_generic",
        "models": ["deepseek-v3-tg"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 1, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 8, 16, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "in_dim": {"k": "lit", "v": 2},
            "out_dim": {"k": "lit", "v": 1},
            "cluster_axis": {"k": "lit", "v": 1},
            "topology": {"k": "lit", "v": "Linear"},
            "num_links": {"k": "lit", "v": 2},
            "memory_config": {
                "layout": "HEIGHT_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 576], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 128, 576],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 3, 0]], "shape": [32, 576], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "heads gathered / batch scattered across cols; num_links=4 config default | shrin"
            "k: mesh [4, 8]->[1, 4] ring 8->4; per-device shapes kept (coupled op) | shrink: "
            "core grids remapped into 8x4 (shard counts/shapes kept)"
        ),
        "id": "01_1x8x16x576_bf16_i-l1_mesh1x4_0a0e10",
        "kernel_key": ["AllToAllAsyncGenericProgram", "direction_owned", "1D", "Linear", "line3+", "axis1"],
        "covers": {
            "models": ["deepseek-v3-tg"],
            "merged_calls": 2,
            "sources": ["models/demos/deepseek_v3/tt/mla/mla1d.py:2511"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_all_to_all_async_generic(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
