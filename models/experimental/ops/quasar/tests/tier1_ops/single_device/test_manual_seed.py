# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.manual_seed`` (single device).

2 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/moe.md``),
merged from 14 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3-tg, gpt-oss-120b, llama3.1-8b, llama3.1-8b-dp-galaxy, llama3.3-70b-galaxy, qwen3-32b-galaxy, tt-
transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.manual_seed"

CASES = [
    {
        "op": "ttnn.manual_seed",
        "models": ["deepseek-v3-tg"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [],
        "kwargs": {
            "seeds": {
                "k": "t",
                "shape": [2],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "user_ids": {
                "k": "t",
                "shape": [2],
                "dtype": "UINT32",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]},
        },
        "outs": [],
        "notes": (
            "seeds [128] sharded over rows -> [32]/device | shrink: 2 users -> cores 0,1 via "
            "sub_core_grids [[0,0,1,0]]; user ids must be < 2"
        ),
        "quasar_status": "Metal 2.0 -> buildable (rand.h compute path unverified on Quasar)",
        "id": "00_2_u32_i-dram_4e274c",
        "kernel_key": ["ManualSeedSetSeedsSetCoresProgramFactory"],
        "covers": {
            "models": [
                "deepseek-v3-tg",
                "gpt-oss-120b",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "llama3.3-70b-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 13,
            "sources": [
                "models/common/sampling/tt_sampling.py:1465",
                "models/common/sampling/tt_sampling.py:seed",
                "tt-transformers:src/tt_transformers/modules/sampling/sampling_1d.py:647",
                "tt-transformers:tests/modules/sampling/test_sampling_1d.py:1240",
            ],
        },
    },
    {
        "op": "ttnn.manual_seed",
        "models": ["gpt-oss-120b"],
        "phase": "sampling",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [{"k": "lit", "v": 42}],
        "kwargs": {"device": {"k": "lit", "v": "mesh_device"}, "sub_core_grids": {"k": "lit", "v": [[0, 0, 1, 0]]}},
        "outs": [],
        "notes": (
            "test-side scalar seed | shrink: 2 users -> cores 0,1 via sub_core_grids [[0,0,1,"
            "0]]; user ids must be < 2"
        ),
        "quasar_status": "Metal 2.0 -> buildable (rand.h compute path unverified on Quasar)",
        "id": "01_adb9c9",
        "kernel_key": ["ManualSeedSingleSeedToAllCoresProgramFactory"],
        "covers": {
            "models": ["gpt-oss-120b"],
            "merged_calls": 1,
            "sources": ["models/demos/gpt_oss/tests/unit/test_sampling.py:257"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_manual_seed(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
