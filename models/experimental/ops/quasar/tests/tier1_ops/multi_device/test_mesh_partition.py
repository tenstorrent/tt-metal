# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.mesh_partition`` (multi-device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/ccl.md``),
merged from 60 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, dit-common, flux.2-dev, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, gpt-oss-120b,
ideogram-4, ltx-2.3, ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, minimax-h3, qwen3.6-27b,
qwen3.6-35b-a3b.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.mesh_partition"

CASES = [
    {
        "op": "ttnn.mesh_partition",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 2}, "cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [4, 8]->[2, 1] ring 4->2 | mesh normalized from [2, 1] (axis None)",
        "id": "00_1x1x2x1x32_bf16_i-dram_mesh1x2_24cf7f",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis0", "ROW_MAJOR", "il"],
        "covers": {
            "models": ["flux.2-dev", "ltx-2.3"],
            "merged_calls": 6,
            "sources": [
                "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:27",
                "models/tt_dit/models/vae/vae.py:99",
                "models/tt_dit/models/vae/vae_ltx.py:1187",
            ],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 2], "skus": ["bh_sc1", "bh_sc1_high_power"]},
        "multi_device": True,
        "ccl": {"ring_size": 2, "wraps": False},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {"dim": {"k": "lit", "v": 3}, "cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "shrink: mesh [4, 8]->[1, 2] ring 8->2",
        "id": "01_1x1x1x2x32_bf16_i-dram_mesh1x2_2d56ff",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis1", "ROW_MAJOR", "il"],
        "covers": {
            "models": ["dit-common", "flux.2-dev", "ltx-2.3"],
            "merged_calls": 13,
            "sources": [
                "models/tt_dit/models/upsampler/latent_upsampler_ltx.py:29",
                "models/tt_dit/models/vae/vae.py:99",
                "models/tt_dit/models/vae/vae_ltx.py:1189",
                "models/tt_dit/tests/unit/test_planar_concat.py:208",
                "models/tt_dit/tests/unit/test_planar_concat.py:209",
            ],
        },
    },
    {
        "op": "ttnn.mesh_partition",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            {"k": "lit", "v": 3},
        ],
        "kwargs": {"cluster_axis": {"k": "lit", "v": 1}},
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "slice local experts' routing columns | shrink: mesh [1, 4]->[1, 2] ring 4->2",
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": None, "dim": 3, "ring_size": 2, "wraps": False},
        "id": "02_1x1x1x64_bf16_i-dram_mesh1x2_4c1707",
        "kernel_key": ["MeshPartition(SliceOp factory)", "axis1", "TILE", "il"],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "dit-common",
                "flux.2-dev",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "minimax-h3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 41,
            "sources": [
                "models/demos/blackhole/qwen36/tt/moe/experts.py",
                "models/demos/blackhole/qwen36/tt/mtp.py",
                "models/demos/deepseek_v3/tests/unit/test_mesh_partition.py:71",
                "models/demos/deepseek_v3/tt/mla/mla1d.py:2314",
                "models/demos/gemma4/tt/model.py:1448",
                "... +13 more",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_mesh_partition(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
