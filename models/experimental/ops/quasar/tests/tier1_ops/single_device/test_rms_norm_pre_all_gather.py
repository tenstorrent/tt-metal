# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.rms_norm_pre_all_gather`` (single device).

3 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 53 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, kimi-k2.7-rmsnorm, llama3.3-70b-galaxy, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b,
qwen3.6-35b-a3b, tt-transformers-common.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.rms_norm_pre_all_gather"

CASES = [
    {
        "op": "ttnn.rms_norm_pre_all_gather",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
            "compute_kernel_config": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": (
            "final norm | QUASAR: interleaved distributed norm factories TT_FATAL in gen1_com"
            "pute_config (layernorm_distributed_metal2_helpers.hpp:71)"
        ),
        "id": "00_1x1x1x256_bf16_i-dram_597dde",
        "kernel_key": ["LayerNormPreAllGatherProgramFactory", "RMS", False, False],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "kimi-k2.7-rmsnorm",
                "llama3.3-70b-galaxy",
                "minimax-m3",
                "qwen3-32b-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 37,
            "sources": [
                "models/common/rmsnorm.py",
                "models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:187",
                "models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:188",
                "models/demos/deepseek_v3_d_p/tt/tt_distributed_rms_norm.py:347",
                "models/demos/llama3_70b_galaxy/tt/distributed_norm.py:tt_distributed_rmsnorm",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm_pre_all_gather",
        "models": ["tt-transformers-common"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi2",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
            "dtype": {"k": "dtype", "v": "BFLOAT16"},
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
            " | QUASAR: interleaved distributed norm factories TT_FATAL in gen1_compute_confi"
            "g (layernorm_distributed_metal2_helpers.hpp:71)"
        ),
        "id": "01_1x1x64x256_bf16_i-dram_01f7ad",
        "kernel_key": ["LayerNormPreAllGatherProgramFactory", "RMS", False, True],
        "covers": {
            "models": ["tt-transformers-common"],
            "merged_calls": 6,
            "sources": ["tt-transformers:src/tt_transformers/modules/rmsnorm/rmsnorm_1d.py:288"],
        },
    },
    {
        "op": "ttnn.rms_norm_pre_all_gather",
        "models": ["tt-transformers-common"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "program_config": {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "subblock_w": 1,
                    "block_h": 1,
                    "block_w": 1,
                    "inplace": False,
                },
            }
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "HF_MODEL=Llama-3.1-8B (dim 4096, eps 1e-5); input sharded on last dim across mes"
            "h cols; stats output shard spec inferred"
        ),
        "id": "02_1x1x1x128_bf16_ws-l1_aed097",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "PRE",
            False,
            None,
            None,
            False,
            False,
            False,
            True,
            True,
            True,
            True,
            False,
            False,
            False,
            False,
            None,
        ],
        "covers": {
            "models": ["deepseek-v3", "deepseek-v3-tg", "tt-transformers-common"],
            "merged_calls": 10,
            "sources": [
                "models/demos/deepseek_v3/tests/unit/test_rmsnorm.py:108",
                "models/demos/deepseek_v3/tests/unit/test_rmsnorm.py:198",
                "models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:187",
                "models/demos/deepseek_v3/tt/rms_norm/distributed_rms_norm.py:188",
                "tt-transformers:src/tt_transformers/modules/rmsnorm/rmsnorm_2d.py:177",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rms_norm_pre_all_gather(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
