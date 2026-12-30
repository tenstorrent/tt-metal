# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.fused_rms_minimal`` (multi-device).

4 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 7 statically extracted call(s) made by the tier-1 model tests of:
llama3.3-70b-galaxy, qwen3-32b-galaxy.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.fused_rms_minimal"

CASES = [
    {
        "op": "ttnn.fused_rms_minimal",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "subblock_w": 4,
                    "block_h": 1,
                    "block_w": 4,
                    "inplace": False,
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
            {"k": "lit", "v": "global_semaphore"},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "residual_input_tensor": {"k": "lit", "v": None},
            "num_links": {"k": "lit", "v": 1},
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "stats": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[2, 0, 2, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 3, 0, 3]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 3, 0, 3]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "distributed RMSNorm (pre+AG+post fused) attention_norm layer 0 (no residual) -> "
            "SHARDED_ATTN_INPUT_RING_MEMCFG; residual dtype bf8 in unit tests (prepare_residu"
            "al_tensor_decode) and bf16 when fed from on-device embedding (demo layer 0) (Qwe"
            "n3-32B dims; derived from qwen_model_config.py) | global_semaphore must be creat"
            "ed on a core range covering the shrunk shard grid | shrink: bfp -> BFLOAT16 (op "
            "does not accept MX on Quasar)"
        ),
        "id": "00_1x1x32x512_bf16_ws-l1_mesh1x4_74be83",
        "kernel_key": [
            "RMSAllGatherProgramFactory",
            "Ring",
            "ring_even",
            1,
            True,
            False,
            True,
            False,
            True,
            True,
            True,
            False,
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1911"],
        },
    },
    {
        "op": "ttnn.fused_rms_minimal",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "subblock_w": 4,
                    "block_h": 1,
                    "block_w": 4,
                    "inplace": False,
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
            {"k": "lit", "v": "global_semaphore"},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "residual_input_tensor": {"k": "lit", "v": None},
            "num_links": {"k": "lit", "v": 1},
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "stats": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[2, 0, 2, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {"k": "lit", "v": None},
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "distributed RMSNorm (pre+AG+post fused) final model norm (output_mem_config None"
            "); residual dtype bf8 in unit tests (prepare_residual_tensor_decode) and bf16 wh"
            "en fed from on-device embedding (demo layer 0) (Qwen3-32B dims; derived from qwe"
            "n_model_config.py) | global_semaphore must be created on a core range covering t"
            "he shrunk shard grid | shrink: bfp -> BFLOAT16 (op does not accept MX on Quasar)"
        ),
        "id": "01_1x1x32x512_bf16_ws-l1_mesh1x4_837f34",
        "kernel_key": [
            "RMSAllGatherProgramFactory",
            "Ring",
            "ring_even",
            1,
            True,
            False,
            True,
            True,
            True,
            True,
            True,
            False,
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1911"],
        },
    },
    {
        "op": "ttnn.fused_rms_minimal",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "subblock_w": 4,
                    "block_h": 1,
                    "block_w": 4,
                    "inplace": False,
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
            {"k": "lit", "v": "global_semaphore"},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "residual_input_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "num_links": {"k": "lit", "v": 1},
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "stats": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[2, 0, 2, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 3, 0, 3]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 3, 0, 3]], "shape": [32, 512], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "distributed RMSNorm (pre+AG+post fused) attention_norm layers>0 (residual fused,"
            " in-place residual add); residual dtype bf8 in unit tests (prepare_residual_tens"
            "or_decode) and bf16 when fed from on-device embedding (demo layer 0) (Qwen3-32B "
            "dims; derived from qwen_model_config.py) | distributed RMSNorm (pre+AG+post fuse"
            "d) ff_norm: residual = h -> SHARDED_FF12_RING_MEMCFG; residual dtype bf8 in unit"
            " tests (prepare_residual_tensor_decode) and bf16 when fed from on-device embeddi"
            "ng (demo layer 0) (Qwen3-32B dims; derived from qwen_model_config.py) | global_s"
            "emaphore must be created on a core range covering the shrunk shard grid | shrink"
            ": bfp -> BFLOAT16 (op does not accept MX on Quasar)"
        ),
        "id": "02_1x1x32x512_bf16_ws-l1_mesh1x4_589022",
        "kernel_key": [
            "RMSAllGatherProgramFactory",
            "Ring",
            "ring_even",
            1,
            True,
            True,
            True,
            False,
            True,
            True,
            True,
            False,
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 2,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1911"],
        },
    },
    {
        "op": "ttnn.fused_rms_minimal",
        "models": ["llama3.3-70b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4, "wraps": True},
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "subblock_w": 4,
                    "block_h": 1,
                    "block_w": 4,
                    "inplace": False,
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
            {"k": "lit", "v": "global_semaphore"},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "residual_input_tensor": {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "num_links": {"k": "lit", "v": 1},
            "epsilon": {"k": "lit", "v": 1e-05},
            "weight": {
                "k": "t",
                "shape": [1, 1, 16, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "stats": {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[2, 0, 2, 0]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            },
            "memory_config": {"k": "lit", "v": None},
            "use_noc1_only": {"k": "lit", "v": False},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 512],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 128], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": (
            "distributed RMSNorm (pre+AG+post fused) test_llama_rms_norm: norm called with ze"
            "ro residual, output_mem_config None; residual dtype bf8 in unit tests (prepare_r"
            "esidual_tensor_decode) and bf16 when fed from on-device embedding (demo layer 0)"
            " | global_semaphore must be created on a core range covering the shrunk shard gr"
            "id | shrink: bfp -> BFLOAT16 (op does not accept MX on Quasar)"
        ),
        "id": "03_1x1x32x512_bf16_ws-l1_mesh1x4_f82028",
        "kernel_key": [
            "RMSAllGatherProgramFactory",
            "Ring",
            "ring_even",
            1,
            True,
            True,
            True,
            True,
            True,
            True,
            True,
            False,
        ],
        "covers": {
            "models": ["llama3.3-70b-galaxy"],
            "merged_calls": 1,
            "sources": ["models/demos/llama3_70b_galaxy/tt/llama_ccl.py:1911"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_fused_rms_minimal(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
