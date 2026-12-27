# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.rms_norm`` (single device).

8 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 307 statically extracted call(s) made by the tier-1 model tests of:
deepseek-v3, deepseek-v3-tg, gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, glm53-flash, gpt-oss-120b, llama3.1-8b,
llama3.1-8b-dp-galaxy, minimax-m3, qwen3-32b-galaxy, qwen3.6-27b, qwen3.6-35b-a3b, tt-transformers-common, z-image-
turbo.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.rms_norm"

CASES = [
    {
        "op": "ttnn.rms_norm",
        "models": ["gemma-4-12b", "gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 2, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
            "memory_config": {"k": "lit", "v": None},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": True,
                    "fp32_dest_acc_en": False,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 2, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "decode per-head norm (bf16 acc)",
        "id": "00_1x1x2x256_bf16_i-dram_366cb1",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "RM",
            None,
            False,
            False,
            False,
            False,
            False,
            None,
        ],
        "covers": {
            "models": [
                "deepseek-v3",
                "deepseek-v3-tg",
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "gpt-oss-120b",
                "llama3.1-8b-dp-galaxy",
                "minimax-m3",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
            ],
            "merged_calls": 94,
            "sources": [
                "models/common/rmsnorm.py:212",
                "models/demos/blackhole/qwen36/tt/gdn/tp.py",
                "models/demos/deepseek_v3/tests/unit/test_rmsnorm.py:600",
                "models/demos/deepseek_v3/tests/unit/test_rmsnorm.py:672",
                "models/demos/deepseek_v3/tt/rms_norm/rms_norm.py:88",
                "... +4 more",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["llama3.1-8b"],
        "phase": "prefill",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 4, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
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
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 32, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "interleaved rms_norm (program_config/memory_config None)",
        "id": "01_1x1x32x128_bf16_i-dram_b8a058",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "RM",
            None,
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": [
                "gemma-4-12b",
                "gemma-4-26b-a4b",
                "gemma-4-31b",
                "glm53-flash",
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3-32b-galaxy",
                "tt-transformers-common",
            ],
            "merged_calls": 77,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_fill",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:mla",
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:rms",
                "models/common/rmsnorm.py:212",
                "models/common/rmsnorm.py:forward",
                "... +8 more",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["z-image-turbo"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "bias": {"k": "lit", "v": None},
            "residual_input_tensor": {"k": "lit", "v": None},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None, "k": "mem"},
            "program_config": {"k": "lit", "v": None},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": True,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 128],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "norm weights are 1-D TILE (from_torch of [N] torch tensor)",
        "id": "02_1x1x64x128_bf16_i-dram_3fc2e8",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "TILE",
            None,
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": ["glm53-flash", "minimax-m3", "z-image-turbo"],
            "merged_calls": 16,
            "sources": [
                "models/autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py:TPPrefill._mtp_h",
                "models/demos/minimax_m3/tt/rms_norm.py:149",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:214",
                "models/demos/z_image_turbo/tt/dit/model_ttnn.py:235",
                "models/demos/z_image_turbo/tt/text_encoder/model_ttnn.py:291",
                "... +3 more",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["qwen3.6-27b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-06},
            "memory_config": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None, "k": "mem"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "L1", "shard": None},
            }
        ],
        "notes": "k_norm (weightless) then multiply by (1+w)",
        "id": "03_1x1x1x256_bf16_i-l1_40165e",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            None,
            None,
            False,
            False,
            False,
            True,
            True,
            None,
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "qwen3.6-27b", "qwen3.6-35b-a3b"],
            "merged_calls": 63,
            "sources": [
                "models/demos/blackhole/qwen36/tt/attention/tp.py",
                "models/demos/gemma4/tt/attention/operations.py:194",
                "models/demos/gemma4/tt/attention/operations.py:202",
                "models/demos/gemma4/tt/rms_norm.py:287 (router.norm, router.py:198)",
                "models/demos/gemma4/tt/vision/embedders.py:275",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["gemma-4-12b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
            "program_config": {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "block_h": 1,
                    "block_w": 1,
                    "note": "sharded_layout_program_config",
                    "subblock_w": 1,
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {"math_fidelity": "HiFi4", "math_approx_mode": True, "fp32_dest_acc_en": False},
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": "",
        "id": "04_1x1x1x64_bf16_ws-l1_e8e343",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "NONE",
            False,
            "RM",
            None,
            False,
            False,
            False,
            True,
            True,
            False,
            True,
            False,
            False,
            False,
            False,
            None,
        ],
        "covers": {
            "models": ["gemma-4-12b", "gemma-4-31b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 5,
            "sources": [
                "models/common/rmsnorm.py:200",
                "models/common/rmsnorm.py:212",
                "models/demos/gemma4/tt/rms_norm.py:175",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["qwen3-32b-galaxy"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [8, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 32, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 2, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 1],
                    "subblock_w": 1,
                    "block_h": 1,
                    "block_w": 1,
                    "inplace": False,
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 0]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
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
        },
        "outs": [],
        "notes": (
            "qwen q_norm / k_norm sharded decode (reshape_output_*_mem_cfg width-sharded over"
            " head_dim; grid approximate)"
        ),
        "id": "05_1x1x32x64_bf16_ws-l1_928b37",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "NONE",
            False,
            "RM",
            None,
            False,
            False,
            False,
            True,
            True,
            False,
            True,
            False,
            False,
            False,
            True,
            None,
        ],
        "covers": {
            "models": ["llama3.1-8b", "llama3.1-8b-dp-galaxy", "qwen3-32b-galaxy"],
            "merged_calls": 22,
            "sources": ["models/common/rmsnorm.py:200", "models/common/rmsnorm.py:220"],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["gemma-4-26b-a4b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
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
            "weight": {
                "k": "t",
                "shape": [1, 1, 4, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
            "program_config": {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "block_h": 1,
                    "block_w": 1,
                    "inplace": False,
                    "subblock_w": 1,
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 32], "orientation": "ROW_MAJOR"},
                "k": "mem",
            },
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "BlackholeComputeKernelConfig",
                "fields": {"math_fidelity": "HiFi4", "math_approx_mode": True, "fp32_dest_acc_en": False},
            },
        },
        "outs": [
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
        "notes": ("plain (non-fused) decode norm: to_memory_config -> sharded rms_norm -> sharded_t" "o_interleaved"),
        "id": "06_1x1x1x128_bf16_ws-l1_4d84a5",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "NONE",
            False,
            "RM",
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
            "models": ["deepseek-v3-tg", "gemma-4-12b", "gemma-4-26b-a4b", "gemma-4-31b", "llama3.1-8b-dp-galaxy"],
            "merged_calls": 14,
            "sources": [
                "models/common/rmsnorm.py:212",
                "models/demos/deepseek_v3/tt/rms_norm/rms_norm.py:88",
                "models/demos/gemma4/tt/rms_norm.py:159",
                "models/demos/gemma4/tt/rms_norm.py:175",
            ],
        },
    },
    {
        "op": "ttnn.rms_norm",
        "models": ["qwen3.6-35b-a3b"],
        "phase": "decode",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-06},
            "weight": {
                "k": "t",
                "shape": [1, 1, 8, 32],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "program_config": {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 2],
                    "subblock_w": 2,
                    "block_h": 1,
                    "block_w": 2,
                    "inplace": False,
                },
            },
            "memory_config": {
                "layout": "WIDTH_SHARDED",
                "buffer": "L1",
                "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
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
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": "decode RMSNorm sharded (not distributed in decode)",
        "id": "07_1x1x1x256_bf16_ws-l1_52d909",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "NONE",
            False,
            "RM",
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
            True,
            None,
        ],
        "covers": {
            "models": [
                "llama3.1-8b",
                "llama3.1-8b-dp-galaxy",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "tt-transformers-common",
            ],
            "merged_calls": 16,
            "sources": [
                "models/common/rmsnorm.py",
                "models/common/rmsnorm.py:212",
                "tt-transformers:src/tt_transformers/modules/rmsnorm/rmsnorm_1d.py:208",
            ],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_rms_norm(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
