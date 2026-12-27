# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# GENERATED FILE - do not edit by hand.
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``ttnn.experimental.dit_rms_norm_unary_fused`` (single device).

10 case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/norm.md``),
merged from 521 statically extracted call(s) made by the tier-1 model tests of:
dit-common, dit-encoders, flux-multihost-tests, flux.1-dev, flux.1-schnell, flux.2-dev, ideogram-4, ltx-2.3,
ltx-2.3-fast-i2v, ltx-2.3-fast-t2v, ltx-2.3-pro-i2v, ltx-2.3-pro-t2v, wan-2.2-i2v, wan-2.2-t2v.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "ttnn.experimental.dit_rms_norm_unary_fused"

CASES = [
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["wan-2.2-i2v"],
        "phase": "vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 32]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-12},
            "activation": {"k": "lit", "v": "SILU"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("RMSNorm (no bias) over channel dim; layout preserved (RM input after conv3d stay" "s RM)"),
        "id": "00_1x1x1x64x256_bf16_i-dram_ba5059",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "TILE",
            None,
            False,
            False,
            False,
            False,
            False,
            "SILU",
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 48,
            "sources": [
                "models/tt_dit/layers/normalization.py:67",
                ("models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_wan2_1.py" ":1379 norm_out)"),
                ("models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_wan2_1.py" ":1782 norm_out)"),
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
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
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "k_norm (per head)",
        "id": "01_1x1x64x256_bf16_i-dram_253306",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "TILE",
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
                "dit-common",
                "dit-encoders",
                "flux-multihost-tests",
                "flux.1-dev",
                "flux.1-schnell",
                "flux.2-dev",
                "ideogram-4",
                "ltx-2.3",
                "ltx-2.3-fast-i2v",
                "ltx-2.3-fast-t2v",
                "ltx-2.3-pro-i2v",
                "ltx-2.3-pro-t2v",
                "wan-2.2-t2v",
            ],
            "merged_calls": 38,
            "sources": [
                "models/tt_dit/encoders/gemma/embeddings_connector.py:142 (q_norm/k_norm RMSNorm)",
                "models/tt_dit/layers/normalization.py:67",
                "models/tt_dit/layers/normalization.py:67 (RMSNorm)",
                "models/tt_dit/layers/normalization.py:67 (norm_added_q/k)",
                "models/tt_dit/layers/normalization.py:67 (norm_q/norm_k)",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["wan-2.2-i2v"],
        "phase": "vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 32]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-12},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "activation": {"k": "lit", "v": "SILU"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("RMSNorm (no bias) over channel dim; layout preserved (RM input after conv3d stay" "s RM)"),
        "id": "02_1x1x1x64x256_bf16_i-dram_39c663",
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
            "SILU",
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 177,
            "sources": [
                "models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_wan2_1.py" ":612 norm1)"
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 2]},
        "multi_device": False,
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
            "weight": {
                "k": "t",
                "shape": [1, 32],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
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
        "notes": "",
        "id": "03_1x1x64x32_bf16_i-dram_3fc2e8",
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
            "models": ["dit-encoders", "flux.2-dev", "ideogram-4", "wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 73,
            "sources": [
                "models/tt_dit/encoders/qwen3vl/model_qwen3vl.py:943",
                "models/tt_dit/encoders/transformer.py:1049",
                "models/tt_dit/encoders/transformer.py:1051",
                "models/tt_dit/encoders/transformer.py:1300",
                "models/tt_dit/encoders/transformer.py:1459",
                "... +2 more",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["ideogram-4"],
        "phase": "denoise",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 32, 18976],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 18976],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 32, 18976],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "04_1x32x18976_bf16_i-dram_a1cd05",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "TILE",
            None,
            False,
            True,
            False,
            False,
            False,
            None,
        ],
        "covers": {
            "models": ["ideogram-4"],
            "merged_calls": 4,
            "sources": ["models/tt_dit/layers/normalization.py:67 (llm_cond_norm)"],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["wan-2.2-i2v"],
        "phase": "vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 32]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-12},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "activation": {"k": "lit", "v": "SILU"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": ("RMSNorm (no bias) over channel dim; layout preserved (RM input after conv3d stay" "s RM)"),
        "id": "05_1x1x1x64x256_bf16_i-dram_a577ab",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            "TILE",
            None,
            True,
            False,
            False,
            True,
            True,
            "SILU",
        ],
        "covers": {
            "models": ["wan-2.2-i2v", "wan-2.2-t2v"],
            "merged_calls": 127,
            "sources": [
                "models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_wan2_1.py" ":632 norm2)"
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["ltx-2.3-pro-t2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-fast-i2v", "ltx-2.3"],
        "phase": "text_encoder",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-06},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "init_device_compute_kernel_config",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "",
        "id": "06_1x64x256_bf16_i-dram_40165e",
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
            "models": ["ltx-2.3", "ltx-2.3-fast-i2v", "ltx-2.3-fast-t2v", "ltx-2.3-pro-i2v", "ltx-2.3-pro-t2v"],
            "merged_calls": 3,
            "sources": [
                "models/tt_dit/encoders/gemma/embeddings_connector.py:142",
                "models/tt_dit/encoders/gemma/embeddings_connector.py:393",
                "models/tt_dit/encoders/gemma/feature_extractor.py:93",
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["ltx-2.3"],
        "phase": "unit_vae_encode",
        "mesh": {"shape": [1, 1], "model_mesh": [4, 8]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "kwargs": {
            "epsilon": {"k": "lit", "v": 1e-08},
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
            "activation": {"k": "lit", "v": "SILU"},
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 1, 1, 1, 256],
                "dtype": "BFLOAT16",
                "layout": "ROW_MAJOR",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            }
        ],
        "notes": "RMSNorm(elementwise_affine=False)+fused SiLU over C on RM conv3d output",
        "id": "07_1x1x1x1x256_bf16_i-dram_5c81e2",
        "kernel_key": [
            "LayerNormMultiCoreProgramFactory",
            "RMS",
            False,
            None,
            None,
            True,
            False,
            False,
            True,
            True,
            "SILU",
        ],
        "covers": {
            "models": ["ltx-2.3"],
            "merged_calls": 47,
            "sources": [
                ("models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_ltx.py:15" "00)"),
                ("models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_ltx.py:54" "7)"),
                ("models/tt_dit/layers/normalization.py:67 (models/tt_dit/models/vae/vae_ltx.py:94" "4)"),
            ],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 1]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 64],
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
                "shape": [1, 64],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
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
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 64],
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
        "id": "08_1x64_bf16_ws-l1_48bd82",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "NONE",
            False,
            "TILE",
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
            "models": ["dit-encoders"],
            "merged_calls": 3,
            "sources": ["models/tt_dit/encoders/transformer.py:1322"],
        },
    },
    {
        "op": "ttnn.experimental.dit_rms_norm_unary_fused",
        "models": ["dit-encoders"],
        "phase": "unit",
        "mesh": {"shape": [1, 1], "model_mesh": [1, 4]},
        "multi_device": False,
        "args": [
            {
                "k": "t",
                "shape": [1, 256],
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
            "weight": {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
            },
            "epsilon": {"k": "lit", "v": 1e-06},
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
            "compute_kernel_config": {
                "k": "cfg",
                "kind": "WormholeComputeKernelConfig",
                "fields": {
                    "math_fidelity": "HiFi4",
                    "math_approx_mode": False,
                    "fp32_dest_acc_en": True,
                    "packer_l1_acc": False,
                },
            },
        },
        "outs": [
            {
                "k": "t",
                "shape": [1, 256],
                "dtype": "BFLOAT16",
                "layout": "TILE",
                "mem": {
                    "layout": "WIDTH_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 1, 1]], "shape": [32, 64], "orientation": "ROW_MAJOR"},
                },
            }
        ],
        "notes": "FIBO-vlm dims assumed (Qwen3-VL-4B)",
        "id": "09_1x256_bf16_ws-l1_fc544e",
        "kernel_key": [
            "LayerNormShardedProgramFactory",
            "RMS",
            "NONE",
            False,
            "TILE",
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
            "models": ["dit-encoders"],
            "merged_calls": 1,
            "sources": ["models/tt_dit/encoders/transformer.py:1322"],
        },
    },
]


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_dit_rms_norm_unary_fused(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
