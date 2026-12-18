# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2b TTNN operations and composites for Mol-1."""

from .atom_ops import (
    aggregate_atom_to_token_ttnn,
    build_k_trunk_indices,
    build_local_mask_bias,
    build_pair_gather_indices,
    gather_pair_embedding_in_dense_trunk_ttnn,
    gather_rows_ttnn,
    local_windowed_attention_ttnn,
    prepare_scatter_mean_tensors,
    rearrange_qk_to_dense_trunk_ttnn,
)
from .attention import AttentionPairBiasOp
from .common import (
    TILE_SIZE,
    fp32_matmul_accurate,
    get_compute_kernel_config,
    get_layernorm_compute_config,
    get_layernorm_program_config,
    get_softmax_compute_config,
    make_key_padding_bias_mask,
    make_valid_pair_mask_2d,
    make_valid_token_mask_1d,
    minimal_matmul_linear,
    round_up_tile,
    safe_deallocate,
)
from .confidence_ops import (
    build_distance_bins,
    build_slot_bucket_plan,
    distance_bin_one_hot_ttnn,
    fp32_cdist_ttnn,
    indexed_slot_linear_ttnn,
    prepare_slot_weights,
)
from .msa import MSAPairWeightedAveragingOp, OuterProductMeanOp
from .normalization import MolLayerNorm
from .triangle import TriangleAttentionOp, TriangleMultiplicationOp

__all__ = [
    "AttentionPairBiasOp",
    "MSAPairWeightedAveragingOp",
    "MolLayerNorm",
    "OuterProductMeanOp",
    "TILE_SIZE",
    "TriangleAttentionOp",
    "TriangleMultiplicationOp",
    "aggregate_atom_to_token_ttnn",
    "build_distance_bins",
    "build_k_trunk_indices",
    "build_local_mask_bias",
    "build_pair_gather_indices",
    "build_slot_bucket_plan",
    "distance_bin_one_hot_ttnn",
    "fp32_cdist_ttnn",
    "fp32_matmul_accurate",
    "gather_pair_embedding_in_dense_trunk_ttnn",
    "gather_rows_ttnn",
    "get_compute_kernel_config",
    "get_layernorm_compute_config",
    "get_layernorm_program_config",
    "get_softmax_compute_config",
    "indexed_slot_linear_ttnn",
    "local_windowed_attention_ttnn",
    "make_key_padding_bias_mask",
    "make_valid_pair_mask_2d",
    "make_valid_token_mask_1d",
    "minimal_matmul_linear",
    "prepare_scatter_mean_tensors",
    "prepare_slot_weights",
    "rearrange_qk_to_dense_trunk_ttnn",
    "round_up_tile",
    "safe_deallocate",
]
