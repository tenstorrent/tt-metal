// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include <optional>
#include <tuple>

#include "metal/common/const_utils.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Causal scaled-dot-product-attention backward on a cyclic schedule, with the
// row packet relayed between cores rather than re-read from DRAM, and without
// atomic read-modify-write on dQ.
//
// The schedule ties cores to sequence length: a block is
// rows_per_block_tiles * 32 rows, there are T = 2C of them, so one schedule
// covers N = 2 * C * rows_per_block_tiles * 32 rows and C follows from N.
// Every (batch, head) slice is an independent problem, and they run
// side by side on disjoint rectangles of the grid -- which is what fills a
// grid when the sequence is shorter than one schedule needs.
//
// Requires causal masking, a head dimension that is a multiple of 32, and a
// sequence length that the schedule divides. The statistics are taken as
// given rather than recomputed: log_sum_exp and row_scalar come from the
// forward pass.
//
// Grouped-query attention: key and value may have fewer heads than the query
// (a divisor of its head count). The query heads sharing a key head run in
// turn on one core group and add into one dK and one dV, which then have the
// key's shape.
//
// Returns dQ, dK, dV in Float32.
std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> cyclic_sdpa_bw(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& log_sum_exp,
    const ttnn::Tensor& row_scalar,
    uint32_t rows_per_block_tiles = 1U,
    bool use_barrier = false,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    bool accumulate_into_outputs = false,
    const std::optional<ttnn::Tensor>& preallocated_grad_query = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_key = std::nullopt,
    const std::optional<ttnn::Tensor>& preallocated_grad_value = std::nullopt,
    uint32_t max_groups = 0U,
    // Sub-problems as chunk pairs; see CyclicSDPABackwardParams. The default
    // is the whole sequence against itself.
    uint32_t sequence_chunks = 1U,
    const std::vector<uint32_t>& row_chunks = {},
    const std::vector<uint32_t>& col_chunks = {},
    // dQ's DRAM layout at the launch's boundaries; see the op's attributes.
    bool grad_query_in_tile_transposed = false,
    bool grad_query_out_tile_transposed = false,
    // dK / dV partials per key head; see CyclicSDPABackwardParams. With k > 1
    // the returned dK and dV have k times the key's heads, plane-major.
    uint32_t kv_partials = 1U);

// The same thing, taking what a forward pass actually hands back.
//
// The kernel needs D = rowsum(dO . O), and nothing in the repository produces
// it: sdpa_fw returns only the log-sum-exp, and sdpa_bw computes D itself
// inside its dQ pass and passes it to its dK/dV pass. This overload computes
// it the same way, from the attention output, so a caller holding the
// forward's outputs can use the op without knowing that.
std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> cyclic_sdpa_bw_from_forward(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& log_sum_exp,
    uint32_t rows_per_block_tiles = 1U,
    bool use_barrier = false,
    AttentionMaskType mask_type = AttentionMaskType::Causal);

}  // namespace ttml::metal
