// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt_stl/small_vector.hpp>
#include "ttnn/tensor/shape/shape.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

// =============================================================================
// Constants
// =============================================================================

constexpr uint32_t kDefaultNumSlicesA = 4;
constexpr uint32_t kDefaultNumSlicesB = 6;
constexpr uint32_t kDefaultBitsA = 7;
constexpr uint32_t kDefaultBitsB = 5;
constexpr uint32_t kDefaultMaxBitSum = 28;
constexpr uint32_t kMaxSlicesA = 6;
constexpr uint32_t kMaxSlicesB = 6;
constexpr uint32_t kMaxPairs = 32;
constexpr uint32_t kMaxBatchDims = 4;

inline constexpr std::string_view kKernelDir = "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/";

// =============================================================================
// Types
// =============================================================================

enum class OzakiActivation : uint8_t {
    NONE = 0,
    GELU = 1,
};

struct OzakiPair {
    uint32_t a_idx = 0;  // Slice index for activation tensor A (0 = most significant)
    uint32_t b_idx = 0;  // Slice index for weight tensor B (0 = most significant)
};

// Broadcast batch layout for A [..., M, K] and B [..., K, N].
// Non-unit batch dimensions are compacted and right-aligned into `kMaxBatchDims`
// slots so index `kMaxBatchDims - 1` is always the innermost batch dimension.
struct BroadcastBatchInfo {
    uint32_t ndim = 0;                                         // Number of non-unit broadcast batch dimensions
    uint32_t total_batches = 1;                                // Product of all output batch dimensions
    uint32_t a_batches = 1;                                    // Product of all input A batch dimensions
    uint32_t b_batches = 1;                                    // Product of all weight B batch dimensions
    std::array<uint32_t, kMaxBatchDims> out_dims{1, 1, 1, 1};  // Right-aligned compacted output batch dims
    std::array<uint32_t, kMaxBatchDims> a_strides{0, 0, 0, 0}; // Flattened batch strides for A (0 = broadcast)
    std::array<uint32_t, kMaxBatchDims> b_strides{0, 0, 0, 0}; // Flattened batch strides for B (0 = broadcast)
    ttsl::SmallVector<uint32_t, 8> leading_shape;              // Full broadcast leading batch shape (all dims)
};

// =============================================================================
// Helper Functions
// =============================================================================

// Generates (a_idx, b_idx) slice pairs with `bits_a * a_idx + bits_b * b_idx <= max_bit_sum`,
// sorted smallest-magnitude first (descending bit sum) so FP32 accumulation preserves low-order bits.
inline std::vector<OzakiPair> make_ozaki_pairs(
    uint32_t num_slices_a = kDefaultNumSlicesA,
    uint32_t num_slices_b = kDefaultNumSlicesB,
    uint32_t max_bit_sum = kDefaultMaxBitSum,
    uint32_t bits_a = kDefaultBitsA,
    uint32_t bits_b = kDefaultBitsB) {
    TT_FATAL(
        num_slices_a >= 1 && num_slices_a <= kMaxSlicesA,
        "ozaki_matmul num_slices_a must be in [1, {}], got {}",
        kMaxSlicesA,
        num_slices_a);
    TT_FATAL(
        num_slices_b >= 1 && num_slices_b <= kMaxSlicesB,
        "ozaki_matmul num_slices_b must be in [1, {}], got {}",
        kMaxSlicesB,
        num_slices_b);

    std::vector<OzakiPair> pairs;
    pairs.reserve(num_slices_a * num_slices_b);
    for (uint32_t a_slice = 0; a_slice < num_slices_a; ++a_slice) {
        for (uint32_t b_slice = 0; b_slice < num_slices_b; ++b_slice) {
            if (bits_a * a_slice + bits_b * b_slice <= max_bit_sum) {
                pairs.push_back({a_slice, b_slice});
            }
        }
    }

    std::sort(pairs.begin(), pairs.end(), [bits_a, bits_b](const OzakiPair& lhs, const OzakiPair& rhs) {
        const uint32_t lhs_bit_sum = bits_a * lhs.a_idx + bits_b * lhs.b_idx;
        const uint32_t rhs_bit_sum = bits_a * rhs.a_idx + bits_b * rhs.b_idx;
        if (lhs_bit_sum != rhs_bit_sum) {
            return lhs_bit_sum > rhs_bit_sum;
        }
        if (lhs.a_idx != rhs.a_idx) {
            return lhs.a_idx < rhs.a_idx;
        }
        return lhs.b_idx < rhs.b_idx;
    });

    TT_FATAL(
        !pairs.empty() && pairs.size() <= kMaxPairs,
        "ozaki_matmul generated {} slice pairs; expected in [1, {}] (num_slices_a={}, num_slices_b={}, max_bit_sum={})",
        pairs.size(),
        kMaxPairs,
        num_slices_a,
        num_slices_b,
        max_bit_sum);
    return pairs;
}

inline OzakiActivation parse_ozaki_activation(const std::optional<std::string>& activation) {
    if (!activation.has_value() || activation->empty() || *activation == "none") {
        return OzakiActivation::NONE;
    }
    if (*activation == "gelu") {
        return OzakiActivation::GELU;
    }
    TT_THROW("ozaki_matmul unsupported activation '{}'; supported values are None/'none' and 'gelu'", *activation);
}

// Computes broadcast batch geometry for input A [..., M, K] and weight B [..., K, N].
inline BroadcastBatchInfo compute_broadcast_batch_info(const ttnn::Shape& input_shape, const ttnn::Shape& weight_shape) {
    TT_FATAL(input_shape.rank() >= 2, "ozaki_matmul input_tensor must have rank >= 2, got {}", input_shape);
    TT_FATAL(weight_shape.rank() >= 2, "ozaki_matmul weight_tensor must have rank >= 2, got {}", weight_shape);

    const uint32_t input_batch_rank = input_shape.rank() - 2;
    const uint32_t weight_batch_rank = weight_shape.rank() - 2;
    const uint32_t output_batch_rank = std::max(input_batch_rank, weight_batch_rank);

    BroadcastBatchInfo info;
    info.leading_shape.resize(output_batch_rank, 1);

    // Left-pad leading batch dimensions with 1s so input and weight align on the right.
    ttsl::SmallVector<uint32_t, 8> padded_input_dims(output_batch_rank, 1);
    ttsl::SmallVector<uint32_t, 8> padded_weight_dims(output_batch_rank, 1);
    for (uint32_t dim = 0; dim < input_batch_rank; ++dim) {
        padded_input_dims[output_batch_rank - input_batch_rank + dim] = input_shape[dim];
    }
    for (uint32_t dim = 0; dim < weight_batch_rank; ++dim) {
        padded_weight_dims[output_batch_rank - weight_batch_rank + dim] = weight_shape[dim];
    }

    uint32_t input_batch_volume = 1;
    uint32_t weight_batch_volume = 1;
    uint32_t output_batch_volume = 1;
    for (uint32_t dim = 0; dim < output_batch_rank; ++dim) {
        const uint32_t input_dim = padded_input_dims[dim];
        const uint32_t weight_dim = padded_weight_dims[dim];
        TT_FATAL(
            input_dim == weight_dim || input_dim == 1 || weight_dim == 1,
            "ozaki_matmul batch dimensions are not broadcastable: input {} vs weight {}",
            input_shape,
            weight_shape);
        const uint32_t output_dim = std::max(input_dim, weight_dim);
        info.leading_shape[dim] = output_dim;
        input_batch_volume *= input_dim;
        weight_batch_volume *= weight_dim;
        output_batch_volume *= output_dim;
    }
    info.a_batches = input_batch_volume;
    info.b_batches = weight_batch_volume;
    info.total_batches = output_batch_volume;

    // Compute row-major batch strides (in units of whole 2D matrices) before compacting unit dims.
    ttsl::SmallVector<uint32_t, 8> input_raw_strides(output_batch_rank, 1);
    ttsl::SmallVector<uint32_t, 8> weight_raw_strides(output_batch_rank, 1);
    for (int dim = static_cast<int>(output_batch_rank) - 2; dim >= 0; --dim) {
        input_raw_strides[dim] = input_raw_strides[dim + 1] * padded_input_dims[dim + 1];
        weight_raw_strides[dim] = weight_raw_strides[dim + 1] * padded_weight_dims[dim + 1];
    }

    // Compact non-unit batch dimensions (where output_dim > 1) for kernel stride addressing.
    uint32_t num_active_dims = 0;
    std::array<uint32_t, kMaxBatchDims> active_dims{1, 1, 1, 1};
    std::array<uint32_t, kMaxBatchDims> active_input_strides{0, 0, 0, 0};
    std::array<uint32_t, kMaxBatchDims> active_weight_strides{0, 0, 0, 0};
    for (uint32_t dim = 0; dim < output_batch_rank; ++dim) {
        if (info.leading_shape[dim] == 1) {
            continue;
        }
        TT_FATAL(
            num_active_dims < kMaxBatchDims,
            "ozaki_matmul supports at most {} non-unit broadcast batch dimensions (got shapes {} and {})",
            kMaxBatchDims,
            input_shape,
            weight_shape);
        active_dims[num_active_dims] = info.leading_shape[dim];
        active_input_strides[num_active_dims] = (padded_input_dims[dim] == 1) ? 0u : input_raw_strides[dim];
        active_weight_strides[num_active_dims] = (padded_weight_dims[dim] == 1) ? 0u : weight_raw_strides[dim];
        ++num_active_dims;
    }

    // Right-align into kMaxBatchDims so index kMaxBatchDims - 1 is always the innermost batch dimension.
    const uint32_t right_align_offset = kMaxBatchDims - num_active_dims;
    for (uint32_t dim = 0; dim < num_active_dims; ++dim) {
        info.out_dims[right_align_offset + dim] = active_dims[dim];
        info.a_strides[right_align_offset + dim] = active_input_strides[dim];
        info.b_strides[right_align_offset + dim] = active_weight_strides[dim];
    }
    info.ndim = num_active_dims;
    return info;
}

// Computes right-aligned batch strides for an optional bias tensor matching `batch_info`.
inline std::array<uint32_t, kMaxBatchDims> compute_bias_broadcast_strides(
    const ttnn::Shape& bias_shape, const BroadcastBatchInfo& batch_info) {
    std::array<uint32_t, kMaxBatchDims> bias_strides{0, 0, 0, 0};
    if (bias_shape.rank() <= 2) {
        return bias_strides;
    }

    const uint32_t output_batch_rank = static_cast<uint32_t>(batch_info.leading_shape.size());
    const uint32_t bias_batch_rank = bias_shape.rank() - 2;

    ttsl::SmallVector<uint32_t, 8> padded_bias_dims(output_batch_rank, 1);
    for (uint32_t dim = 0; dim < bias_batch_rank; ++dim) {
        padded_bias_dims[output_batch_rank - bias_batch_rank + dim] = bias_shape[dim];
    }

    ttsl::SmallVector<uint32_t, 8> bias_raw_strides(output_batch_rank, 1);
    for (int dim = static_cast<int>(output_batch_rank) - 2; dim >= 0; --dim) {
        bias_raw_strides[dim] = bias_raw_strides[dim + 1] * padded_bias_dims[dim + 1];
    }

    const uint32_t right_align_offset = kMaxBatchDims - batch_info.ndim;
    uint32_t active_dim_idx = 0;
    for (uint32_t dim = 0; dim < output_batch_rank; ++dim) {
        if (batch_info.leading_shape[dim] == 1) {
            continue;
        }
        bias_strides[right_align_offset + active_dim_idx] =
            (padded_bias_dims[dim] == 1) ? 0u : bias_raw_strides[dim];
        ++active_dim_idx;
    }
    return bias_strides;
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
