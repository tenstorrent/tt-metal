// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include "ttnn/tensor/shape/shape.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

constexpr uint32_t kDefaultNumSlicesA = 4;
constexpr uint32_t kDefaultNumSlicesB = 6;
constexpr uint32_t kDefaultBitsA = 7;
constexpr uint32_t kDefaultBitsB = 5;
constexpr uint32_t kDefaultMaxBitSum = 28;
constexpr uint32_t kMaxSlicesA = 6;
constexpr uint32_t kMaxSlicesB = 6;
constexpr uint32_t kMaxPairs = 32;
constexpr uint32_t kMaxBatchDims = 4;

enum class OzakiActivation : uint8_t {
    NONE = 0,
    GELU = 1,
};

struct OzakiPair {
    uint32_t a_idx = 0;
    uint32_t b_idx = 0;
};

// Generates (a_idx, b_idx) slice pairs with bits_a * a_idx + bits_b * b_idx <= max_bit_sum,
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
    for (uint32_t i = 0; i < num_slices_a; ++i) {
        for (uint32_t j = 0; j < num_slices_b; ++j) {
            if (bits_a * i + bits_b * j <= max_bit_sum) {
                pairs.push_back({i, j});
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [bits_a, bits_b](const OzakiPair& lhs, const OzakiPair& rhs) {
        const uint32_t sl = bits_a * lhs.a_idx + bits_b * lhs.b_idx;
        const uint32_t sr = bits_a * rhs.a_idx + bits_b * rhs.b_idx;
        if (sl != sr) {
            return sl > sr;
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

struct BroadcastBatchInfo {
    uint32_t ndim = 0;
    uint32_t total_batches = 1;
    uint32_t a_batches = 1;
    uint32_t b_batches = 1;
    std::array<uint32_t, kMaxBatchDims> out_dims{1, 1, 1, 1};
    std::array<uint32_t, kMaxBatchDims> a_strides{0, 0, 0, 0};
    std::array<uint32_t, kMaxBatchDims> b_strides{0, 0, 0, 0};
    std::vector<uint32_t> leading_shape;
};

// Computes broadcast batch geometry for A [..., M, K] and B [..., K, N].
inline BroadcastBatchInfo compute_broadcast_batch_info(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape) {
    TT_FATAL(a_shape.rank() >= 2, "ozaki_matmul input_tensor must have rank >= 2, got {}", a_shape);
    TT_FATAL(b_shape.rank() >= 2, "ozaki_matmul weight_tensor must have rank >= 2, got {}", b_shape);

    const uint32_t a_lead = a_shape.rank() - 2;
    const uint32_t b_lead = b_shape.rank() - 2;
    const uint32_t out_lead = std::max(a_lead, b_lead);

    BroadcastBatchInfo info;
    info.leading_shape.resize(out_lead, 1);

    std::vector<uint32_t> a_ext(out_lead, 1);
    std::vector<uint32_t> b_ext(out_lead, 1);
    for (uint32_t i = 0; i < a_lead; ++i) {
        a_ext[out_lead - a_lead + i] = a_shape[i];
    }
    for (uint32_t i = 0; i < b_lead; ++i) {
        b_ext[out_lead - b_lead + i] = b_shape[i];
    }

    uint32_t a_prod = 1;
    uint32_t b_prod = 1;
    uint32_t out_prod = 1;
    for (uint32_t i = 0; i < out_lead; ++i) {
        const uint32_t da = a_ext[i];
        const uint32_t db = b_ext[i];
        TT_FATAL(
            da == db || da == 1 || db == 1,
            "ozaki_matmul batch dimensions are not broadcastable: input {} vs weight {}",
            a_shape,
            b_shape);
        const uint32_t dout = std::max(da, db);
        info.leading_shape[i] = dout;
        a_prod *= da;
        b_prod *= db;
        out_prod *= dout;
    }
    info.a_batches = a_prod;
    info.b_batches = b_prod;
    info.total_batches = out_prod;

    // Compact non-trivial batch dimensions (where da > 1 or db > 1) for kernel stride addressing.
    std::vector<uint32_t> a_raw_stride(out_lead, 1);
    std::vector<uint32_t> b_raw_stride(out_lead, 1);
    for (int i = static_cast<int>(out_lead) - 2; i >= 0; --i) {
        a_raw_stride[i] = a_raw_stride[i + 1] * a_ext[i + 1];
        b_raw_stride[i] = b_raw_stride[i + 1] * b_ext[i + 1];
    }

    uint32_t compact = 0;
    std::array<uint32_t, kMaxBatchDims> tmp_dims{1, 1, 1, 1};
    std::array<uint32_t, kMaxBatchDims> tmp_a{0, 0, 0, 0};
    std::array<uint32_t, kMaxBatchDims> tmp_b{0, 0, 0, 0};
    for (uint32_t i = 0; i < out_lead; ++i) {
        if (info.leading_shape[i] == 1) {
            continue;
        }
        TT_FATAL(
            compact < kMaxBatchDims,
            "ozaki_matmul supports at most {} non-unit broadcast batch dimensions (got shapes {} and {})",
            kMaxBatchDims,
            a_shape,
            b_shape);
        tmp_dims[compact] = info.leading_shape[i];
        tmp_a[compact] = (a_ext[i] == 1) ? 0u : a_raw_stride[i];
        tmp_b[compact] = (b_ext[i] == 1) ? 0u : b_raw_stride[i];
        ++compact;
    }
    // Right-align into kMaxBatchDims so index kMaxBatchDims - 1 is always the innermost batch dimension.
    const uint32_t pad = kMaxBatchDims - compact;
    for (uint32_t i = 0; i < compact; ++i) {
        info.out_dims[pad + i] = tmp_dims[i];
        info.a_strides[pad + i] = tmp_a[i];
        info.b_strides[pad + i] = tmp_b[i];
    }
    info.ndim = compact;
    return info;
}

inline std::array<uint32_t, kMaxBatchDims> compute_bias_broadcast_strides(
    const ttnn::Shape& bias_shape, const BroadcastBatchInfo& batch_info) {
    std::array<uint32_t, kMaxBatchDims> strides{0, 0, 0, 0};
    if (bias_shape.rank() <= 2) {
        return strides;
    }
    const uint32_t out_lead = static_cast<uint32_t>(batch_info.leading_shape.size());
    const uint32_t bi_lead = bias_shape.rank() - 2;
    std::vector<uint32_t> bi_ext(out_lead, 1);
    for (uint32_t i = 0; i < bi_lead; ++i) {
        bi_ext[out_lead - bi_lead + i] = bias_shape[i];
    }
    std::vector<uint32_t> bi_raw_stride(out_lead, 1);
    for (int i = static_cast<int>(out_lead) - 2; i >= 0; --i) {
        bi_raw_stride[i] = bi_raw_stride[i + 1] * bi_ext[i + 1];
    }
    const uint32_t pad = kMaxBatchDims - batch_info.ndim;
    uint32_t compact = 0;
    for (uint32_t i = 0; i < out_lead; ++i) {
        if (batch_info.leading_shape[i] == 1) {
            continue;
        }
        strides[pad + compact] = (bi_ext[i] == 1) ? 0u : bi_raw_stride[i];
        ++compact;
    }
    return strides;
}

}  // namespace ttnn::operations::experimental::ozaki_matmul
