// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/types.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt_stl/reflection.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/shape/shape.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <tuple>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/system_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/const_utils.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/operations.hpp"
#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/ring_sdpa_fw/device/ring_sdpa_fw_device_operation.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_config.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_device_operation_types.hpp"
#include "ops/scaled_dot_product_attention.hpp"
#include "test_utils/mesh_utils.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "test_utils/relative_l2.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/repeat/repeat.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn_fixed/matmuls.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"
#include "xtensor/generators/xbuilder.hpp"

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

class SDPAForwardTest : public ::testing::Test {
protected:
    void SetUp() override {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(42);
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }
};

xt::xarray<float> generate_mask(const xt::xarray<float>& query) {
    auto shape = query.shape();
    size_t S = shape[2];
    // Create mask with shape (1, 1, S, S) - same mask for all batches/heads
    xt::xarray<float> mask = xt::zeros<float>({1UL, 1UL, S, S});

    for (size_t s = 0; s < S; ++s) {
        for (size_t w = 0; w <= s; ++w) {
            mask(0, 0, s, w) = 1.0F;  // causal mask - lower triangular part
        }
    }
    return mask;
}

// Split (B, 1, S, d)  -->  (B, H, S, d/H)
// Assumes: d % num_heads == 0
xt::xarray<float> split_heads(const xt::xarray<float>& input, std::uint32_t num_heads) {
    const std::size_t B = input.shape()[0];
    const std::size_t S = input.shape()[2];
    const std::size_t d = input.shape()[3];
    const std::size_t H = static_cast<std::size_t>(num_heads);
    const std::size_t Dh = d / H;

    xt::xarray<float> out = xt::xarray<float>::from_shape({B, H, S, Dh});
    std::fill(out.begin(), out.end(), 0.0f);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t in_base = h * Dh;  // slice in last dim
                for (std::size_t t = 0; t < Dh; ++t) {
                    out(b, h, s, t) = input(b, 0, s, in_base + t);
                }
            }
        }
    }
    return out;
}

// Fuse (B, H, S, Dh)  -->  (B, 1, S, H*Dh)
// Assumes: input.shape()[1] == num_heads
xt::xarray<float> fuse_heads(const xt::xarray<float>& heads, std::uint32_t num_heads) {
    const std::size_t B = heads.shape()[0];
    const std::size_t H = heads.shape()[1];  // should equal num_heads
    const std::size_t S = heads.shape()[2];
    const std::size_t Dh = heads.shape()[3];
    (void)num_heads;  // kept for symmetry with split; not used

    const std::size_t d = H * Dh;

    xt::xarray<float> out = xt::xarray<float>::from_shape({B, std::size_t(1), S, d});
    std::fill(out.begin(), out.end(), 0.0f);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t out_base = h * Dh;  // slice in last dim
                for (std::size_t t = 0; t < Dh; ++t) {
                    out(b, 0, s, out_base + t) = heads(b, h, s, t);
                }
            }
        }
    }
    return out;
}

// Naive reference SDPA with grouped KV (no validation).
// Inputs (physical):
//   Q: (B, 1, S, qD)
//   K: (B, 1, S, kvD)
//   V: (B, 1, S, kvD)
//   attn_mask: (B, 1, S, S)   // additive: 0 keep, large negative to mask
// Heads (passed in):
//   query_heads -> cast to q_heads
//   key_heads   -> cast to kv_heads
// Assumes: qD / q_heads == kvD / kv_heads
// Returns: (B, 1, S, qD)
xt::xarray<float> sdpa_grouped_naive(
    const xt::xarray<float>& Q,
    const xt::xarray<float>& K,
    const xt::xarray<float>& V,
    const xt::xarray<float>& attn_mask,
    std::uint32_t query_heads,
    std::uint32_t key_heads) {
    // local aliases with your preferred names
    const std::size_t q_heads = static_cast<std::size_t>(query_heads);
    const std::size_t kv_heads = static_cast<std::size_t>(key_heads);

    const std::size_t B = Q.shape()[0];
    const std::size_t S = Q.shape()[2];
    const std::size_t qD = Q.shape()[3];

    const std::size_t Dh_q = qD / q_heads;
    const std::size_t Dh = Dh_q;  // assume Dh_q == Dh_kv

    xt::xarray<float> Out = xt::xarray<float>::from_shape({B, std::size_t(1), S, qD});
    std::fill(Out.begin(), Out.end(), 0.0F);

    auto group_of_head = [&](std::size_t h) -> std::size_t {
        // contiguous block mapping
        return (h * kv_heads) / q_heads;
    };

    const float scale = 1.0F / std::sqrt(static_cast<float>(Dh));
    std::vector<float> scores_row(S);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < q_heads; ++h) {
            const std::size_t g = group_of_head(h);
            const std::size_t q_off = h * Dh;   // Q slice
            const std::size_t kv_off = g * Dh;  // KV slice

            for (std::size_t i = 0; i < S; ++i) {
                // scores_row[j] = (q_i · k_j) * scale + mask(i,j)
                float rmax = -INFINITY;
                for (std::size_t j = 0; j < S; ++j) {
                    float dot = 0.0f;
                    for (std::size_t t = 0; t < Dh; ++t) {
                        dot += Q(b, 0, i, q_off + t) * K(b, 0, j, kv_off + t);
                    }
                    const float m = attn_mask(0, 0, i, j);  // expected 0 or 1, mask is (1,1,S,S)
                    const float s = m * (dot * scale) + (m - 1.0F) * 1e9F;
                    // float s = dot * scale + attn_mask(b, 0, i, j);
                    scores_row[j] = s;
                    rmax = std::max(s, rmax);  // <- changed line
                }

                // softmax over j
                float denom = 0.0F;
                for (std::size_t j = 0; j < S; ++j) denom += std::exp(scores_row[j] - rmax);
                denom = std::max(denom, 1e-20F);

                // out_i[h] = sum_j softmax_ij * V[j]
                for (std::size_t t = 0; t < Dh; ++t) {
                    float acc = 0.0F;
                    for (std::size_t j = 0; j < S; ++j) {
                        float w = std::exp(scores_row[j] - rmax) / denom;
                        acc += w * V(b, 0, j, kv_off + t);
                    }
                    Out(b, 0, i, q_off + t) = acc;
                }
            }
        }
    }

    return Out;
}

// Extended version that also returns intermediate results (1/sum_exp)
// This version expects UNSPLIT tensors (B, 1, S, D) with head count parameters
std::pair<xt::xarray<float>, xt::xarray<float>> sdpa_grouped_naive_with_intermediates(
    const xt::xarray<float>& Q,
    const xt::xarray<float>& K,
    const xt::xarray<float>& V,
    const xt::xarray<float>& attn_mask,
    std::uint32_t query_heads,
    std::uint32_t key_heads) {
    // local aliases with your preferred names
    const std::size_t q_heads = static_cast<std::size_t>(query_heads);
    const std::size_t kv_heads = static_cast<std::size_t>(key_heads);

    const std::size_t B = Q.shape()[0];
    const std::size_t S = Q.shape()[2];
    const std::size_t qD = Q.shape()[3];

    const std::size_t Dh_q = qD / q_heads;
    const std::size_t Dh = Dh_q;  // assume Dh_q == Dh_kv

    xt::xarray<float> Out = xt::xarray<float>::from_shape({B, std::size_t(1), S, qD});
    std::fill(Out.begin(), Out.end(), 0.0F);

    // Intermediates: (B, q_heads, S, 1) - logsumexp per head per sequence position
    xt::xarray<float> Intermediates = xt::xarray<float>::from_shape({B, q_heads, S, std::size_t(1)});
    std::fill(Intermediates.begin(), Intermediates.end(), 0.0F);

    auto group_of_head = [&](std::size_t h) -> std::size_t {
        // contiguous block mapping
        return (h * kv_heads) / q_heads;
    };

    const float scale = 1.0F / std::sqrt(static_cast<float>(Dh));
    std::vector<float> scores_row(S);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < q_heads; ++h) {
            const std::size_t g = group_of_head(h);
            const std::size_t q_off = h * Dh;   // Q slice
            const std::size_t kv_off = g * Dh;  // KV slice

            for (std::size_t i = 0; i < S; ++i) {
                // scores_row[j] = (q_i · k_j) * scale + mask(i,j)
                float rmax = -INFINITY;
                for (std::size_t j = 0; j < S; ++j) {
                    float dot = 0.0f;
                    for (std::size_t t = 0; t < Dh; ++t) {
                        dot += Q(b, 0, i, q_off + t) * K(b, 0, j, kv_off + t);
                    }
                    const float m = attn_mask(0, 0, i, j);  // expected 0 or 1, mask is (1,1,S,S)
                    const float s = m * (dot * scale) + (m - 1.0F) * 1e9F;
                    scores_row[j] = s;
                    rmax = std::max(s, rmax);
                }

                // softmax over j
                float denom = 0.0F;
                for (std::size_t j = 0; j < S; ++j) denom += std::exp(scores_row[j] - rmax);
                denom = std::max(denom, 1e-20F);

                // Store intermediate: logsumexp = max + log(sum_exp)
                Intermediates(b, h, i, 0) = rmax + std::log(denom);

                // out_i[h] = sum_j softmax_ij * V[j]
                for (std::size_t t = 0; t < Dh; ++t) {
                    float acc = 0.0F;
                    for (std::size_t j = 0; j < S; ++j) {
                        float w = std::exp(scores_row[j] - rmax) / denom;
                        acc += w * V(b, 0, j, kv_off + t);
                    }
                    Out(b, 0, i, q_off + t) = acc;
                }
            }
        }
    }

    return std::make_pair(Out, Intermediates);
}

// New version that works with SPLIT-BY-HEADS tensors (B, H, S, D/H) and outputs SPLIT format (B, H, S, Dh)
std::pair<xt::xarray<float>, xt::xarray<float>> sdpa_split_heads_naive_with_intermediates(
    const xt::xarray<float>& Q_split,
    const xt::xarray<float>& K_split,
    const xt::xarray<float>& V_split,
    const xt::xarray<float>& attn_mask) {
    const std::size_t B = Q_split.shape()[0];
    const std::size_t q_heads = Q_split.shape()[1];
    const std::size_t kv_heads = K_split.shape()[1];
    const std::size_t S = Q_split.shape()[2];
    const std::size_t Dh_qk = Q_split.shape()[3];  // Q/K head dim (used for QK^T dot product)
    const std::size_t Dh_v = V_split.shape()[3];   // V head dim (can differ, determines output width)

    // Output in SPLIT format (B, H, S, Dh_v) - heads NOT fused, output width matches V
    xt::xarray<float> Out = xt::xarray<float>::from_shape({B, q_heads, S, Dh_v});
    std::fill(Out.begin(), Out.end(), 0.0F);

    // Intermediates: (B, q_heads, S, 32) - logsumexp at col 0, rest zero-padded
    constexpr std::size_t kIntermediateWidth = 32U;
    xt::xarray<float> Intermediates = xt::xarray<float>::from_shape({B, q_heads, S, kIntermediateWidth});
    std::fill(Intermediates.begin(), Intermediates.end(), 0.0F);

    auto group_of_head = [&](std::size_t h) -> std::size_t {
        // contiguous block mapping for grouped KV
        return (h * kv_heads) / q_heads;
    };

    const float scale = 1.0F / std::sqrt(static_cast<float>(Dh_qk));
    std::vector<float> scores_row(S);
    std::vector<float> exp_row(S);
    std::vector<float> out_row(Dh_v);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < q_heads; ++h) {
            const std::size_t g = group_of_head(h);

            for (std::size_t i = 0; i < S; ++i) {
                // scores_row[j] = (q_i · k_j) * scale + mask(i,j)
                float rmax = -INFINITY;
                for (std::size_t j = 0; j < S; ++j) {
                    float dot = 0.0f;
                    for (std::size_t t = 0; t < Dh_qk; ++t) {
                        dot += Q_split(b, h, i, t) * K_split(b, g, j, t);
                    }
                    const float m = attn_mask(0, 0, i, j);  // expected 0 or 1, mask is (1,1,S,S)
                    const float s = m * (dot * scale) + (m - 1.0F) * 1e9F;
                    scores_row[j] = s;
                    rmax = std::max(s, rmax);
                }

                // softmax over j
                float denom = 0.0F;
                for (std::size_t j = 0; j < S; ++j) {
                    exp_row[j] = std::exp(scores_row[j] - rmax);
                    denom += exp_row[j];
                }
                denom = std::max(denom, 1e-20F);

                // Store intermediate: logsumexp = max + log(sum_exp)
                Intermediates(b, h, i, 0) = rmax + std::log(denom);

                // out_i[h] = sum_j softmax_ij * V[j] - store in SPLIT format (B, H, S, Dh_v). Each weight is
                // computed once per row rather than once per output feature; every feature still sums over j
                // in order, so the output is the same.
                std::fill(out_row.begin(), out_row.end(), 0.0F);
                for (std::size_t j = 0; j < S; ++j) {
                    const float w = exp_row[j] / denom;
                    for (std::size_t t = 0; t < Dh_v; ++t) {
                        out_row[t] += w * V_split(b, g, j, t);
                    }
                }
                for (std::size_t t = 0; t < Dh_v; ++t) {
                    Out(b, h, i, t) = out_row[t];
                }
            }
        }
    }

    return std::make_pair(Out, Intermediates);
}

float compute_mse(const xt::xarray<float>& expected, const xt::xarray<float>& result) {
    assert(result.shape() == expected.shape());
    xt::xarray<float> diff = expected - result;
    float mse = xt::mean(xt::square(diff))();
    return mse;
}

// Wrapper around matmul to handle sharing of KV heads across groups of query
// heads.
// For e.g. Q @ V, there are two cases:
// - G == H: (B, H, S, S) x (B, H, S, V) -> (B, H, S, V)
// - G != H:
//    - In this case value has shape (B,G,S,V):
//      1. Reshape attention_weights to (B*G, H/G, S, S).
//      2. Reshape value to (B*G, 1, S, V).
//      3. Manually broadcast values over groupsize.
//      4. Matmul.
//      5. Reshape the result to (B, H, S, V).
//   - Summary of intermediate shapes:
//     (B*G, H/G, S, S) x (B*G, 1, S, V) -> (B*G, H/G, S, V) -> (B, H, S, V)
ttnn::Tensor group_shared_matmul(
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& kv_tensor,
    bool transpose_a = false,
    bool transpose_b = false) {
    using namespace ttml;
    auto [batch_num, heads, seq_len, embedding_dim] = query_tensor.logical_shape().to_array_4D();
    auto [batch_num_v, groups, seq_len_v, embedding_dim_v] = kv_tensor.logical_shape().to_array_4D();
    if (batch_num != batch_num_v) {
        throw std::invalid_argument(fmt::format(
            "query_tensor and kv_tensor must have the same batch size, got shapes {} and {} respectively",
            query_tensor.logical_shape(),
            kv_tensor.logical_shape()));
    }
    if (heads == groups) {
        // no broadcasting needed
        return ttnn_fixed::matmul(query_tensor, kv_tensor, transpose_a, transpose_b);
    }
    // result will have shape (batch_num, heads, M, N)
    // we determine M,N based on the transpose options
    auto M = transpose_a ? embedding_dim : seq_len;
    auto N = transpose_b ? seq_len_v : embedding_dim_v;

    // - G != H:
    //   bcast kv_tensor to groups in query_tensor then reshape back to query_tensor_shape:
    //   (B*G,H/G,M,E) x (B*G, 1, E,N) -> (B*G, H/G, M, N) -> (B, H, M, N)
    auto query_tensor_grouped =
        ttnn::reshape(query_tensor, ttnn::Shape{batch_num * groups, heads / groups, seq_len, embedding_dim});
    auto kv_tensor_batched = ttnn::reshape(kv_tensor, ttnn::Shape{batch_num * groups, 1U, seq_len_v, embedding_dim_v});

    // repeat kv_tensor to group size for each group (manual bcast)
    ttnn::Tensor kv_tensor_repeated = ttnn::repeat(kv_tensor_batched, ttnn::Shape{1U, heads / groups, 1U, 1U});
    auto bcasted_mm = ttnn_fixed::matmul(query_tensor_grouped, kv_tensor_repeated, transpose_a, transpose_b);
    auto reshaped_mm = ttnn::reshape(bcasted_mm, ttnn::Shape{batch_num, heads, M, N});
    return reshaped_mm;
}

// Round every element to the nearest bf16 (ties to even), which is what from_xtensor does on upload.
// Host references built from a rounded gate see exactly the gate the kernel sees.
xt::xarray<float> round_to_bf16(xt::xarray<float> values) {
    for (auto& v : values) {
        v = static_cast<float>(bfloat16(v));
    }
    return values;
}

// Reference gating: out * sigmoid(gate), elementwise. Both tensors are (B, H, S, Dh_v).
xt::xarray<float> apply_gate_reference(const xt::xarray<float>& out, const xt::xarray<float>& gate) {
    assert(out.shape() == gate.shape());
    xt::xarray<float> sig = 1.0F / (1.0F + xt::exp(-gate));
    return out * sig;
}

std::vector<ttnn::Tensor> composite_sdpa_fw(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const std::optional<ttnn::Tensor>& attn_mask,
    const std::optional<ttnn::Tensor>& gate = std::nullopt) {
    // std::vector<ttnn::Tensor> result;
    // result.reserve(2U);  // one for output, one for intermediate if needed

    using namespace ttml;
    auto [batch_num, heads, seq_len, embedding_dim] = query.logical_shape().to_array_4D();

    const float scale = 1.0F / std::sqrt(static_cast<float>(embedding_dim));
    constexpr auto none = ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam>{};
    auto q_scaled = ttnn::multiply(query, scale, std::nullopt, std::nullopt, std::nullopt, none, none, none);
    ttnn::Tensor qk_scaled = group_shared_matmul(q_scaled, key, /*transpose_a=*/false, /*transpose_b=*/true);

    // σQ @ K
    if (attn_mask.has_value()) {
        ttnn::Tensor mask_tensor = attn_mask.value();
        qk_scaled = ttnn::add(
            ttnn::multiply(mask_tensor, qk_scaled, std::nullopt, std::nullopt, std::nullopt, none, none, none),
            ttnn::multiply(
                ttnn::subtract(mask_tensor, 1.F, std::nullopt, std::nullopt, std::nullopt, none, none, none),
                1e9F,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                none,
                none,
                none),
            std::nullopt,
            std::nullopt,
            std::nullopt,
            none,
            none,
            none);
    }

    // Calculate intermediate results to test against kernel implementation
    auto max_value = ttnn::max(qk_scaled, /* dim */ 3, /* keepdim */ true);  // (B, H, S, 1)
    auto qk_scaled_sub_max = ttnn::subtract(qk_scaled, max_value);
    auto exp_qk_scaled = ttnn::exp(qk_scaled_sub_max);
    auto sum_exp = ttnn::sum(exp_qk_scaled, /* dim */ 3, /* keepdim */ true);

    // Build intermediates tensor with shape (B, H, S, 32)
    // Format: logsumexp = max + log(sum_exp) at col 0, rest zero-padded
    auto* device = query.device();
    auto lse = ttnn::add(max_value, ttnn::log(sum_exp));  // (B, H, S, 1)
    auto padded_zeros = core::zeros(ttnn::Shape{batch_num, heads, seq_len, 31U}, device, lse.dtype());
    auto intermediates = ttnn::concat(std::vector<ttnn::Tensor>{lse, padded_zeros}, 3);

    auto attention_weights = ttml::metal::softmax(qk_scaled, /* axis */ 3);

    auto attention_qkv = group_shared_matmul(attention_weights, value, /*transpose_a=*/false, /*transpose_b=*/false);

    // Optional output gating: out = out * sigmoid(gate). Gate is (B, H, S, Dh_v), same as the output.
    if (gate.has_value()) {
        auto sig_gate = ttnn::sigmoid(gate.value());
        attention_qkv =
            ttnn::multiply(attention_qkv, sig_gate, std::nullopt, std::nullopt, std::nullopt, none, none, none);
    }
    return {attention_qkv, intermediates};
}

// Host Q, K and V for the split tests that drive metal::sdpa_fw directly. V is in [0, 1] with the early
// keys near 0.1 and the late ones near 0.9 -- the ramp expect_split_matches_unsplit needs, which
// run_sdpa_test builds from value_min / value_max / value_key_ramp for the tests that go through it. The
// three tensors take seed, seed + 1 and seed + 2, so equal shapes do not come out identical.
struct SplitHostInputs {
    xt::xarray<float> query, key, value;
};

SplitHostInputs split_host_inputs(const std::array<std::size_t, 4>& shape, uint32_t seed) {
    xt::xarray<float> value = ttml::test_utils::make_uniform_xarray<float>(shape, 0.0F, 0.25F, seed + 2U);
    for (std::size_t s = 0; s < shape[2]; ++s) {
        xt::view(value, xt::all(), xt::all(), s, xt::all()) += 0.75F * static_cast<float>(s) / shape[2];
    }
    return SplitHostInputs{
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed)),
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 1U)),
        round_to_bf16(value)};
}

// The same three on device.
struct SplitDeviceInputs {
    ttnn::Tensor query, key, value;
};

SplitDeviceInputs on_device(const SplitHostInputs& host) {
    auto* device = &ttml::autograd::ctx().get_device();
    return SplitDeviceInputs{
        ttml::core::from_xtensor(host.query, device),
        ttml::core::from_xtensor(host.key, device),
        ttml::core::from_xtensor(host.value, device)};
}

// One causal launch of cfg on those inputs, output as an xarray.
xt::xarray<float> run_causal_split(
    const ttml::metal::SDPAForwardProgramConfig& cfg, const SplitDeviceInputs& in, bool return_intermediates = false) {
    return ttml::core::to_xtensor(ttml::metal::sdpa_fw(
                                      in.query,
                                      in.key,
                                      in.value,
                                      ttml::metal::AttentionMaskType::Causal,
                                      std::nullopt,
                                      0.0F,
                                      return_intermediates,
                                      std::nullopt,
                                      cfg)[0]
                                      .value());
}

struct SDPATestConfig {
    uint32_t batch_size;
    uint32_t sequence_length;
    uint32_t query_dim;
    uint32_t key_value_dim;
    uint32_t value_dim =
        0U;  // 0 means same as key_value_dim (for backward compat); total V dim = num_key_heads * head_dim_v
    uint32_t num_query_heads;
    uint32_t num_key_heads;
    ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal;  // default: causal mask
    // Optional output gate: when true a gate tensor of shape (B, num_query_heads, S, head_dim_v) is generated,
    // passed to the kernel, and the expected output becomes sdpa(Q,K,V) * sigmoid(gate).
    bool use_gate = false;
    float gate_min = -4.0F;  // sigmoid(-4) ~ 0.018
    float gate_max = 4.0F;   // sigmoid(+4) ~ 0.982
    // With the gate, also run the kernel ungated at the same chunking and hold the gated output to ungated *
    // sigmoid(gate). The chunk-knob sweeps turn it off: the GateTest rows check the gate step that way, and
    // the float reference checks every gated run, so there it only cost a compile of the ungated kernels.
    bool check_gate_against_ungated = true;
    // V's range. Zero-mean values make the late (long) rows average out to ~0, where an absolute
    // tolerance hides relative errors; the split tests use positive values so every output is well above 0.
    float value_min = -1.0F;
    float value_max = 1.0F;
    // Added to V along the sequence: value_key_ramp * s / S for key position s. Uniform V gives every K/V
    // range the same mean, so an output can not tell how a merger weighted its partials against each other;
    // a ramp makes the partials' means differ and the split-vs-unsplit output check see a mis-weighting.
    float value_key_ramp = 0.0F;
    float dropout_prob = 0.0F;
    // 0 = program factory default.
    ttml::metal::SDPAForwardProgramConfig program_config{};
    bool return_intermediates = true;
    // false: run the kernel and hand back its output, with no composite or float reference built and no
    // check against them. For an arm that exists only to be compared with another run of the same inputs
    // (run_split_vs_unsplit's uncut arm), where the references cost more than the device runs and their
    // own drift is tracked elsewhere.
    bool check_against_references = true;
    // false: hold the kernel to the float reference only, without building the composite. The composite is
    // ttnn ops on this shape, so every new shape compiles their kernels; run_split_vs_unsplit turns it off
    // because its split arm is also held to the uncut kernel, far tighter than the composite's tolerance.
    bool check_against_composite = true;
    std::optional<uint32_t> seed;  // input RNG seed; unset = fresh from the context generator
    float result_atol = 2e-2F;
    float result_rtol = 2e-2F;
    float intermediate_atol = 2e-2F;
    float intermediate_rtol = 2e-2F;
    std::string test_name = "SDPA Test";
};

// Two schedules place the same units on the same cores in the same order: the runs then fold the same
// partials in the same order, which is what lets two runs of the same inputs be compared bit for bit.
bool same_units(
    const ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule& a,
    const ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule& b) {
    if (a.per_core.size() != b.per_core.size() || a.num_slots != b.num_slots) {
        return false;
    }
    for (std::size_t core = 0; core < a.per_core.size(); ++core) {
        if (a.per_core[core].size() != b.per_core[core].size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.per_core[core].size(); ++i) {
            const auto& x = a.per_core[core][i];
            const auto& y = b.per_core[core][i];
            if (std::tie(x.item, x.role, x.num_items, x.step_begin, x.step_end, x.num_partials, x.slot) !=
                std::tie(y.item, y.role, y.num_items, y.step_begin, y.step_end, y.num_partials, y.slot)) {
                return false;
            }
        }
    }
    return true;
}

// kernel_output / kernel_lse, when given, receive the kernel's output and logsumexp so callers can compare
// runs with each other; reference_lse the float reference's logsumexp. keep_alive receives the device inputs
// (Q, K, V, the mask tensor if any), so a caller can hold them past the call and force the next call's
// inputs to other addresses.
void run_sdpa_test(
    const SDPATestConfig& config,
    xt::xarray<float>* kernel_output = nullptr,
    xt::xarray<float>* kernel_lse = nullptr,
    xt::xarray<float>* reference_lse = nullptr,
    std::vector<ttnn::Tensor>* keep_alive = nullptr) {
    using namespace ttml;

    ASSERT_GT(config.num_query_heads, 0U) << "num_query_heads must be greater than zero";
    ASSERT_GT(config.num_key_heads, 0U) << "num_key_heads must be greater than zero";
    const uint32_t effective_value_dim = config.value_dim > 0 ? config.value_dim : config.key_value_dim;
    ASSERT_EQ(config.query_dim % config.num_query_heads, 0U) << "query_dim must be divisible by num_query_heads";
    ASSERT_EQ(config.key_value_dim % config.num_key_heads, 0U) << "key_value_dim must be divisible by num_key_heads";
    ASSERT_EQ(effective_value_dim % config.num_key_heads, 0U) << "value_dim must be divisible by num_key_heads";

    // Generate already split-by-heads tensors directly
    const uint32_t head_dim_q = config.query_dim / config.num_query_heads;
    const uint32_t head_dim_kv = config.key_value_dim / config.num_key_heads;
    const uint32_t head_dim_v = effective_value_dim / config.num_key_heads;

    const uint32_t seed = config.seed.has_value() ? config.seed.value() : ttml::autograd::ctx().get_generator()();

    const std::array<std::size_t, 4> query_shape{
        config.batch_size, config.num_query_heads, config.sequence_length, head_dim_q};
    const std::array<std::size_t, 4> kv_shape{
        config.batch_size, config.num_key_heads, config.sequence_length, head_dim_kv};

    // Each input gets its own seed (the same seed on equal shapes would make Q, K and V identical), and
    // is rounded to bf16 up front so the references see exactly what the device sees.
    xt::xarray<float> query_tensor =
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(query_shape, -1.0F, 1.0F, seed));

    xt::xarray<float> key_tensor =
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(kv_shape, -1.0F, 1.0F, seed + 1U));

    const std::array<std::size_t, 4> value_shape{
        config.batch_size, config.num_key_heads, config.sequence_length, head_dim_v};
    xt::xarray<float> value_tensor =
        ttml::test_utils::make_uniform_xarray<float>(value_shape, config.value_min, config.value_max, seed + 2U);
    if (config.value_key_ramp != 0.0F) {
        for (std::size_t s = 0; s < config.sequence_length; ++s) {
            xt::view(value_tensor, xt::all(), xt::all(), s, xt::all()) +=
                config.value_key_ramp * static_cast<float>(s) / static_cast<float>(config.sequence_length);
        }
    }
    value_tensor = round_to_bf16(value_tensor);

    // Optional gate: (B, num_query_heads, S, head_dim_v) - same shape as the kernel output.
    std::optional<xt::xarray<float>> gate_tensor;
    if (config.use_gate) {
        const std::array<std::size_t, 4> gate_shape{
            config.batch_size, config.num_query_heads, config.sequence_length, head_dim_v};
        gate_tensor = round_to_bf16(
            ttml::test_utils::make_uniform_xarray<float>(gate_shape, config.gate_min, config.gate_max, seed + 3U));
    }

    // Create attention mask in kernel-expected format (1, 1, S, S) - broadcasted across batches/heads.
    // For None the kernel computes unmasked attention, so the reference mask must keep
    // every position (all-ones) instead of the causal pattern.
    xt::xarray<float> attn_mask_tensor;
    if (config.mask_type == ttml::metal::AttentionMaskType::None) {
        const auto seq = static_cast<std::size_t>(config.sequence_length);
        attn_mask_tensor = xt::ones<float>({1UL, 1UL, seq, seq});
    } else {
        attn_mask_tensor = generate_mask(query_tensor);
    }

    // Convert to device tensors
    auto query = core::from_xtensor(query_tensor, &autograd::ctx().get_device());
    auto key = core::from_xtensor(key_tensor, &autograd::ctx().get_device());
    auto value = core::from_xtensor(value_tensor, &autograd::ctx().get_device());
    const bool return_intermediates = config.return_intermediates;

    // For Causal mask_type: kernel generates mask on-the-fly, we pass std::nullopt
    // For Arbitrary mask_type: we pass attn_mask tensor to kernel
    // For None mask_type: no mask at all
    std::optional<ttnn::Tensor> kernel_mask = std::nullopt;
    if (config.mask_type == ttml::metal::AttentionMaskType::Arbitrary) {
        kernel_mask = core::from_xtensor(attn_mask_tensor, &autograd::ctx().get_device());
    }

    std::optional<ttnn::Tensor> kernel_gate = std::nullopt;
    if (gate_tensor.has_value()) {
        kernel_gate = core::from_xtensor(gate_tensor.value(), &autograd::ctx().get_device());
    }
    if (keep_alive != nullptr) {
        keep_alive->assign({query, key, value});
        if (kernel_mask.has_value()) {
            keep_alive->push_back(kernel_mask.value());
        }
    }

    // Run SDPA kernel with new interface - this is our reference implementation
    auto result = ttml::metal::sdpa_fw(
        query,
        key,
        value,
        config.mask_type,
        kernel_mask,
        config.dropout_prob,
        return_intermediates,
        kernel_gate,
        config.program_config);
    xt::xarray<float> result_xtensor =
        core::to_xtensor(result[0].value());  // Kernel returns (B, H, S, D) - heads NOT fused
    if (kernel_output != nullptr) {
        *kernel_output = result_xtensor;
    }
    xt::xarray<float> interm_xtensor;
    if (return_intermediates) {
        ASSERT_TRUE(result[1].has_value()) << "intermediates requested but not returned in " << config.test_name;
        interm_xtensor = core::to_xtensor(result[1].value());
        if (kernel_lse != nullptr) {
            *kernel_lse = interm_xtensor;
        }
    } else {
        ASSERT_FALSE(result[1].has_value()) << "intermediates returned although not requested in " << config.test_name;
    }

    if (!config.check_against_references) {
        return;
    }

    // Run composite SDPA implementation with split tensors - output is (B, H, S, D)
    // Composite always needs the mask tensor for comparison (even when kernel generates it on-the-fly)
    xt::xarray<float> composite_result_xtensor;
    xt::xarray<float> composite_interm_xtensor;
    if (config.check_against_composite) {
        auto attn_mask_device = core::from_xtensor(attn_mask_tensor, &autograd::ctx().get_device());
        auto composite_result_split = composite_sdpa_fw(query, key, value, attn_mask_device, kernel_gate);
        composite_result_xtensor = core::to_xtensor(composite_result_split[0]);  // Already (B, H, S, D)
        composite_interm_xtensor = core::to_xtensor(composite_result_split[1]);
    }

    // Run float reference implementation with split tensors - now outputs (B, H, S, D) format
    auto [float_result, float_intermediates] =
        sdpa_split_heads_naive_with_intermediates(query_tensor, key_tensor, value_tensor, attn_mask_tensor);
    if (gate_tensor.has_value()) {
        float_result = apply_gate_reference(float_result, gate_tensor.value());
    }

    // Gate-specific checks against the kernel's own ungated output. These do not depend on the composite or
    // float references, so they isolate the gating step from the rest of the attention math. The gate step is
    // one fp32 multiply and one bf16 rounding, so with the gate already rounded to bf16 on the host the result
    // must land within ~2 bf16 ULP of ungated * sigmoid(gate): rtol 8e-3 covers 2 ULP of the mantissa and atol
    // 1e-4 only absorbs values that underflow bf16 resolution around zero.
    if (gate_tensor.has_value() && config.check_gate_against_ungated) {
        constexpr float kGateAtol = 1e-4F;
        constexpr float kGateRtol = 8e-3F;
        // The gate CB takes L1, so the gated run may resolve different chunks than an ungated run would.
        // Reproduce the gated run's pick and pin the ungated run to it: both must use the same numerics.
        auto* device = &autograd::ctx().get_device();
        const uint64_t l1_budget_bytes = ttml::metal::available_l1_bytes(*device);
        const auto grid = device->compute_with_storage_grid_size();
        const auto plan_of = [&](const ttml::metal::SDPAForwardProgramConfig& knobs, bool has_gate) {
            return ttml::metal::ops::sdpa_fw::device::resolve_plan(
                knobs,
                ttml::metal::ops::sdpa_fw::device::shape_of(
                    query, key, value, config.mask_type, has_gate, return_intermediates),
                l1_budget_bytes,
                grid.x * grid.y);
        };
        const auto gated_plan = plan_of(config.program_config, /* has_gate */ true);
        const auto picked = gated_plan.chunks;
        const ttml::metal::SDPAForwardProgramConfig pinned{
            .q_chunk_size = picked.Sq_chunk_t * 32U,
            .k_chunk_size = picked.Sk_chunk_t * 32U,
            .heads_per_item = picked.heads_per_item,
            .max_pieces = config.program_config.max_pieces,  // same schedule too: the merge order is part of
            .num_cores = config.program_config.num_cores,    // the numerics the two runs must share
            .causal_pairs = config.program_config.causal_pairs};
        // Pinning the knobs does not pin the cut: item_fixed_us() counts the gate's reads, so the gated
        // run's items are dearer and the fair share they are cut against moves with the gate. Both runs
        // keep the same chunking, but one may cut an item the other leaves whole, and then the two fold
        // different partials and check (2) below is not the kernel's to pass.
        const bool same_schedule = same_units(gated_plan.schedule, plan_of(pinned, /* has_gate */ false).schedule);
        EXPECT_TRUE(same_schedule)
            << "The gated and ungated runs of " << config.test_name
            << " schedule different units, so their merge orders differ. Pin max_pieces = 1 on this config, "
               "or pick knobs whose two schedules agree.";
        auto ungated = ttml::metal::sdpa_fw(
            query,
            key,
            value,
            config.mask_type,
            kernel_mask,
            config.dropout_prob,
            return_intermediates,
            std::nullopt,
            pinned);
        xt::xarray<float> ungated_xtensor = core::to_xtensor(ungated[0].value());

        ASSERT_EQ(result_xtensor.shape(), ungated_xtensor.shape())
            << "Gated and ungated kernel outputs must have the same shape in " << config.test_name;

        // (1) gated == ungated * sigmoid(gate)
        xt::xarray<float> expected_from_ungated = apply_gate_reference(ungated_xtensor, gate_tensor.value());
        EXPECT_TRUE(xt::allclose(result_xtensor, expected_from_ungated, kGateRtol, kGateAtol))
            << "Gated kernel output != ungated kernel output * sigmoid(gate) in " << config.test_name
            << " (MSE: " << compute_mse(expected_from_ungated, result_xtensor) << ")";

        // (2) the logsumexp is packed before the gate path runs, so it must be bit-identical -- while the
        // two runs fold the same partials in the same order, which same_schedule is.
        if (return_intermediates && same_schedule) {
            EXPECT_TRUE(xt::all(xt::equal(interm_xtensor, core::to_xtensor(ungated[1].value()))))
                << "Gate changed the intermediates (logsumexp) in " << config.test_name;
        }
    }

    // All results are now in split format (B, H, S, D) - heads NOT fused
    // Shape validation - all should be in split format (B, H, S, D)
    ASSERT_EQ(result_xtensor.shape(), float_result.shape()) << "Kernel result shape mismatch in " << config.test_name;
    if (return_intermediates) {
        ASSERT_EQ(interm_xtensor.shape(), float_intermediates.shape())
            << "Intermediate shape mismatch in " << config.test_name;
        // The logsumexp is ~log(S), so the relative tolerance below is blind to its absolute error: print it.
        fmt::print(
            "{}: logsumexp max abs gap vs float reference {:.3e}\n",
            config.test_name,
            xt::amax(xt::abs(interm_xtensor - float_intermediates))());
        if (reference_lse != nullptr) {
            *reference_lse = float_intermediates;
        }
    }

    const float mse_kernel_vs_float = compute_mse(result_xtensor, float_result);

    // Scale checks against the float reference. The elementwise tolerances cannot see a uniform few-percent
    // error (a 4% scale error on |O| <= 1 passes atol + rtol 2e-2; a 10% error in the softmax sum moves the
    // LSE by 0.1, inside its bound at |LSE| ~ 4), and the cross-chunking check only catches chunking-dependent
    // bugs. relative_l2 of O is sensitive to a uniform scale error, and the LSE (which the backward consumes
    // directly) gets an absolute bound. Both bounds are measured: the suite's largest values on p150b are
    // 0.0049 for relative_l2 (median 0.002) and 0.0146 for the LSE, with a margin for other inputs.
    {
        constexpr float kRelativeL2Bound = 1e-2F;
        constexpr float kLseAbsBound = 3e-2F;
        const float rel_l2 = ttml::test_utils::relative_l2(result_xtensor, float_result);
        EXPECT_LT(rel_l2, kRelativeL2Bound) << "relative L2 against the float reference in " << config.test_name;
        if (return_intermediates) {
            const float lse_abs = xt::amax(xt::abs(interm_xtensor - float_intermediates))();
            EXPECT_LT(lse_abs, kLseAbsBound) << "LSE against the float reference in " << config.test_name;
        }
    }

    if (!config.check_against_composite) {
        EXPECT_TRUE(xt::allclose(result_xtensor, float_result, config.result_atol, config.result_rtol))
            << "Kernel vs Float result comparison failed in " << config.test_name << " (MSE: " << mse_kernel_vs_float
            << ")";
        if (return_intermediates) {
            EXPECT_TRUE(
                xt::allclose(interm_xtensor, float_intermediates, config.intermediate_atol, config.intermediate_rtol))
                << "Intermediate result comparison failed in " << config.test_name;
        }
        return;
    }
    ASSERT_EQ(composite_result_xtensor.shape(), float_result.shape())
        << "Composite result shape mismatch in " << config.test_name;
    const float mse_kernel_vs_composite = compute_mse(result_xtensor, composite_result_xtensor);
    const float mse_composite_vs_float = compute_mse(composite_result_xtensor, float_result);
    const float mse_kernel_vs_composite_interm =
        return_intermediates ? compute_mse(interm_xtensor, composite_interm_xtensor) : 0.0F;

    // Primary validation: Kernel vs Composite (most reliable - both use same implementation approach)
    EXPECT_TRUE(xt::allclose(result_xtensor, composite_result_xtensor, config.result_atol, config.result_rtol))
        << "Kernel vs Composite comparison failed in " << config.test_name << " (MSE: " << mse_kernel_vs_composite
        << ")";

    // Secondary validation: Compare with float reference (may have numerical precision differences)
    bool float_impl_reliable =
        xt::allclose(composite_result_xtensor, float_result, config.result_atol * 10, config.result_rtol * 10);

    if (float_impl_reliable) {
        // Float implementation seems reliable, use normal tolerances
        EXPECT_TRUE(xt::allclose(result_xtensor, float_result, config.result_atol, config.result_rtol))
            << "Kernel vs Float result comparison failed in " << config.test_name << " (MSE: " << mse_kernel_vs_float
            << ")";

        EXPECT_TRUE(xt::allclose(composite_result_xtensor, float_result, config.result_atol, config.result_rtol))
            << "Composite vs Float result comparison failed in " << config.test_name
            << " (MSE: " << mse_composite_vs_float << ")";

        if (return_intermediates) {
            EXPECT_TRUE(
                xt::allclose(interm_xtensor, float_intermediates, config.intermediate_atol, config.intermediate_rtol))
                << "Intermediate result comparison failed in " << config.test_name;
        }
    } else if (return_intermediates) {
        // Float implementation unreliable, compare intermediates between kernel and composite instead
        EXPECT_TRUE(
            xt::allclose(interm_xtensor, composite_interm_xtensor, config.intermediate_atol, config.intermediate_rtol))
            << "Kernel vs Composite intermediate result comparison failed in " << config.test_name
            << " (MSE: " << mse_kernel_vs_composite_interm << ")";
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_SmallBatch) {
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "SmallBatch_2H_2KV"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_SingleHead) {
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "SingleHead_1H_1KV"};
    run_sdpa_test(config);
}

// =============================================================================
// CAUSAL MASK TESTS - Testing on-the-fly causal mask generation
// =============================================================================

TEST_F(SDPAForwardTest, SDPAForwardTest_CausalMask_Small) {
    // Simple causal mask test with small shapes
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "CausalMask_Small_2H"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_CausalMask_SingleHead) {
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "CausalMask_SingleHead"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_CausalMask_SingleTile) {
    // Single tile test (32 seq len = 1 tile row) - everything on one core, simplest case
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 32U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "CausalMask_SingleTile"};
    run_sdpa_test(config);
}

// Re-enabled: was disabled under https://github.com/tenstorrent/tt-metal/issues/46121 (non-deterministic
// accuracy failures across several tt-train tests, no root cause yet); passes on this kernel.
TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_CausalMask_MHA_Batch4_Seq256) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Multi-head attention with equal query and KV heads (standard MHA)
    // batch=4, seq=256 (8 tile rows), 6 heads with 128 dim per head
    SDPATestConfig config{
        .batch_size = 4U,
        .sequence_length = 256U,
        .query_dim = 768U,  // 6 heads * 128 dim per head
        .key_value_dim = 768U,
        .num_query_heads = 6U,
        .num_key_heads = 6U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "CausalMask_MHA_4B_256S_6H"};
    run_sdpa_test(config);
}

// Re-enabled: was disabled under https://github.com/tenstorrent/tt-metal/issues/46121 (non-deterministic
// accuracy failures across several tt-train tests, no root cause yet); passes on this kernel.
TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_CausalMask_GQA_Batch16_Seq512) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Grouped Query Attention with different query and KV heads
    // batch=16, seq=512 (16 tile rows), 8 query heads, 4 KV heads (2:1 ratio)
    SDPATestConfig config{
        .batch_size = 16U,
        .sequence_length = 512U,
        .query_dim = 1024U,     // 8 heads * 128 dim per head
        .key_value_dim = 512U,  // 4 heads * 128 dim per head
        .num_query_heads = 8U,
        .num_key_heads = 4U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "CausalMask_GQA_16B_512S_8Q_4KV"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_SmallBatch_2Heads_1Group) {
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 64U,
        .num_query_heads = 2U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "SmallBatch_2H_1KV_Grouped"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_SmallBatch_12Heads_6Group) {
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 1024U,
        .query_dim = 768U,
        .key_value_dim = 384U,
        .num_query_heads = 12U,
        .num_key_heads = 6U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "SmallBatch_12H_6KV_Grouped"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_Batch_12Heads_6Group) {
    SDPATestConfig config{
        .batch_size = 16U,
        .sequence_length = 1024U,
        .query_dim = 768U,
        .key_value_dim = 384U,
        .num_query_heads = 12U,
        .num_key_heads = 6U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "Batch_16B_12H_6KV_Production"};
    run_sdpa_test(config);
}

// =============================================================================
// VALIDATION TESTS - Testing Error Conditions and Edge Cases
// =============================================================================

// Re-enabled: was disabled under https://github.com/tenstorrent/tt-metal/issues/46121 (non-deterministic
// accuracy failures across several tt-train tests, no root cause yet); passes on this kernel.
TEST_F(SDPAForwardTest, NIGHTLY_ValidationTest_EdgeCaseDimensions) {
    using namespace ttml;

    // Test Case 1: Minimum viable dimensions
    {
        SDPATestConfig config{
            .batch_size = 1U,
            .sequence_length = 32U,  // Minimum tile size
            .query_dim = 32U,        // Minimum tile size
            .key_value_dim = 32U,
            .num_query_heads = 1U,
            .num_key_heads = 1U,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
            .test_name = "EdgeCase_MinDimensions"};

        EXPECT_NO_THROW({ run_sdpa_test(config); }) << "Should handle minimum tile dimensions correctly";
    }

    // Test Case 2: Single head configuration
    {
        SDPATestConfig config{
            .batch_size = 1U,
            .sequence_length = 128U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .num_query_heads = 1U,
            .num_key_heads = 1U,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
            .test_name = "EdgeCase_SingleHead"};

        EXPECT_NO_THROW({ run_sdpa_test(config); }) << "Should handle single head attention correctly";
    }

    // Test Case 3: Progressive grouping ratios
    {
        SDPATestConfig config{
            .batch_size = 1U,
            .sequence_length = 128U,
            .query_dim = 128U,     // 4 heads * 32 dim per head
            .key_value_dim = 32U,  // 1 head * 32 dim per head
            .num_query_heads = 4U,
            .num_key_heads = 1U,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
            .test_name = "EdgeCase_Grouping_4to1"};

        EXPECT_NO_THROW({ run_sdpa_test(config); }) << "Should handle 4:1 grouping ratio correctly";
    }

    {
        SDPATestConfig config{
            .batch_size = 1U,
            .sequence_length = 128U,
            .query_dim = 256U,     // 8 heads * 32 dim per head
            .key_value_dim = 32U,  // 1 head * 32 dim per head
            .num_query_heads = 8U,
            .num_key_heads = 1U,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
            .test_name = "EdgeCase_MaxGrouping_8to1"};

        EXPECT_NO_THROW({ run_sdpa_test(config); }) << "Should handle 8:1 grouping ratio correctly";
    }
}

TEST_F(SDPAForwardTest, ValidationTest_IntermediateReturnModes) {
    using namespace ttml;

    const uint32_t B = 1U, S = 128U, d = 64U;

    // Create split-by-heads tensors for the new interface
    const uint32_t num_heads = 2U;
    const uint32_t head_dim = d / num_heads;

    auto& rng = ttml::autograd::ctx().get_generator();
    uint32_t seed = rng();

    const std::array<std::size_t, 4> split_shape{B, num_heads, S, head_dim};

    xt::xarray<float> query_tensor = ttml::test_utils::make_uniform_xarray<float>(split_shape, -1.0F, 1.0F, seed);

    xt::xarray<float> key_tensor = ttml::test_utils::make_uniform_xarray<float>(split_shape, -1.0F, 1.0F, seed);

    xt::xarray<float> value_tensor = ttml::test_utils::make_uniform_xarray<float>(split_shape, -1.0F, 1.0F, seed);

    // Create attention mask in kernel-expected format (1, 1, S, S) - broadcasted across batches/heads
    xt::xarray<float> attn_mask_tensor = generate_mask(query_tensor);

    // Test Case 1: return_intermediates = false
    {
        auto query = core::from_xtensor(query_tensor, &autograd::ctx().get_device());
        auto key = core::from_xtensor(key_tensor, &autograd::ctx().get_device());
        auto value = core::from_xtensor(value_tensor, &autograd::ctx().get_device());
        auto attn_mask = core::from_xtensor(attn_mask_tensor, &autograd::ctx().get_device());

        auto result =
            ttml::metal::sdpa_fw(query, key, value, ttml::metal::AttentionMaskType::Arbitrary, attn_mask, 0.0F, false);

        EXPECT_TRUE(result[0].has_value()) << "Main result should always be present";
        EXPECT_FALSE(result[1].has_value()) << "Intermediate should be null when return_intermediates=false";

        xt::xarray<float> result_xtensor = core::to_xtensor(result[0].value());
        // Kernel returns split format (B, H, S, Dh) - heads NOT fused
        std::vector<size_t> expected_shape = {B, num_heads, S, head_dim};
        EXPECT_EQ(result_xtensor.shape(), expected_shape) << "Result should be in split format (B, H, S, Dh)";
    }

    // Test Case 2: return_intermediates = true
    {
        auto query = core::from_xtensor(query_tensor, &autograd::ctx().get_device());
        auto key = core::from_xtensor(key_tensor, &autograd::ctx().get_device());
        auto value = core::from_xtensor(value_tensor, &autograd::ctx().get_device());
        auto attn_mask = core::from_xtensor(attn_mask_tensor, &autograd::ctx().get_device());

        auto result =
            ttml::metal::sdpa_fw(query, key, value, ttml::metal::AttentionMaskType::Arbitrary, attn_mask, 0.0F, true);

        EXPECT_TRUE(result[0].has_value()) << "Main result should be present";
        EXPECT_TRUE(result[1].has_value()) << "Intermediate should be present when return_intermediates=true";

        xt::xarray<float> result_xtensor = core::to_xtensor(result[0].value());
        xt::xarray<float> interm_xtensor = core::to_xtensor(result[1].value());

        // Kernel returns split format (B, H, S, Dh) - heads NOT fused
        std::vector<size_t> expected_shape = {B, num_heads, S, head_dim};
        EXPECT_EQ(result_xtensor.shape(), expected_shape) << "Result should be in split format (B, H, S, Dh)";

        // Check intermediate shape: (B, num_query_heads, S, 32)
        constexpr size_t kIntermediateWidth = 32U;
        std::vector<size_t> expected_interm_shape = {B, num_heads, S, kIntermediateWidth};
        EXPECT_EQ(interm_xtensor.shape(), expected_interm_shape) << "Intermediate shape should be (B, q_heads, S, 32)";

        // Verify logsumexp values at position 0 are finite
        for (size_t b_idx = 0; b_idx < B; ++b_idx) {
            for (size_t h_idx = 0; h_idx < num_heads; ++h_idx) {
                for (size_t s_idx = 0; s_idx < S; ++s_idx) {
                    float lse = interm_xtensor(b_idx, h_idx, s_idx, 0);
                    EXPECT_TRUE(std::isfinite(lse)) << "logsumexp should be finite";
                }
            }
        }
    }
}

// =============================================================================
// DIFFERENT INNER DIM TESTS - V head dim differs from Q/K head dim
// =============================================================================

TEST_F(SDPAForwardTest, SDPAForwardTest_DifferentVDim_CausalMask_SmallV) {
    // Q/K head_dim=64, V head_dim=32 (V smaller than Q/K)
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,      // 2 heads * 64 dim per head
        .key_value_dim = 128U,  // 2 heads * 64 dim per head (K)
        .value_dim = 64U,       // 2 heads * 32 dim per head (V)
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "DifferentVDim_CausalMask_SmallV"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_DifferentVDim_CausalMask_LargeV) {
    // Q/K head_dim=32, V head_dim=64 (V larger than Q/K)
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 64U,      // 2 heads * 32 dim per head
        .key_value_dim = 64U,  // 2 heads * 32 dim per head (K)
        .value_dim = 128U,     // 2 heads * 64 dim per head (V)
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "DifferentVDim_CausalMask_LargeV"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_DifferentVDim_ArbitraryMask) {
    // Q/K head_dim=64, V head_dim=32 with arbitrary mask
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,      // 2 heads * 64 dim per head
        .key_value_dim = 128U,  // 2 heads * 64 dim per head (K)
        .value_dim = 64U,       // 2 heads * 32 dim per head (V)
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "DifferentVDim_ArbitraryMask"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_DifferentVDim_GQA) {
    // GQA with different V dim: Q has 4 heads, KV has 2 heads
    // Q/K head_dim=64, V head_dim=32
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 256U,      // 4 heads * 64 dim per head
        .key_value_dim = 128U,  // 2 heads * 64 dim per head (K)
        .value_dim = 64U,       // 2 heads * 32 dim per head (V)
        .num_query_heads = 4U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "DifferentVDim_GQA_4Q_2KV"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_DifferentVDim_SingleTile) {
    // Minimum viable: Q/K head_dim=64, V head_dim=32, single tile seq
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 32U,
        .query_dim = 64U,      // 1 head * 64 dim
        .key_value_dim = 64U,  // 1 head * 64 dim (K)
        .value_dim = 32U,      // 1 head * 32 dim (V)
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "DifferentVDim_SingleTile"};
    run_sdpa_test(config);
}

// Re-enabled: was disabled under https://github.com/tenstorrent/tt-metal/issues/46121 (non-deterministic
// accuracy failures across several tt-train tests, no root cause yet); passes on this kernel.
TEST_F(SDPAForwardTest, SDPAForwardTest_DifferentVDim_MultiBatch) {
    // Multi-batch with different V dim
    SDPATestConfig config{
        .batch_size = 4U,
        .sequence_length = 128U,
        .query_dim = 128U,      // 2 heads * 64 dim per head
        .key_value_dim = 128U,  // 2 heads * 64 dim per head (K)
        .value_dim = 64U,       // 2 heads * 32 dim per head (V)
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "DifferentVDim_MultiBatch"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_CausalMask_TwoTileRows) {
    // 64 seq len = 2 tile rows: the smallest shape where the K/V loop can take more than one step and
    // the diagonal-chunk masking path runs.
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 64U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "CausalMask_TwoTileRows"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_NoMask_Small) {
    // mask_type=None: compute skips mask application entirely, so the reader must not
    // push mask tiles into a CB nothing consumes. Always-on guard for the no-mask path.
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::None,
        .test_name = "NoMask_Small_2H"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_NoMask_TwoTileRows) {
    // 64 seq len = 2 tile rows on the no-mask compute path: no mask CB traffic.
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 64U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::None,
        .test_name = "NoMask_TwoTileRows"};
    run_sdpa_test(config);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ArbitraryMask_TwoTileRows) {
    // 64 seq len = 2 tile rows on the arbitrary-mask compute path (USE_ATTN_MASK).
    SDPATestConfig config{
        .batch_size = 1U,
        .sequence_length = 64U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
        .test_name = "ArbitraryMask_TwoTileRows"};
    run_sdpa_test(config);
}

// =============================================================================
// GATE TESTS - optional gate input: out = sdpa(Q, K, V) * sigmoid(gate)
// Gate shape is (B, num_query_heads, S, head_dim_v), i.e. identical to the output shape.
//
// Three things in the gate epilogue can break, and the table below covers each of them once:
//   * the finalize block loop: Dh_v 96 / 128 / 160 give vWt 3 / 4 / 5 -> block_size 3 / 2 / 1;
//   * the reader's row index: batch, head, GQA head->group mapping, and non-consecutive items on a core;
//   * the gate_args offset after mask_args, with (Arbitrary) and without (Causal / None) a DRAM mask.
// run_sdpa_test with use_gate=true additionally checks, against the kernel's own ungated output, that
// gated == ungated * sigmoid(gate) to ~2 bf16 ULP and that the logsumexp intermediates are bit-identical.
// The rows are NIGHTLY_ because each one compiles its own kernels. In Merge Gate, GateTest_IsElementwiseNotBroadcast
// covers the multi-block finalize loop and the batch / head / row indexing, and ChunkKnobs/Smoke_Arbitrary_Gate the
// gate_args offset after a DRAM mask, with two stacked heads (against the float reference only: the chunk-knob
// sweeps skip the ungated run).
// =============================================================================

class SDPAForwardGateTest : public ::testing::TestWithParam<SDPATestConfig> {
protected:
    void SetUp() override {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(42);
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }
};

TEST_P(SDPAForwardGateTest, MatchesUngatedTimesSigmoid) {
    run_sdpa_test(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    GateShapes,
    SDPAForwardGateTest,
    ::testing::Values(
        // Dh_v = 96 -> vWt = 3 -> block_size = 3: three output tiles plus the shared scratch slot fill DST.
        SDPATestConfig{
            .batch_size = 1U,
            .sequence_length = 128U,
            .query_dim = 128U,
            .key_value_dim = 128U,
            .value_dim = 192U,  // 2 heads * 96
            .num_query_heads = 2U,
            .num_key_heads = 2U,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .use_gate = true,
            .test_name = "NIGHTLY_Dv96_Causal"},
        // Dh_v = 128 -> vWt = 4 -> block_size = 2: copy_tile must offset by tile_idx into the second block.
        // Two batches and a DRAM mask: the gate address follows the mask runtime args, and batch 1 must read
        // gate[1], not gate[0].
        SDPATestConfig{
            .batch_size = 2U,
            .sequence_length = 64U,
            .query_dim = 128U,
            .key_value_dim = 128U,
            .value_dim = 256U,  // 2 heads * 128
            .num_query_heads = 2U,
            .num_key_heads = 2U,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
            .use_gate = true,
            .test_name = "NIGHTLY_Dv128_Arbitrary_2B"},
        // Dh_v = 160 -> vWt = 5 -> block_size = 1: five single-tile blocks, no mask CB traffic at all.
        SDPATestConfig{
            .batch_size = 1U,
            .sequence_length = 128U,
            .query_dim = 128U,
            .key_value_dim = 128U,
            .value_dim = 320U,  // 2 heads * 160
            .num_query_heads = 2U,
            .num_key_heads = 2U,
            .mask_type = ttml::metal::AttentionMaskType::None,
            .use_gate = true,
            .test_name = "NIGHTLY_Dv160_NoMask"},
        // GQA: 4 query heads share 2 KV heads. The gate has num_query_heads heads and is indexed by query head.
        SDPATestConfig{
            .batch_size = 1U,
            .sequence_length = 128U,
            .query_dim = 256U,      // 4 heads * 64
            .key_value_dim = 128U,  // 2 heads * 64
            .num_query_heads = 4U,
            .num_key_heads = 2U,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .use_gate = true,
            .test_name = "NIGHTLY_GQA_4Q_2KV"},
        // Many causal items (B=4, H=12, S=256): every core gets several items of different cost and the gate
        // reads have to follow that item order.
        SDPATestConfig{
            .batch_size = 4U,
            .sequence_length = 256U,
            .query_dim = 768U,  // 12 heads * 64
            .key_value_dim = 768U,
            .num_query_heads = 12U,
            .num_key_heads = 12U,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .use_gate = true,
            .test_name = "NIGHTLY_BalancedParallelism_4B_12H_256S"}),
    [](const ::testing::TestParamInfo<SDPATestConfig>& info) { return info.param.test_name; });

// --- Structured gates with analytically known results ------------------------

namespace {

struct GateFixtureTensors {
    xt::xarray<float> query;
    xt::xarray<float> key;
    xt::xarray<float> value;
    std::array<std::size_t, 4> out_shape;  // (B, H, S, Dh_v)
};

// Small MHA problem used by the structured-gate tests below.
GateFixtureTensors make_gate_fixture(
    uint32_t B = 1U, uint32_t H = 2U, uint32_t S = 64U, uint32_t Dh_qk = 64U, uint32_t Dh_v = 64U) {
    auto& rng = ttml::autograd::ctx().get_generator();
    const uint32_t seed = rng();
    const std::array<std::size_t, 4> qk_shape{B, H, S, Dh_qk};
    const std::array<std::size_t, 4> v_shape{B, H, S, Dh_v};
    GateFixtureTensors t;
    t.query = ttml::test_utils::make_uniform_xarray<float>(qk_shape, -1.0F, 1.0F, seed);
    t.key = ttml::test_utils::make_uniform_xarray<float>(qk_shape, -1.0F, 1.0F, seed + 1U);
    t.value = ttml::test_utils::make_uniform_xarray<float>(v_shape, -1.0F, 1.0F, seed + 2U);
    t.out_shape = v_shape;
    return t;
}

// Runs the kernel (causal, intermediates on) with an optional gate and returns {output, intermediates} on host.
std::pair<xt::xarray<float>, xt::xarray<float>> run_kernel_causal(
    const GateFixtureTensors& t, const std::optional<xt::xarray<float>>& gate) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    auto q = core::from_xtensor(t.query, device);
    auto k = core::from_xtensor(t.key, device);
    auto v = core::from_xtensor(t.value, device);
    std::optional<ttnn::Tensor> g = std::nullopt;
    if (gate.has_value()) {
        g = core::from_xtensor(gate.value(), device);
    }
    auto res = metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, true, g);
    return {core::to_xtensor(res[0].value()), core::to_xtensor(res[1].value())};
}

}  // namespace

TEST_F(SDPAForwardTest, GateTest_IsElementwiseNotBroadcast) {
    // Each gate element is independently +16 (open) or -16 (closed), so a gate tile read from the wrong batch,
    // head, row or column block, or broadcast over any axis, zeroes some open elements or lets some closed ones
    // through. Dh_v = 192 gives vWt = 6 -> block_size = 3: two finalize blocks that each fill DST, so the gate
    // copy has to offset by tile_idx into the second block and that block has to be re-initialised after the
    // first block's gate code. B is sized from the grid so there are more items than cores: some cores get two
    // items, so the per-item gate read and cb_pop_front run more than once per core.
    const uint32_t H = 2U, S = 64U, Dh_qk = 64U, Dh_v = 192U;
    const uint32_t St = S / 32U;
    const auto grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
    const uint32_t B = static_cast<uint32_t>(grid.x * grid.y) / (H * St) + 1U;
    auto t = make_gate_fixture(B, H, S, Dh_qk, Dh_v);
    auto [ungated, ungated_lse] = run_kernel_causal(t, std::nullopt);

    auto& rng = ttml::autograd::ctx().get_generator();
    const xt::xarray<float> coin = ttml::test_utils::make_uniform_xarray<float>(t.out_shape, -1.0F, 1.0F, rng());
    const xt::xarray<bool> open = coin >= 0.0F;
    const xt::xarray<float> gate = xt::where(open, 16.0F, -16.0F);
    // sigmoid(+16) is 1 - 1.1e-7 and sigmoid(-16) is ~1.1e-7, and the kernel keeps both in fp32 DST. The open
    // elements are within rtol of O and the closed ones are |O| * 1.1e-7, far below atol, so the gated output is
    // the ungated output with the closed elements zeroed.
    const xt::xarray<float> expected = xt::where(open, ungated, 0.0F);

    auto [gated, gated_lse] = run_kernel_causal(t, gate);
    ASSERT_EQ(gated.shape(), expected.shape());
    // Same ~2 bf16 ULP bound as the gated == ungated * sigmoid(gate) check in run_sdpa_test.
    EXPECT_TRUE(xt::allclose(gated, expected, 8e-3F, 1e-4F))
        << "Random +/-16 gate mismatch: the gate is not being applied elementwise with the right indexing (MSE: "
        << compute_mse(expected, gated) << ")";
    // The logsumexp is packed before the gate path runs, so it must be bit-identical.
    EXPECT_TRUE(xt::all(xt::equal(gated_lse, ungated_lse))) << "Gate changed the intermediates (logsumexp)";
}

TEST_F(SDPAForwardTest, NIGHTLY_GateTest_WorksWithoutIntermediates) {
    // Gate path with return_intermediates = false must still produce the gated output and no intermediates.
    using namespace ttml;
    auto t = make_gate_fixture();
    auto* device = &autograd::ctx().get_device();
    auto q = core::from_xtensor(t.query, device);
    auto k = core::from_xtensor(t.key, device);
    auto v = core::from_xtensor(t.value, device);

    xt::xarray<float> gate_host = ttml::test_utils::make_uniform_xarray<float>(t.out_shape, -4.0F, 4.0F, 1234U);
    auto gate = core::from_xtensor(gate_host, device);

    auto ungated = metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, false, std::nullopt);
    auto gated = metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, false, gate);

    ASSERT_TRUE(gated[0].has_value());
    EXPECT_FALSE(gated[1].has_value()) << "Intermediates must be absent when return_intermediates=false";

    xt::xarray<float> gated_host = core::to_xtensor(gated[0].value());
    xt::xarray<float> expected = apply_gate_reference(core::to_xtensor(ungated[0].value()), gate_host);
    std::vector<size_t> expected_shape(t.out_shape.begin(), t.out_shape.end());
    EXPECT_EQ(gated_host.shape(), expected_shape) << "Gated output must keep the (B, H, S, Dh_v) shape";
    EXPECT_TRUE(xt::allclose(gated_host, expected, 2e-2F, 2e-2F))
        << "Gated output mismatch without intermediates (MSE: " << compute_mse(expected, gated_host) << ")";
}

TEST_F(SDPAForwardTest, GateTest_RejectsWrongShapes) {
    // The op validates the gate as (B, num_query_heads, S, head_dim_v). Each case below breaks exactly one dim.
    using namespace ttml;
    const uint32_t B = 1U, Hq = 4U, Hkv = 2U, S = 64U, Dh_qk = 64U, Dh_v = 32U;
    auto* device = &autograd::ctx().get_device();
    const std::array<std::size_t, 4> q_shape{B, Hq, S, Dh_qk};
    const std::array<std::size_t, 4> k_shape{B, Hkv, S, Dh_qk};
    const std::array<std::size_t, 4> v_shape{B, Hkv, S, Dh_v};
    auto q = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(q_shape, -1.0F, 1.0F, 1U), device);
    auto k = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(k_shape, -1.0F, 1.0F, 2U), device);
    auto v = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(v_shape, -1.0F, 1.0F, 3U), device);

    auto make_gate = [&](std::array<std::size_t, 4> shape) {
        return core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 4U), device);
    };
    auto run = [&](const ttnn::Tensor& gate) {
        return metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, false, gate);
    };

    // Correct shape must be accepted.
    EXPECT_NO_THROW(run(make_gate({B, Hq, S, Dh_v}))) << "Correct gate shape (B, Hq, S, Dh_v) was rejected";

    // Wrong head count: KV heads instead of query heads.
    EXPECT_ANY_THROW(run(make_gate({B, Hkv, S, Dh_v}))) << "Gate with num_key_heads heads should be rejected";
    // Wrong last dim: Q/K head dim instead of V head dim.
    EXPECT_ANY_THROW(run(make_gate({B, Hq, S, Dh_qk}))) << "Gate with Q/K head dim should be rejected";
    // Wrong sequence length.
    EXPECT_ANY_THROW(run(make_gate({B, Hq, S / 2U, Dh_v}))) << "Gate with wrong S should be rejected";
    // Wrong batch.
    EXPECT_ANY_THROW(run(make_gate({B + 1U, Hq, S, Dh_v}))) << "Gate with wrong B should be rejected";
    // Fused-heads layout (B, 1, S, Hq*Dh_v) is not what the op expects.
    EXPECT_ANY_THROW(run(make_gate({B, 1U, S, Hq * Dh_v}))) << "Gate in fused-heads layout should be rejected";
}

TEST_F(SDPAForwardTest, GateTest_ProgramCacheHitReadsNewGate) {
    // override_runtime_arguments patches the gate buffer address on a program-cache hit. Run the gated op twice
    // at identical shapes with two different gates alive at the same time, so the second gate cannot land at the
    // first gate's address: a stale address would make the second run return the first run's output.
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();

    auto t = make_gate_fixture();
    auto q = core::from_xtensor(t.query, device);
    auto k = core::from_xtensor(t.key, device);
    auto v = core::from_xtensor(t.value, device);

    const xt::xarray<float> gate_a_host =
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(t.out_shape, -4.0F, 4.0F, 4321U));
    // sigmoid(-g) == 1 - sigmoid(g), so the two gates differ everywhere g != 0.
    const xt::xarray<float> gate_b_host = -gate_a_host;
    auto gate_a = core::from_xtensor(gate_a_host, device);
    auto gate_b = core::from_xtensor(gate_b_host, device);
    ASSERT_NE(gate_a.mesh_buffer().address(), gate_b.mesh_buffer().address())
        << "Both gates must be alive at distinct device addresses for this test to mean anything";

    auto ungated = metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, true);
    const xt::xarray<float> ungated_host = core::to_xtensor(ungated[0].value());

    const auto entries_before = device->num_program_cache_entries();
    auto out_a = metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, true, gate_a);
    const auto entries_after_first = device->num_program_cache_entries();
    // Guard against a vacuous test: the first gated run must actually populate the cache.
    ASSERT_GT(entries_after_first, entries_before) << "program cache not populated by the first gated run";

    auto out_b = metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, true, gate_b);
    EXPECT_EQ(device->num_program_cache_entries(), entries_after_first)
        << "second gated run at identical shapes compiled a new program instead of hitting the cache";

    const xt::xarray<float> out_a_host = core::to_xtensor(out_a[0].value());
    const xt::xarray<float> out_b_host = core::to_xtensor(out_b[0].value());
    const xt::xarray<float> expected_b = apply_gate_reference(ungated_host, gate_b_host);
    EXPECT_TRUE(xt::allclose(out_b_host, expected_b, 8e-3F, 1e-4F))
        << "Cache-hit run did not apply the second gate (MSE vs expected: " << compute_mse(expected_b, out_b_host)
        << ")";
    EXPECT_FALSE(xt::allclose(out_b_host, out_a_host, 8e-3F, 1e-4F))
        << "Cache-hit run reproduced the first gate's output: stale gate address";
}

// =============================================================================
// q_chunk_size / k_chunk_size knobs: same numbers, different chunking.
// =============================================================================

// The knob rows below are program configs: SDPAForwardProgramConfig's first five fields are these, in this
// order, so there is nothing for a separate struct to say. (causal_pairs is the sixth and defaults false;
// the rows that want it set it by name.)
using ChunkKnobs = ttml::metal::SDPAForwardProgramConfig;

// One Q row with a wide K step, many Q rows with one K tile, square, and both rectangles.
const std::vector<ChunkKnobs> kChunkKnobSweep = {{32, 256}, {128, 32}, {64, 64}, {128, 64}, {64, 256}};

// Every chunking computes the same fp32 math in a different order and rounds once to bf16, so besides the
// reference checks each row is held against the default pick: a mean absolute gap of 5e-4 is a few
// bf16 ULP at the ~0.03-0.1 output magnitudes here, where the 2e-2 reference tolerance would let a
// uniform few-percent rescale error through.
constexpr float kCrossChunkingMeanAbsTol = 5e-4F;

// The shape and chunks the program factory would resolve for config on this device.
std::pair<ttml::metal::ops::sdpa_fw::device::SDPAForwardShape, ttml::metal::ops::sdpa_fw::device::SDPAForwardChunks>
host_shape_and_chunks(const SDPATestConfig& config) {
    using namespace ttml::metal::ops::sdpa_fw::device;
    auto* device = &ttml::autograd::ctx().get_device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t value_dim = config.value_dim > 0U ? config.value_dim : config.key_value_dim;
    const SDPAForwardShape shape{
        .batch = config.batch_size,
        .q_heads = config.num_query_heads,
        .kv_heads = config.num_key_heads,
        .St = config.sequence_length / 32U,
        .Kt = config.sequence_length / 32U,
        .qWt = config.key_value_dim / config.num_key_heads / 32U,
        .vWt = value_dim / config.num_key_heads / 32U,
        .mask_type = config.mask_type,
        .has_gate = config.use_gate,
        .return_intermediates = config.return_intermediates};
    return {
        shape, resolve_chunks(config.program_config, shape, ttml::metal::available_l1_bytes(*device), grid.x * grid.y)};
}

// The schedule the program factory builds for config on this device.
ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule host_schedule(const SDPATestConfig& config) {
    const auto grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
    const auto [shape, chunks] = host_shape_and_chunks(config);
    return ttml::metal::ops::sdpa_fw::device::schedule_for(config.program_config, shape, chunks, grid.x * grid.y);
}

// The terms of the split-vs-unsplit error bounds, from the split schedule: for the cut item whose merged
// sum is furthest from the unsplit one, the partials its merger folds in and how many more K/V steps the
// unsplit run of that item takes than the merger's own piece (each step of the running sum passes the FPU
// once, so the two runs' sums carry different truncation counts). Zero when nothing is cut.
struct FoldErrorTerms {
    uint32_t partials = 0;
    uint32_t extra_unsplit_steps = 0;
};

FoldErrorTerms fold_error_terms(
    const SDPATestConfig& split_config, const ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule& split_schedule) {
    using namespace ttml::metal::ops::sdpa_fw::device;
    const auto [shape, chunks] = host_shape_and_chunks(split_config);
    FoldErrorTerms terms;
    for (const auto& units : split_schedule.per_core) {
        for (const auto& unit : units) {
            if (unit.role != UnitRole::Merger) {
                continue;
            }
            const uint32_t extra = num_kv_steps(shape, chunks, unit.item) - (unit.step_end - unit.step_begin);
            if (unit.num_partials + extra > terms.partials + terms.extra_unsplit_steps) {
                terms = FoldErrorTerms{.partials = unit.num_partials, .extra_unsplit_steps = extra};
            }
        }
    }
    return terms;
}

// Split and unsplit outputs of the same inputs. Both runs multiply the running sum on the FPU, whose inputs
// are 19-bit (TF32): a truncation of up to 2^-10 per K/V step and, in the split run, per partial folded in;
// the merger's own fp32 output accumulator is rescaled in DST and is not truncated. So the two outputs
// differ by one to two bf16 ULP of rounding plus the steps the runs do not share, each worth the truncation
// and about as much again from the rescale chain (the weights of a peaked row reach the output through a
// different product of exps in the two runs; measured, not derived). The callers give V a nonzero mean so
// that no output sits near zero, where a bf16 ULP of the output would be smaller than the fp32 noise of
// the fold, and a ramp along the keys (value_key_ramp) so the partials' means differ: with uniform V every
// K/V range averages the same and the output does not move when a partial is mis-weighted (a 6% error on
// every partial's weight left this check at the same share of its bound; the logsumexp caught it). The
// mean gap is held to the mean truncation, 2^-11 per unshared step.
void expect_split_matches_unsplit(
    const xt::xarray<float>& split_output,
    const xt::xarray<float>& unsplit_output,
    const FoldErrorTerms& terms,
    const std::string& name) {
    constexpr float kUlpRel = 7.8125e-3F;      // 2^-7: one to two bf16 ULP in every binade
    constexpr float kTruncRel = 9.765625e-4F;  // 2^-10: one TF32 truncation, worst case
    // Held near the data. The terms above grow with the unshared steps and reach 0.148 at ManyPieces,
    // where a merger that dropped a partial (about 7% on its rows) would pass this check and only the
    // logsumexp would catch it. The worst element measured across the suite is 1.3e-2 (2.4e-2 on the
    // 13-partial row), so 2^-5 keeps a margin over the data and still bites at every partial count.
    constexpr float kMaxRel = 3.125e-2F;  // 2^-5
    const float unshared_steps = static_cast<float>(terms.partials + terms.extra_unsplit_steps);
    const float rel_tol = std::min(kUlpRel + 2.0F * kTruncRel * unshared_steps, kMaxRel);
    const float mean_rel_tol = 1e-3F + 0.5F * kTruncRel * unshared_steps;
    const xt::xarray<float> gap = xt::abs(split_output - unsplit_output);
    const xt::xarray<float> bound = rel_tol * xt::abs(unsplit_output);
    const float worst_share = xt::amax(gap / bound)();  // of the bound; V > 0 keeps every output away from 0
    const float mean_rel = xt::mean(gap)() / xt::mean(xt::abs(unsplit_output))();
    fmt::print(
        "{}: {} partials, {} extra unsplit steps; split vs unsplit worst element at {:.2f} of the {:.2e} relative "
        "bound, mean relative gap {:.3e} (bound {:.1e})\n",
        name,
        terms.partials,
        terms.extra_unsplit_steps,
        worst_share,
        rel_tol,
        mean_rel,
        mean_rel_tol);
    EXPECT_LE(worst_share, 1.0F) << name << ": a split element is off the unsplit run by more than the bound";
    EXPECT_LT(mean_rel, mean_rel_tol) << name << ": split and unsplit runs differ by " << mean_rel << " on average";
}

// The merger's logsumexp, scale * max + log(sum), is what the backward pass consumes. The max is exact, so
// merging may move it off the float reference by at most the folds' truncation of the sum (two per partial:
// the sender's copy and the merge) on top of the unsplit run's own error.
void expect_split_lse_matches_reference(
    const xt::xarray<float>& split_lse,
    const xt::xarray<float>& unsplit_lse,
    const xt::xarray<float>& reference_lse,
    const FoldErrorTerms& terms,
    const std::string& name) {
    constexpr float kTruncAbs = 9.765625e-4F;  // 2^-10 on log(sum)
    const float split_gap = xt::amax(xt::abs(split_lse - reference_lse))();
    const float unsplit_gap = xt::amax(xt::abs(unsplit_lse - reference_lse))();
    const float bound = unsplit_gap + kTruncAbs * static_cast<float>(2U * terms.partials + 1U);
    fmt::print(
        "{}: logsumexp max gap vs reference: split {:.3e}, unsplit {:.3e} (bound {:.1e})\n",
        name,
        split_gap,
        unsplit_gap,
        bound);
    EXPECT_LE(split_gap, bound) << name << ": the merged logsumexp is further off the reference than the folds allow";
}

// A split schedule folds the partials into the merger's running state in fp32, in a different order than one
// core's inner loop, then rounds once to bf16 like the unsplit run. So the two outputs agree to a couple of
// bf16 ULP per element and far closer on average; a merger that dropped, double-counted or mis-scaled a
// partial would miss by a lot more. The 2e-2 reference tolerance would not see that on the small late-row
// outputs that get cut, which is why the sweep's reference checks are not enough.
void run_split_vs_unsplit(SDPATestConfig base, const ChunkKnobs& knobs) {
    if (!base.seed.has_value()) {
        base.seed = ttml::autograd::ctx().get_generator()();
    }
    auto arm = [&](uint32_t max_pieces, const char* tag) {
        SDPATestConfig config = base;
        config.program_config = knobs;
        config.program_config.max_pieces = max_pieces;
        config.test_name = base.test_name + tag;
        return config;
    };
    // V in [0, 1] with the early keys near 0.1 and the late ones near 0.9: see expect_split_matches_unsplit.
    base.value_min = 0.0F;
    base.value_max = 0.25F;
    base.value_key_ramp = 0.75F;
    SDPATestConfig split = arm(knobs.max_pieces, "_split");
    SDPATestConfig unsplit = arm(1U, "_unsplit");
    // The two arms see the same inputs, so the composite and the float reference would be built twice for
    // the same answer; the split arm's are the ones the checks below use. The uncut arm is here to be the
    // thing the split arm is compared against, so it runs the kernel only. That also keeps run_sdpa_test's
    // reference bounds off it: at one K/V tile per step its own logsumexp drifts past them (64 steps put
    // ManyPieces' uncut arm 0.042 off the reference, over the 0.03 bound), a drift of the uncut kernel that
    // LongRows_Fp64Reference tracks and that says nothing about the merge this test is checking.
    unsplit.check_against_references = false;
    split.check_against_composite = false;
    // The split arm must really split, or the check proves nothing.
    const auto split_schedule = host_schedule(split);
    ASSERT_GT(split_schedule.num_slots, 0U) << split.test_name << " schedules no split units";
    ASSERT_EQ(host_schedule(unsplit).num_slots, 0U) << unsplit.test_name << " schedules split units";

    xt::xarray<float> split_output;
    xt::xarray<float> unsplit_output;
    xt::xarray<float> split_lse;
    xt::xarray<float> unsplit_lse;
    xt::xarray<float> reference_lse;
    {
        SCOPED_TRACE(split.test_name);
        run_sdpa_test(split, &split_output, &split_lse, &reference_lse);
    }
    {
        SCOPED_TRACE(unsplit.test_name);
        run_sdpa_test(unsplit, &unsplit_output, &unsplit_lse);
    }
    const FoldErrorTerms terms = fold_error_terms(split, split_schedule);
    expect_split_matches_unsplit(split_output, unsplit_output, terms, base.test_name);
    if (base.return_intermediates) {
        expect_split_lse_matches_reference(split_lse, unsplit_lse, reference_lse, terms, base.test_name);
    }
}

void run_chunk_knob_sweep(SDPATestConfig base, const std::vector<ChunkKnobs>& sweep) {
    base.check_gate_against_ungated = false;  // see SDPATestConfig
    if (!base.seed.has_value()) {
        base.seed = ttml::autograd::ctx().get_generator()();  // every row sees the same inputs
    }
    xt::xarray<float> default_output;
    SDPATestConfig default_config = base;
    default_config.program_config = {};
    default_config.test_name = base.test_name + "_default";
    const auto default_schedule = host_schedule(default_config);
    {
        SCOPED_TRACE(default_config.test_name);
        run_sdpa_test(default_config, &default_output);
    }
    for (const auto& knobs : sweep) {
        SDPATestConfig config = base;
        config.program_config = knobs;
        config.test_name = fmt::format(
            "{}_q{}_k{}_h{}_p{}_c{}",
            base.test_name,
            knobs.q_chunk_size,
            knobs.k_chunk_size,
            knobs.heads_per_item,
            knobs.max_pieces,
            knobs.num_cores);
        SCOPED_TRACE(config.test_name);
        const auto row_schedule = host_schedule(config);
        if (knobs.max_pieces > 1U) {
            // A row that asks for pieces is there to run split units; one that schedules none would pass
            // for the wrong reason on any grid.
            ASSERT_GT(row_schedule.num_slots, 0U) << config.test_name << " schedules no split units";
        }
        xt::xarray<float> output;
        run_sdpa_test(config, &output);
        const float mean_abs_gap = xt::mean(xt::abs(output - default_output))();
        // The bound follows what the schedules do, not the knob: a row with the default max_pieces cuts too
        // when its items are heavier than a core's fair share.
        if (row_schedule.num_slots > 0U || default_schedule.num_slots > 0U) {
            // A run that cuts differs from the other by the folds' truncation, relative to the output
            // (expect_split_matches_unsplit's mean bound), on top of whatever the other's own cuts add.
            const FoldErrorTerms row_terms = fold_error_terms(config, row_schedule);
            const FoldErrorTerms default_terms = fold_error_terms(default_config, default_schedule);
            const float unshared_steps = static_cast<float>(
                row_terms.partials + row_terms.extra_unsplit_steps + default_terms.partials +
                default_terms.extra_unsplit_steps);
            const float mean_rel_tol = 1e-3F + 4.8828125e-4F * unshared_steps;
            const float mean_rel = mean_abs_gap / xt::mean(xt::abs(default_output))();
            EXPECT_LT(mean_rel, mean_rel_tol)
                << config.test_name << " differs from the default chunking by " << mean_rel << " relative on average";
        } else {
            EXPECT_LT(mean_abs_gap, kCrossChunkingMeanAbsTol)
                << config.test_name << " differs from the default chunking by " << mean_abs_gap << " on average";
        }
    }
}

// Each row sweeps one shape through its chunkings; one TEST_P table so the shards spread the kernel
// compiles (as GateShapes above), with the full sweeps NIGHTLY_ and one blocking row per compiled variant
// (causal, causal + gate without intermediates, arbitrary, no mask + gate).
struct ChunkKnobCase {
    SDPATestConfig base;
    std::vector<ChunkKnobs> sweep;
};

class SDPAForwardChunkKnobTest : public ::testing::TestWithParam<ChunkKnobCase> {
protected:
    void SetUp() override {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(42);
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }
};

TEST_P(SDPAForwardChunkKnobTest, MatchesDefaultChunking) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    run_chunk_knob_sweep(GetParam().base, GetParam().sweep);
}

INSTANTIATE_TEST_SUITE_P(
    ChunkKnobs,
    SDPAForwardChunkKnobTest,
    ::testing::Values(
        // Few items: most cores get one.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 256U,
                .query_dim = 128U,
                .key_value_dim = 128U,
                .num_query_heads = 2U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .test_name = "NIGHTLY_Causal"},
            kChunkKnobSweep},
        // 144 sequences, GQA: many items per core at every chunking.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 9U,
                .sequence_length = 256U,
                .query_dim = 1024U,     // 16 heads * 64
                .key_value_dim = 256U,  // 4 kv heads * 64
                .num_query_heads = 16U,
                .num_key_heads = 4U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .test_name = "NIGHTLY_Causal_GQA_ManySeqs"},
            kChunkKnobSweep},
        // S = 12 tiles: 3-tile chunks give odd sub-blocks and a causal step count that is not a power of two.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 384U,
                .query_dim = 128U,
                .key_value_dim = 128U,
                .num_query_heads = 2U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .test_name = "NIGHTLY_Causal_NonPow2"},
            {{96, 96}, {32, 96}, {96, 32}, {128, 96}, {96, 384}}},
        // GQA with 4 heads per group: stacks of 2 and 4 heads, with 1..4 Q rows each.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 2U,
                .sequence_length = 256U,
                .query_dim = 512U,      // 8 heads * 64
                .key_value_dim = 128U,  // 2 kv heads * 64
                .num_query_heads = 8U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .test_name = "NIGHTLY_Causal_HeadStacking"},
            {{32, 64, 4}, {128, 256, 2}, {64, 32, 4}, {128, 64, 4}, {0, 0, 2}}},
        // Blocking, GQA (two heads per K/V head): whole-sequence chunks (one item per sequence,
        // Sk_chunk_t = St), and two stacked heads, the causal stamp at a nonzero row_base. Two batches, so
        // decode_item takes both the batch and the first head from the stack index (the batch is a runtime
        // arg, so this adds no compile).
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 2U,
                .sequence_length = 256U,
                .query_dim = 256U,      // 4 heads * 64
                .key_value_dim = 128U,  // 2 kv heads * 64
                .num_query_heads = 4U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .test_name = "Smoke_Causal"},
            {{256, 256, 1}, {64, 64, 2}}},
        // Blocking: the mask tensor shared by two stacked heads, with the gate: what the default pick runs
        // for GQA with a mask tensor and a gate (the gate rows stacked like the Q rows, gate_args after the
        // mask args).
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 256U,
                .query_dim = 128U,
                .key_value_dim = 64U,
                .num_query_heads = 2U,
                .num_key_heads = 1U,
                .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
                .use_gate = true,
                .test_name = "Smoke_Arbitrary_Gate"},
            {{64, 64, 2}}},
        // Blocking: no mask, vWt < qWt, gate.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 128U,
                .query_dim = 128U,
                .key_value_dim = 128U,
                .value_dim = 64U,
                .num_query_heads = 1U,
                .num_key_heads = 1U,
                .mask_type = ttml::metal::AttentionMaskType::None,
                .use_gate = true,
                .test_name = "Smoke_None_Gate"},
            {{64, 128, 1}}},
        // Blocking: the RETURN_INTERMEDIATES-less compile with the gate and an explicit chunking, checked
        // against the references (ValidationTest_IntermediateReturnModes covers it without the gate at the
        // default pick). The chunking is the one the pick reaches at D=512 (four rows, two K/V tiles), which
        // the sweeps do not run blocking: a causal row with Sq > Sk has rows fully masked inside a later K
        // step.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 128U,
                .query_dim = 64U,
                .key_value_dim = 64U,
                .num_query_heads = 1U,
                .num_key_heads = 1U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .use_gate = true,
                .return_intermediates = false,
                .test_name = "NoIntermediates_Gate"},
            {{128, 64, 1}}},
        // 3 x 2 mask tiles per step: the mask stamp's last DST pass is a 2-tile tail.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 384U,
                .query_dim = 128U,
                .key_value_dim = 128U,
                .num_query_heads = 2U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
                .test_name = "NIGHTLY_Arbitrary_NonPow2"},
            {{96, 64, 1}, {96, 96, 1}}},
        // The (1, 1, S, S) mask is read once per step and shared by the stacked heads; the blocking case of
        // this is the {64, 64, 2} row of Smoke_Arbitrary_Gate.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 256U,
                .query_dim = 256U,     // 4 heads * 64
                .key_value_dim = 64U,  // 1 kv head * 64
                .num_query_heads = 4U,
                .num_key_heads = 1U,
                .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
                .test_name = "NIGHTLY_Arbitrary_HeadStacking"},
            {{64, 64, 2}, {32, 128, 4}}},
        // No mask, vWt < qWt, gate: the gate rows are stacked like the Q rows.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 256U,
                .query_dim = 512U,      // 4 heads * 128
                .key_value_dim = 256U,  // 2 kv heads * 128
                .value_dim = 128U,      // 2 kv heads * 64
                .num_query_heads = 4U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::None,
                .use_gate = true,
                .test_name = "NIGHTLY_None_Gate_HeadStacking"},
            {{64, 128, 2}, {128, 64, 2}}},
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 256U,
                .query_dim = 128U,
                .key_value_dim = 128U,
                .num_query_heads = 2U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
                .test_name = "NIGHTLY_Arbitrary"},
            kChunkKnobSweep},
        // No mask, vWt < qWt, gate: non-square PV geometry.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 1U,
                .sequence_length = 256U,
                .query_dim = 256U,
                .key_value_dim = 256U,
                .value_dim = 128U,
                .num_query_heads = 2U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::None,
                .use_gate = true,
                .test_name = "NIGHTLY_None_DiffVDim_Gate"},
            kChunkKnobSweep}),
    [](const ::testing::TestParamInfo<ChunkKnobCase>& info) { return info.param.base.test_name; });

// Few heavy items on many cores: the late items are heavier than a core's fair share, so the schedule cuts
// them into step ranges computed on different cores and merged. 2 heads, S=1024, 64-row chunks: 32 items,
// up to four pieces each.
const SDPATestConfig kSplitUnitsBase{
    .batch_size = 1U,
    .sequence_length = 1024U,
    .query_dim = 128U,
    .key_value_dim = 128U,
    .num_query_heads = 2U,
    .num_key_heads = 2U,
    .mask_type = ttml::metal::AttentionMaskType::Causal,
    .test_name = "ChunkKnobs_SplitUnits"};

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitUnits) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // The blocking runs of the split kernel: the cut rows against the same rows uncut, on the full grid
    // and on 32 cores, where a core runs a sender and then a merger (the merger waits on its own core's
    // bump) and another a whole item and then a merger.
    run_split_vs_unsplit(kSplitUnitsBase, {64, 128, 1, 4, 0});
    const ChunkKnobs crowded{64, 128, 1, 4, 32};
    SDPATestConfig crowded_config = kSplitUnitsBase;
    crowded_config.program_config = crowded;
    using ttml::metal::ops::sdpa_fw::device::UnitRole;
    bool sender_then_merger = false;
    for (const auto& units : host_schedule(crowded_config).per_core) {
        sender_then_merger |=
            !units.empty() && units.front().role == UnitRole::Sender && units.back().role == UnitRole::Merger;
    }
    ASSERT_TRUE(sender_then_merger) << "the 32-core row must put a sender and a merger on one core";
    run_split_vs_unsplit(kSplitUnitsBase, crowded);
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitUnits_Sweep) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // The uncut row against the references and the default pick's output. The four-piece and 32-core rows
    // are the blocking test's two configs on the same inputs with looser checks, so they are not repeated
    // here; what this adds is the uncut chunking, which no split-vs-unsplit arm checks against a reference.
    run_chunk_knob_sweep(kSplitUnitsBase, {{64, 128, 1, 1, 0}});
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitUnits_Backward) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // The merged logsumexp and output feed the backward kernel. On a shape the default pick cuts, the
    // gradients of the cut forward must match those of the uncut forward, and the autograd op, which passes
    // no program config and so cuts by default, must produce the same gradients as the metal path.
    using namespace ttml;
    SDPATestConfig config = kSplitUnitsBase;
    config.value_min = 0.0F;  // see expect_split_matches_unsplit
    config.test_name = "ChunkKnobs_SplitUnits_Backward";
    const auto split_schedule = host_schedule(config);
    ASSERT_GT(split_schedule.num_slots, 0U) << "the default pick must cut this shape";
    const FoldErrorTerms terms = fold_error_terms(config, split_schedule);

    auto* device = &autograd::ctx().get_device();
    const std::array<std::size_t, 4> shape{1U, 2U, 1024U, 64U};
    const uint32_t seed = 7U;
    auto make = [&](uint32_t s, float lo, float hi) {
        return core::from_xtensor(test_utils::make_uniform_xarray<float>(shape, lo, hi, seed + s), device);
    };
    const ttnn::Tensor query = make(0U, -1.0F, 1.0F);
    const ttnn::Tensor key = make(1U, -1.0F, 1.0F);
    const ttnn::Tensor value = make(2U, 0.0F, 1.0F);
    const ttnn::Tensor grad_output = make(3U, -1.0F, 1.0F);

    struct Grads {
        xt::xarray<float> dQ, dK, dV;
    };
    auto grads_of = [&](const metal::SDPAForwardProgramConfig& cfg) {
        auto fw = metal::sdpa_fw(
            query,
            key,
            value,
            metal::AttentionMaskType::Causal,
            std::nullopt,
            0.0F,
            /*return_intermediates=*/true,
            std::nullopt,
            cfg);
        auto [dQ, dK, dV, dGate] = metal::sdpa_bw(
            grad_output, fw[0].value(), query, key, value, fw[1].value(), metal::AttentionMaskType::Causal);
        return Grads{core::to_xtensor(dQ.value()), core::to_xtensor(dK.value()), core::to_xtensor(dV.value())};
    };
    const Grads split = grads_of({});
    const Grads unsplit = grads_of({.max_pieces = 1U});
    // The gradients inherit the forward's output and logsumexp gaps (relative, the unshared steps' truncation)
    // and add the backward kernel's own rounding of them; the bound is the forward's mean bound on the mean.
    const float mean_rel_tol = 1e-3F + 4.8828125e-4F * static_cast<float>(terms.partials + terms.extra_unsplit_steps);
    auto expect_close = [&](const xt::xarray<float>& a, const xt::xarray<float>& b, const char* what) {
        ASSERT_EQ(a.shape(), b.shape());
        const float mean_rel = xt::mean(xt::abs(a - b))() / xt::mean(xt::abs(b))();
        fmt::print(
            "{}: split vs unsplit {} mean relative gap {:.3e} (bound {:.1e})\n",
            config.test_name,
            what,
            mean_rel,
            mean_rel_tol);
        EXPECT_LT(mean_rel, mean_rel_tol) << config.test_name << ": " << what << " of the cut forward is off";
        EXPECT_TRUE(xt::all(xt::isfinite(a))) << what;
    };
    expect_close(split.dQ, unsplit.dQ, "dQ");
    expect_close(split.dK, unsplit.dK, "dK");
    expect_close(split.dV, unsplit.dV, "dV");

    // The autograd entry point: forward, then backward with the same upstream gradient.
    auto q = autograd::create_tensor(query, /* requires_grad */ true);
    auto k = autograd::create_tensor(key, /* requires_grad */ true);
    auto v = autograd::create_tensor(value, /* requires_grad */ true);
    auto out = ops::scaled_dot_product_attention(q, k, v);
    out->set_grad(grad_output);
    out->backward();
    EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(q->get_grad()), split.dQ))) << "autograd dQ != metal dQ";
    EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(k->get_grad()), split.dK))) << "autograd dK != metal dK";
    EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(v->get_grad()), split.dV))) << "autograd dV != metal dV";
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitUnits_Long) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // S=2048: 128-row chunks of four pieces at 256-row steps and of up to eight at 128-row steps (a piece
    // needs two steps, so eight pieces need sixteen steps). 64-row chunks cut on the full grid and on fewer
    // cores are what the blocking SplitUnits rows run at S = 1024, so they are not repeated at this length.
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 2048U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_SplitUnits_Long"};
    // {128, 128, 1, 8, 0} is left to run_split_vs_unsplit below rather than swept as well.
    run_chunk_knob_sweep(base, {{128, 256, 1, 4, 0}});
    run_split_vs_unsplit(base, {128, 128, 1, 8, 0});
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitUnits_ManyPieces) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // One head with one K tile per step: items of up to 64 steps cut into up to 8 and 16 pieces, so a
    // merger folds in more than three partials.
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 2048U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_SplitUnits_ManyPieces"};
    // {128, 32, 1, 16, 0} is left to run_split_vs_unsplit below rather than swept as well.
    run_chunk_knob_sweep(base, {{128, 32, 1, 8, 0}});
    run_split_vs_unsplit(base, {128, 32, 1, 16, 0});
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitUnits_TwoMergers) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Two mergers on one core, so one of them waits on the core's second semaphore: one head of dim 32,
    // S=768, one-row chunks of three K/V tiles on 31 cores (the host Schedule test holds the same
    // schedule). Also the only split run with one-tile-wide heads.
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 768U,
        .query_dim = 32U,
        .key_value_dim = 32U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_SplitUnits_TwoMergers"};
    const ChunkKnobs knobs{32, 96, 1, 4, 31};
    SDPATestConfig split = base;
    split.program_config = knobs;
    uint32_t highest_sem_idx = 0;
    for (const auto& units : host_schedule(split).per_core) {
        for (const auto& unit : units) {
            highest_sem_idx = std::max(highest_sem_idx, unit.sem_idx);
        }
    }
    ASSERT_EQ(highest_sem_idx, 1U) << "the shape must put two mergers on one core";
    run_split_vs_unsplit(base, knobs);
}

// Splits with stacked heads, a different value dim and the gate; the gate is applied by the merger only.
const SDPATestConfig kSplitUnitsGqaGateBase{
    .batch_size = 1U,
    .sequence_length = 512U,
    .query_dim = 512U,      // 4 heads * 128
    .key_value_dim = 256U,  // 2 kv heads * 128
    .value_dim = 128U,      // 2 kv heads * 64
    .num_query_heads = 4U,
    .num_key_heads = 2U,
    .mask_type = ttml::metal::AttentionMaskType::Causal,
    .use_gate = true,
    .test_name = "ChunkKnobs_SplitUnits_GQA_Gate"};

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitUnits_GQA_Gate) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    run_split_vs_unsplit(kSplitUnitsGqaGateBase, {64, 128, 2, 4, 0});
    // The gated split kernel without the logsumexp: a variant no other test compiles.
    SDPATestConfig no_intermediates = kSplitUnitsGqaGateBase;
    no_intermediates.program_config = {64, 128, 2, 4, 0};
    no_intermediates.return_intermediates = false;
    // The split arm above already holds the gate to its ungated run, and the float reference checks this one:
    // the composite and the ungated kernel would each cost another compile for no new check.
    no_intermediates.check_gate_against_ungated = false;
    no_intermediates.check_against_composite = false;
    no_intermediates.test_name = "ChunkKnobs_SplitUnits_GQA_Gate_NoIntermediates";
    ASSERT_GT(host_schedule(no_intermediates).num_slots, 0U);
    run_sdpa_test(no_intermediates);
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitUnits_GQA_Gate_Sweep) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Three pieces on 16 cores: 128-row chunks of two heads at 32-row steps, so the heavy items have the
    // steps to cut three ways. The {64, 128, 2, 4, 0} row is the blocking GQA_Gate test's config, so it is
    // not repeated here.
    run_chunk_knob_sweep(kSplitUnitsGqaGateBase, {{128, 32, 2, 3, 16}});
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_NumCores) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    run_chunk_knob_sweep(
        SDPATestConfig{
            .batch_size = 2U,
            .sequence_length = 256U,
            .query_dim = 256U,
            .key_value_dim = 256U,
            .num_query_heads = 4U,
            .num_key_heads = 4U,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .test_name = "ChunkKnobs_NumCores"},
        {{0, 0, 0, 0, 1}, {0, 0, 0, 0, 7}, {32, 32, 1, 1, 3}});
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_DefaultPick) {
    // With the knobs at 0 the shape rule picks the chunking: larger than main's one Q row / four K tiles
    // where L1 allows, and always something that fits.
    using namespace ttml::metal::ops::sdpa_fw::device;
    constexpr uint64_t kBudget = 1'300'000U;  // a test budget a little under a Blackhole core's L1
    // 110 cores is the grid CI and the Qwen3.8 TP4 run use, 130 the full p150 grid.
    for (const uint32_t kCores : {110U, 130U}) {
        SCOPED_TRACE(fmt::format("cores={}", kCores));
        const SDPAForwardShape tinyllama{
            .batch = 1U,
            .q_heads = 32U,
            .kv_heads = 4U,
            .St = 64U,
            .Kt = 64U,
            .qWt = 2U,
            .vWt = 2U,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .has_gate = false,
            .return_intermediates = true};
        // The partials' CBs count only when the schedule cuts; these 32-head shapes never cut.
        const auto fits = [&](const SDPAForwardShape& shape, const SDPAForwardChunks& chunks) {
            const bool cuts = schedule_for({}, shape, chunks, kCores).num_slots > 0U;
            return l1_bytes(cb_tiles(shape, chunks, cuts)) <= kBudget;
        };
        const auto picked = resolve_chunks({}, tinyllama, kBudget, kCores);
        EXPECT_GE(picked.rows(), 4U) << "Sq=" << picked.Sq_chunk_t << " h=" << picked.heads_per_item;
        EXPECT_GE(picked.Sk_chunk_t, 4U);
        EXPECT_TRUE(fits(tinyllama, picked));

        SDPAForwardShape wide = tinyllama;  // head dim 512: the biggest chunks do not fit, the pick must degrade
        wide.qWt = 16U;
        wide.vWt = 16U;
        const auto picked_wide = resolve_chunks({}, wide, kBudget, kCores);
        EXPECT_TRUE(fits(wide, picked_wide));
        EXPECT_GT(l1_bytes(cb_tiles(wide, picked_wide, /* with_partials */ true)), kBudget)
            << "the uncut pick uses the L1 the partials would have taken";

        // A user knob pins its axis; the others are still picked.
        const auto pinned = resolve_chunks({.k_chunk_size = 32U}, tinyllama, kBudget, kCores);
        EXPECT_EQ(pinned.Sk_chunk_t, 1U);
        EXPECT_GE(pinned.rows(), 4U);

        // Few causal sequences (6 heads, S=2048): four-row chunks give 96 items for 110 or 130 cores. The
        // scheduler keeps the cores busy by cutting the heavy ones, which beats two-row chunks (192 items) uncut,
        // so the pick stays at four rows and the schedule cuts; with cutting off the pick shrinks to two rows.
        SDPAForwardShape few_seqs = tinyllama;
        few_seqs.q_heads = 6U;
        few_seqs.kv_heads = 6U;
        const auto picked_few = resolve_chunks({}, few_seqs, kBudget, kCores);
        EXPECT_EQ(picked_few.Sq_chunk_t, 4U);
        EXPECT_GT(schedule_for({}, few_seqs, picked_few, kCores).num_slots, 0U) << "the pick must let the cut engage";
        EXPECT_EQ(picked_few.Sk_chunk_t, picked.Sk_chunk_t) << "the K/V step does not depend on the core count";
        const auto picked_few_uncut = resolve_chunks({.max_pieces = 1U}, few_seqs, kBudget, kCores);
        EXPECT_EQ(picked_few_uncut.Sq_chunk_t, 2U);
        EXPECT_GE(num_work_items(few_seqs, picked_few_uncut), kCores);

        // The benchmark's per-chip tensor-parallel rows at S=8192 (one K/V head; Llama-70B TP8 at D=128, Qwen3.8
        // TP4 at D=256): qWt >= 4 takes four K/V tiles per step instead of eight, and with 384 or more items the
        // four-row chunks keep every core busy.
        SDPAForwardShape llama70b_tp8 = tinyllama;
        llama70b_tp8.q_heads = 8U;
        llama70b_tp8.kv_heads = 1U;
        llama70b_tp8.St = 256U;
        llama70b_tp8.Kt = 256U;
        llama70b_tp8.qWt = 4U;
        llama70b_tp8.vWt = 4U;
        SDPAForwardShape qwen38_tp4 = llama70b_tp8;
        qwen38_tp4.q_heads = 6U;
        qwen38_tp4.qWt = 8U;
        qwen38_tp4.vWt = 8U;
        for (const auto& [name, tp_shape] :
             {std::pair{"llama70b_tp8", llama70b_tp8}, std::pair{"qwen3_8_tp4", qwen38_tp4}}) {
            const auto picked_tp = resolve_chunks({}, tp_shape, kBudget, kCores);
            EXPECT_EQ(picked_tp.Sq_chunk_t, 4U) << name;
            EXPECT_EQ(picked_tp.Sk_chunk_t, 4U) << name;
            EXPECT_EQ(picked_tp.heads_per_item, 1U) << name;
        }
        // A mask tensor: the item stacks four heads of the K/V group (they share the step's mask tiles) and keeps
        // four rows, so one row per head, with the eight-tile K/V step of D=64; MHA has nothing to stack and gets
        // the single-head mask rule (four rows, four K/V tiles).
        SDPAForwardShape masked = tinyllama;
        masked.mask_type = ttml::metal::AttentionMaskType::Arbitrary;
        const auto picked_masked = resolve_chunks({}, masked, kBudget, kCores);
        EXPECT_EQ(picked_masked.heads_per_item, 4U);
        EXPECT_EQ(picked_masked.Sq_chunk_t, 1U);
        EXPECT_EQ(picked_masked.Sk_chunk_t, 8U);
        SDPAForwardShape masked_mha = masked;
        masked_mha.kv_heads = masked_mha.q_heads;
        const auto picked_mha = resolve_chunks({}, masked_mha, kBudget, kCores);
        EXPECT_EQ(picked_mha.heads_per_item, 1U);
        EXPECT_EQ(picked_mha.Sq_chunk_t, 4U);
        EXPECT_EQ(picked_mha.Sk_chunk_t, 4U);
        // A group of two stacks two heads with two rows each; a short masked shape (8 heads, S=256: 16 items at
        // the full stacking) unstacks down to one head once the rows are at one, and still has only 64 items.
        SDPAForwardShape masked_pairs = masked;
        masked_pairs.kv_heads = 16U;
        const auto picked_pairs = resolve_chunks({}, masked_pairs, kBudget, kCores);
        EXPECT_EQ(picked_pairs.heads_per_item, 2U);
        EXPECT_EQ(picked_pairs.Sq_chunk_t, 2U);
        SDPAForwardShape masked_short = masked;
        masked_short.q_heads = 8U;
        masked_short.kv_heads = 2U;
        masked_short.St = 8U;
        masked_short.Kt = 8U;
        const auto picked_short = resolve_chunks({}, masked_short, kBudget, kCores);
        EXPECT_EQ(picked_short.heads_per_item, 1U);
        EXPECT_EQ(picked_short.Sq_chunk_t, 1U);
        EXPECT_EQ(num_work_items(masked_short, picked_short), 64U);
        EXPECT_EQ(picked_short.Sk_chunk_t, 4U);

        // Balancing can remove the stacking even when the K/V group has eight query heads.
        masked_short.kv_heads = 1U;
        masked_short.St = 16U;
        masked_short.Kt = 16U;
        const auto unstacked = resolve_chunks({}, masked_short, kBudget, kCores);
        EXPECT_EQ(unstacked.heads_per_item, 1U);
        EXPECT_EQ(unstacked.Sq_chunk_t, 1U);
        EXPECT_EQ(unstacked.Sk_chunk_t, 4U);
        const auto pinned_k = resolve_chunks({.k_chunk_size = 256U}, masked_short, kBudget, kCores);
        EXPECT_EQ(pinned_k.heads_per_item, 1U);
        EXPECT_EQ(pinned_k.Sk_chunk_t, 8U) << "balancing must preserve the user's K/V step";

        // Unequal lengths under a mask tensor: the Q chunk divides the query length and the K/V step the key length,
        // each on its own. 32 query rows against 4096 keys keep the four-tile step (a step that had to divide both
        // lengths would drop to one tile), and a pinned k_chunk_size longer than the queries is valid.
        SDPAForwardShape cross = masked;
        cross.St = 1U;
        cross.Kt = 128U;
        const auto picked_cross = resolve_chunks({}, cross, kBudget, kCores);
        EXPECT_EQ(picked_cross.Sq_chunk_t, 1U);
        EXPECT_EQ(picked_cross.Sk_chunk_t, 4U);
        const auto pinned_cross = resolve_chunks({.k_chunk_size = 256U}, cross, kBudget, kCores);
        EXPECT_EQ(pinned_cross.Sk_chunk_t, 8U);
        EXPECT_THROW(static_cast<void>(resolve_chunks({.q_chunk_size = 64U}, cross, kBudget, kCores)), std::exception)
            << "q_chunk_size must divide the query length";
        // Odd tile counts on both axes (Sq=96, Sk=160): both chunks drop to one tile.
        cross.St = 3U;
        cross.Kt = 5U;
        const auto picked_odd_cross = resolve_chunks({}, cross, kBudget, kCores);
        EXPECT_EQ(picked_odd_cross.Sq_chunk_t, 1U);
        EXPECT_EQ(picked_odd_cross.Sk_chunk_t, 1U);
    }
}

namespace {

using ttml::metal::ops::sdpa_fw::device::SDPAForwardChunks;
using ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule;
using ttml::metal::ops::sdpa_fw::device::SDPAForwardShape;
using ttml::metal::ops::sdpa_fw::device::UnitRole;
using ttml::metal::ops::sdpa_fw::device::WorkUnit;

// What every schedule must satisfy for the kernels to compute each item exactly once and for the senders
// and mergers to find each other: full coverage, consecutive slots per item, matching semaphores, and
// The two fuzzes' draw helpers.
uint32_t pick_from(std::mt19937& rng, const std::vector<uint32_t>& choices) {
    return choices[rng() % choices.size()];
}

std::vector<uint32_t> divisors(uint32_t n) {
    std::vector<uint32_t> d;
    for (uint32_t i = 1; i <= n; ++i) {
        if (n % i == 0U) {
            d.push_back(i);
        }
    }
    return d;
}

uint32_t most_mergers_on_a_core(const ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule& s) {
    using namespace ttml::metal::ops::sdpa_fw::device;
    uint32_t most = 0;
    for (const auto& units : s.per_core) {
        uint32_t n = 0;
        for (const auto& u : units) {
            n += u.role == UnitRole::Merger ? 1U : 0U;
        }
        most = std::max(most, n);
    }
    return most;
}

// The work-list layout the three kernels decode, pinned at compile time. check_schedule below encodes
// every unit a schedule produced, which only ever exercises the field values those schedules reach: no
// schedule here fills the item, step or slot fields, and none puts more than two mergers on a core, so
// sem_idx 2 and 3 are never encoded. encode_unit and decode_unit are constexpr, so each field can be
// round-tripped at its maximum instead.
constexpr bool unit_round_trips(const sdpa_items::WorkUnitFields& u) {
    const sdpa_items::UnitWords w = sdpa_items::encode_unit(u);
    const sdpa_items::WorkUnitFields d = sdpa_items::decode_unit(w.w0, w.w1, w.w2);
    const bool whole = u.role == sdpa_items::kUnitWhole;
    return d.item == u.item && d.role == u.role && d.num_partials == u.num_partials && d.sem_idx == u.sem_idx &&
           d.slot == u.slot && d.merger_x == u.merger_x && d.merger_y == u.merger_y &&
           d.num_items == (whole ? u.num_items : 1U) && d.step_begin == (whole ? 0U : u.step_begin) &&
           d.step_end == (whole ? 0U : u.step_end);
}

constexpr uint32_t kItemMax = sdpa_items::unit_field_max(sdpa_items::kUnitItemBits);
constexpr uint32_t kPartialsMax = sdpa_items::unit_field_max(sdpa_items::kUnitPartialsBits);
constexpr uint32_t kStepMax = sdpa_items::unit_field_max(sdpa_items::kUnitStepBits);
constexpr uint32_t kSlotMax = sdpa_items::unit_field_max(sdpa_items::kUnitSlotBits);
constexpr uint32_t kNocMax = sdpa_items::unit_field_max(sdpa_items::kUnitNocBits);

// A whole run at the top of every field it uses.
static_assert(unit_round_trips(
    sdpa_items::WorkUnitFields{.item = kItemMax, .role = sdpa_items::kUnitWhole, .num_items = 0xFFFFFFFFU}));
// A sender and a merger at the top of theirs, on each of the four semaphores a core can hold -- including
// sem_idx 2 and 3, which no schedule in this file reaches.
static_assert(unit_round_trips(sdpa_items::WorkUnitFields{
    .item = kItemMax,
    .role = sdpa_items::kUnitSender,
    .step_begin = kStepMax,
    .step_end = kStepMax,
    .sem_idx = 0U,
    .slot = kSlotMax,
    .merger_x = kNocMax,
    .merger_y = kNocMax}));
static_assert(unit_round_trips(
    sdpa_items::WorkUnitFields{.role = sdpa_items::kUnitMerger, .num_partials = kPartialsMax, .sem_idx = 2U}));
static_assert(unit_round_trips(
    sdpa_items::WorkUnitFields{.role = sdpa_items::kUnitMerger, .num_partials = kPartialsMax, .sem_idx = 3U}));
// Every field at its maximum at once must still survive the three words.
static_assert(unit_round_trips(sdpa_items::WorkUnitFields{
    .item = kItemMax,
    .role = sdpa_items::kUnitMerger,
    .step_begin = kStepMax,
    .step_end = kStepMax,
    .num_partials = kPartialsMax,
    .sem_idx = sdpa_items::kMaxMergersPerCore - 1U,
    .slot = kSlotMax,
    .merger_x = kNocMax,
    .merger_y = kNocMax}));

// senders before whole items before mergers on every core.
void check_schedule(
    const SDPAForwardShape& shape,
    const SDPAForwardChunks& chunks,
    const SDPAForwardSchedule& schedule,
    uint32_t max_pieces) {
    using namespace ttml::metal::ops::sdpa_fw::device;
    const uint32_t total_items = num_work_items(shape, chunks);
    // Every unit must fit the three runtime-arg words (append_unit_words throws otherwise).
    for (const auto& units : schedule.per_core) {
        for (const WorkUnit& unit : units) {
            std::vector<uint32_t> words;
            EXPECT_NO_THROW(append_unit_words(words, unit, /* merger_noc_x */ 0U, /* merger_noc_y */ 0U));
            EXPECT_EQ(words.size(), kWordsPerUnit);
        }
    }
    std::vector<uint32_t> whole_count(total_items, 0U);
    struct Cut {
        std::vector<std::pair<uint32_t, uint32_t>> ranges;  // step ranges of every piece
        std::vector<uint32_t> sender_slots;
        std::vector<uint32_t> sender_sems;
        std::vector<uint32_t> sender_merger_cores;
        std::optional<WorkUnit> merger;
        uint32_t merger_core = 0;
    };
    std::map<uint32_t, Cut> cuts;
    std::set<uint32_t> slots;
    for (uint32_t core = 0; core < schedule.per_core.size(); ++core) {
        auto rank = [](UnitRole role) { return role == UnitRole::Sender ? 0 : role == UnitRole::Whole ? 1 : 2; };
        int last_rank = 0;
        std::set<uint32_t> sems_on_core;
        for (const WorkUnit& unit : schedule.per_core[core]) {
            EXPECT_GE(rank(unit.role), last_rank) << "core " << core << ": senders, then whole items, then mergers";
            last_rank = rank(unit.role);
            if (unit.role == UnitRole::Whole) {
                ASSERT_LE(unit.item + unit.num_items, total_items);
                for (uint32_t item = unit.item; item < unit.item + unit.num_items; ++item) {
                    ++whole_count[item];
                }
                continue;
            }
            ASSERT_LT(unit.item, total_items);
            Cut& cut = cuts[unit.item];
            cut.ranges.emplace_back(unit.step_begin, unit.step_end);
            EXPECT_LT(unit.step_begin, unit.step_end) << "empty piece";
            if (unit.role == UnitRole::Sender) {
                EXPECT_TRUE(slots.insert(unit.slot).second) << "slot " << unit.slot << " used twice";
                EXPECT_LT(unit.slot, schedule.num_slots);
                cut.sender_slots.push_back(unit.slot);
                cut.sender_sems.push_back(unit.sem_idx);
                cut.sender_merger_cores.push_back(unit.merger_core);
            } else {
                EXPECT_FALSE(cut.merger.has_value()) << "item " << unit.item << " has two mergers";
                EXPECT_TRUE(sems_on_core.insert(unit.sem_idx).second) << "core " << core << " reuses a semaphore";
                EXPECT_LT(unit.sem_idx, kMaxMergersPerCore);
                cut.merger = unit;
                cut.merger_core = core;
            }
        }
    }
    EXPECT_EQ(slots.size(), schedule.num_slots) << "every slot belongs to one sender";
    for (uint32_t item = 0; item < total_items; ++item) {
        const auto cut = cuts.find(item);
        if (cut == cuts.end()) {
            EXPECT_EQ(whole_count[item], 1U) << "item " << item << " is computed " << whole_count[item] << " times";
            continue;
        }
        EXPECT_EQ(whole_count[item], 0U) << "item " << item << " is both cut and whole";
        Cut& c = cut->second;
        ASSERT_TRUE(c.merger.has_value()) << "item " << item << " is cut but has no merger";
        EXPECT_EQ(c.merger->num_partials, c.sender_slots.size());
        EXPECT_LE(c.ranges.size(), max_pieces);
        EXPECT_GE(c.ranges.size(), 2U);
        std::sort(c.ranges.begin(), c.ranges.end());
        uint32_t next = 0;
        for (const auto& [begin, end] : c.ranges) {
            EXPECT_EQ(begin, next) << "item " << item << ": pieces must tile its K/V steps";
            next = end;
        }
        EXPECT_EQ(next, num_kv_steps(shape, chunks, item)) << "item " << item << ": pieces must cover every step";
        // The merger owns the band the diagonal crosses, so every sender's steps lie below the diagonal of
        // every row of the item and no piece ever sees a row masked end to end. The item's first row tile
        // is the strictest: a sender's last step must end at or before it.
        const uint32_t first_row_tile =
            sdpa_items::first_row_tile_of(item, shape.St / chunks.Sq_chunk_t, chunks.Sq_chunk_t);
        const uint32_t below_band = first_row_tile / chunks.Sk_chunk_t;
        ASSERT_TRUE(c.merger.has_value());
        EXPECT_LE(c.merger->step_begin, below_band)
            << "item " << item << ": the merger must own the whole diagonal band, from step " << below_band;
        std::sort(c.sender_slots.begin(), c.sender_slots.end());
        for (uint32_t k = 0; k < c.sender_slots.size(); ++k) {
            EXPECT_EQ(c.sender_slots[k], c.merger->slot + k) << "item " << item << ": slots must follow the merger's";
            EXPECT_EQ(c.sender_sems[k], c.merger->sem_idx)
                << "item " << item << ": a sender bumps its merger's semaphore";
            EXPECT_EQ(c.sender_merger_cores[k], c.merger_core)
                << "item " << item << ": a sender targets its merger's core";
        }
    }
}

SDPAForwardShape causal_shape(uint32_t batch, uint32_t q_heads, uint32_t kv_heads, uint32_t St, uint32_t Wt) {
    return SDPAForwardShape{
        .batch = batch,
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .St = St,
        .Kt = St,
        .qWt = Wt,
        .vWt = Wt,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .has_gate = false,
        .return_intermediates = true};
}

uint32_t count_role(const SDPAForwardSchedule& schedule, UnitRole role) {
    uint32_t n = 0;
    for (const auto& units : schedule.per_core) {
        for (const auto& unit : units) {
            n += unit.role == role ? 1U : 0U;
        }
    }
    return n;
}

}  // namespace

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_Schedule) {
    // The scheduler is pure, so its invariants are checked on the host for the cases the device tests can
    // not reach: many pieces per item, two mergers on one core, the runtime-arg fallback.
    using namespace ttml::metal::ops::sdpa_fw::device;
    constexpr uint32_t kCores = 120U;

    // Enough items per core: nothing is cut, every core gets whole items.
    const SDPAForwardShape tinyllama = causal_shape(1U, 32U, 4U, 64U, 2U);
    const SDPAForwardChunks sq4sk8{.Sq_chunk_t = 4U, .Sk_chunk_t = 8U, .heads_per_item = 1U};
    const SDPAForwardChunks sq4sk1{.Sq_chunk_t = 4U, .Sk_chunk_t = 1U, .heads_per_item = 1U};
    const SDPAForwardSchedule uncut = make_schedule(tinyllama, sq4sk8, kCores, kDefaultMaxPieces);
    EXPECT_EQ(uncut.num_slots, 0U);
    EXPECT_EQ(count_role(uncut, UnitRole::Sender), 0U);
    EXPECT_EQ(uncut.per_core.size(), kCores);
    check_schedule(tinyllama, sq4sk8, uncut, kDefaultMaxPieces);

    // Two heads, S=2048: the late items are cut. Only items heavier than a core's fair share are cut, so the
    // scratch slots (one per sender) stay under the core count: that bounds the scratch the program owns.
    const SDPAForwardShape two_heads = causal_shape(1U, 2U, 2U, 64U, 2U);
    const SDPAForwardSchedule cut = make_schedule(two_heads, sq4sk8, kCores, kDefaultMaxPieces);
    EXPECT_GT(cut.num_slots, 0U);
    EXPECT_LT(cut.num_slots, kCores);
    EXPECT_EQ(count_role(cut, UnitRole::Sender), cut.num_slots);
    EXPECT_GT(count_role(cut, UnitRole::Merger), 0U);
    check_schedule(two_heads, sq4sk8, cut, kDefaultMaxPieces);

    // Items at one to two per core: cutting would put the mergers on cores the whole items already fill, so
    // the model rates the uncut schedule faster and make_schedule keeps it (8 heads / 2 kv, S=2048, D=128:
    // 128 items on 80 cores); on the full grid the cut wins.
    const SDPAForwardShape tp4 = causal_shape(1U, 8U, 2U, 64U, 4U);
    const SDPAForwardChunks sq4sk4{.Sq_chunk_t = 4U, .Sk_chunk_t = 4U, .heads_per_item = 1U};
    const SDPAForwardSchedule crowded = make_schedule(tp4, sq4sk4, 80U, kDefaultMaxPieces);
    EXPECT_EQ(crowded.num_slots, 0U) << "cutting at 1.6 items per core loses; the schedule must not cut";
    EXPECT_GT(crowded.predicted_us, 0.0);
    check_schedule(tp4, sq4sk4, crowded, kDefaultMaxPieces);
    const SDPAForwardSchedule roomy = make_schedule(tp4, sq4sk4, kCores, kDefaultMaxPieces);
    EXPECT_GT(roomy.num_slots, 0U);
    EXPECT_LT(roomy.predicted_us, make_schedule(tp4, sq4sk4, kCores, 1U).predicted_us);
    check_schedule(tp4, sq4sk4, roomy, kDefaultMaxPieces);

    // Equal items on as many cores: the fair share is an item's cost up to a rounding, and a tie must not
    // cut every item in two (3 heads, S=128, one-chunk items of 4 steps on 3 cores).
    const SDPAForwardShape equal_items = causal_shape(1U, 3U, 3U, 4U, 1U);
    const SDPAForwardSchedule tie = make_schedule(equal_items, sq4sk1, 3U, kDefaultMaxPieces);
    EXPECT_EQ(tie.num_slots, 0U) << "equal items on as many cores must not be cut";
    EXPECT_EQ(tie.per_core.size(), 3U);
    check_schedule(equal_items, sq4sk1, tie, kDefaultMaxPieces);

    // max_pieces = 1 never cuts.
    const SDPAForwardSchedule one_piece = make_schedule(two_heads, sq4sk8, kCores, 1U);
    EXPECT_EQ(one_piece.num_slots, 0U);
    check_schedule(two_heads, sq4sk8, one_piece, 1U);

    // One head with one K tile per step: items of up to 64 steps cut into many pieces, more partials than
    // any device test reaches.
    const SDPAForwardShape one_head = causal_shape(1U, 1U, 1U, 64U, 2U);
    const SDPAForwardSchedule many = make_schedule(one_head, sq4sk1, kCores, 16U);
    uint32_t most_partials = 0;
    for (const auto& units : many.per_core) {
        for (const auto& unit : units) {
            most_partials = std::max(most_partials, unit.num_partials);
        }
    }
    EXPECT_GT(most_partials, 3U);
    EXPECT_LT(many.num_slots, kCores);
    check_schedule(one_head, sq4sk1, many, 16U);

    // The most pieces an item can be cut into, 63: two items over a 1024-tile sequence at one K tile per
    // step, so the second item has 1024 steps and its first row tile is 512, leaving the senders 512 steps
    // below the diagonal band. On 120 cores it gets 62 senders and a merger with 62 partials, the top of
    // the six-bit num_partials field, which check_schedule encodes. (An item that is the whole sequence
    // cannot be cut at all: its first row is row 0, so every step past the first lies past that row's
    // diagonal and only the merger may own them.)
    const SDPAForwardShape one_item = causal_shape(1U, 1U, 1U, 1024U, 1U);
    const SDPAForwardChunks whole_seq{.Sq_chunk_t = 512U, .Sk_chunk_t = 1U, .heads_per_item = 1U};
    const SDPAForwardSchedule most = make_schedule(one_item, whole_seq, kCores, kMaxPieces);
    EXPECT_EQ(most.num_slots, kMaxPieces - 1U);
    EXPECT_EQ(count_role(most, UnitRole::Sender), kMaxPieces - 1U);
    EXPECT_EQ(count_role(most, UnitRole::Merger), 1U);
    check_schedule(one_item, whole_seq, most, kMaxPieces);

    // Two mergers on one core, so the second waits on the core's next semaphore: one head, S=768, one-row
    // chunks of three K/V tiles, on 31 cores. Their senders carry the merger's semaphore index.
    const SDPAForwardShape one_head_short = causal_shape(1U, 1U, 1U, 24U, 1U);
    const SDPAForwardChunks sq1sk3{.Sq_chunk_t = 1U, .Sk_chunk_t = 3U, .heads_per_item = 1U};
    const SDPAForwardSchedule two_mergers = make_schedule(one_head_short, sq1sk3, 31U, kDefaultMaxPieces);
    uint32_t highest_sem_idx = 0;
    for (const auto& units : two_mergers.per_core) {
        for (const auto& unit : units) {
            if (unit.role == UnitRole::Merger) {
                highest_sem_idx = std::max(highest_sem_idx, unit.sem_idx);
            }
        }
    }
    const uint32_t mergers_on_a_core = most_mergers_on_a_core(two_mergers);
    EXPECT_GE(mergers_on_a_core, 2U) << "the shape must put two mergers on one core";
    EXPECT_EQ(highest_sem_idx + 1U, mergers_on_a_core) << "a core's mergers take its semaphores in turn";
    check_schedule(one_head_short, sq1sk3, two_mergers, kDefaultMaxPieces);

    // More cores than items with no cuts allowed: one core per item.
    const SDPAForwardSchedule few_items = make_schedule(two_heads, sq4sk8, kCores, 1U);
    EXPECT_EQ(few_items.per_core.size(), num_work_items(two_heads, sq4sk8));

    // Longest-first scatters equal-cost items across the cores, so with far more items than the runtime
    // args can list per core the schedule falls back to heavy/light chunk pairs: every core gets the same
    // number of K/V steps within one pair, folded into a few runs.
    const SDPAForwardShape many_items = causal_shape(2U, 32U, 32U, 256U, 2U);
    const SDPAForwardChunks sq1sk8{.Sq_chunk_t = 1U, .Sk_chunk_t = 8U, .heads_per_item = 1U};
    const SDPAForwardSchedule paired = make_schedule(many_items, sq1sk8, kCores, kDefaultMaxPieces);
    const uint32_t total = num_work_items(many_items, sq1sk8);
    ASSERT_EQ(paired.per_core.size(), kCores);
    EXPECT_EQ(paired.num_slots, 0U);
    uint64_t min_steps = std::numeric_limits<uint64_t>::max();
    uint64_t max_steps = 0;
    for (const auto& units : paired.per_core) {
        EXPECT_LE(units.size(), 4U) << "pairs of one stack fold into runs";
        uint64_t steps = 0;
        for (const WorkUnit& unit : units) {
            for (uint32_t item = unit.item; item < unit.item + unit.num_items; ++item) {
                steps += num_kv_steps(many_items, sq1sk8, item);
            }
        }
        min_steps = std::min(min_steps, steps);
        max_steps = std::max(max_steps, steps);
    }
    // 16384 items on 120 cores: 136 or 137 items each, one pair's worth of steps apart at most.
    EXPECT_LE(max_steps - min_steps, static_cast<uint64_t>(num_kv_steps(many_items, sq1sk8, total - 1U) + 1U));
    check_schedule(many_items, sq1sk8, paired, kDefaultMaxPieces);
}

// Ring SDPA must run the program it ran before the chunk knobs and the scheduler (its only device test is
// the Galaxy ring test). Its config pins main's chunking and asks for main's placement; here the schedule
// the factory builds for it is compared with main's work split, written out from main's program factory:
// causal, an even number of tile-rows and at least as many heavy/light pairs as cores -> core c gets a
// contiguous block of pairs (the first total % cores cores one more), pair p of sequence s being rows p
// and St - 1 - p; otherwise split_work_to_cores over the rows. Items are rows here, so the sets match.
TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_RingRunsMainProgram) {
    using namespace ttml::metal::ops::sdpa_fw::device;
    using ttml::metal::ops::ring_sdpa_fw::ring_chunking;
    constexpr uint64_t kAnyBudget = 1ULL << 40U;
    uint32_t checked = 0;
    uint32_t paired_cases = 0;
    for (const uint32_t cores : {120U, 130U}) {
        for (const uint32_t St : {1U, 2U, 3U, 4U, 6U, 8U, 16U, 64U, 128U}) {
            for (const auto& [batch, heads] :
                 std::vector<std::pair<uint32_t, uint32_t>>{{1U, 1U}, {1U, 8U}, {2U, 32U}, {4U, 32U}}) {
                const SDPAForwardShape shape = causal_shape(batch, heads, heads, St, 2U);
                const auto config = ring_chunking(St * 32U);
                // main's pick_sk_chunk_t: the largest of 4, 2, 1 that divides St; one row per item.
                const uint32_t main_sk = St % 4U == 0U ? 4U : (St % 2U == 0U ? 2U : 1U);
                const SDPAForwardChunks chunks = resolve_chunks(config, shape, kAnyBudget, cores);
                EXPECT_EQ(chunks.Sq_chunk_t, 1U);
                EXPECT_EQ(chunks.Sk_chunk_t, main_sk);
                EXPECT_EQ(chunks.heads_per_item, 1U);
                EXPECT_FALSE(may_split(config, shape));

                const SDPAForwardSchedule schedule = schedule_for(config, shape, chunks, cores);
                EXPECT_EQ(schedule.num_slots, 0U);
                EXPECT_EQ(count_role(schedule, UnitRole::Sender), 0U);
                EXPECT_EQ(count_role(schedule, UnitRole::Merger), 0U);
                check_schedule(shape, chunks, schedule, 1U);

                const uint32_t NC = batch * heads;
                const uint32_t total_rows = NC * St;
                const uint32_t total_pairs = NC * (St / 2U);
                const bool balanced = St % 2U == 0U && total_pairs >= cores;
                std::vector<std::vector<uint32_t>> expected;
                if (balanced) {
                    ++paired_cases;
                    expected.resize(cores);
                    uint32_t pair = 0;
                    for (uint32_t core = 0; core < cores; ++core) {
                        const uint32_t n = total_pairs / cores + (core < total_pairs % cores ? 1U : 0U);
                        for (uint32_t p = pair; p < pair + n; ++p) {
                            const uint32_t seq = p / (St / 2U);
                            const uint32_t row = p % (St / 2U);
                            expected[core].push_back(seq * St + row);
                            expected[core].push_back(seq * St + St - 1U - row);
                        }
                        pair += n;
                    }
                } else {
                    const uint32_t used = std::min(cores, total_rows);
                    expected.resize(used);
                    uint32_t row = 0;
                    for (uint32_t core = 0; core < used; ++core) {
                        const uint32_t n = total_rows / used + (core < total_rows % used ? 1U : 0U);
                        for (uint32_t r = row; r < row + n; ++r) {
                            expected[core].push_back(r);
                        }
                        row += n;
                    }
                }
                ASSERT_EQ(schedule.per_core.size(), expected.size())
                    << "St=" << St << " batch=" << batch << " heads=" << heads << " cores=" << cores;
                for (uint32_t core = 0; core < expected.size(); ++core) {
                    std::vector<uint32_t> got;
                    for (const WorkUnit& unit : schedule.per_core[core]) {
                        for (uint32_t item = unit.item; item < unit.item + unit.num_items; ++item) {
                            got.push_back(item);
                        }
                    }
                    std::sort(got.begin(), got.end());
                    std::sort(expected[core].begin(), expected[core].end());
                    EXPECT_EQ(got, expected[core]) << "St=" << St << " batch=" << batch << " heads=" << heads
                                                   << " cores=" << cores << " core=" << core;
                }
                ++checked;
            }
        }
    }
    EXPECT_EQ(checked, 2U * 9U * 4U);
    EXPECT_GE(paired_cases, 20U) << "the ring shards here must reach main's paired mode";
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_WideHeadsKeepPairs) {
    // At D = 256 an uncut causal schedule is main's heavy/light pairs, not longest first (kPairsFromQkTiles in
    // sdpa_fw_config.cpp): Qwen3.8 TP4 at S = 8k ran 7.6% slower placed longest first. A schedule that cuts
    // stays free to (Qwen3.8 TP4 at S = 1k), and D = 128 keeps longest first.
    using namespace ttml::metal::ops::sdpa_fw::device;
    constexpr uint64_t budget = 1'300'000U;  // a test budget a little under a Blackhole core's L1, as DefaultPick
    const auto items_per_core = [](const SDPAForwardSchedule& schedule) {
        std::vector<std::vector<uint32_t>> items(schedule.per_core.size());
        for (uint32_t core = 0; core < schedule.per_core.size(); ++core) {
            for (const WorkUnit& unit : schedule.per_core[core]) {
                for (uint32_t item = unit.item; item < unit.item + unit.num_items; ++item) {
                    items[core].push_back(item);
                }
            }
            std::sort(items[core].begin(), items[core].end());
        }
        return items;
    };
    for (const uint32_t cores : {110U, 130U}) {
        SCOPED_TRACE(fmt::format("{} cores", cores));
        // Qwen3.8 TP4 at 8k and 16k, Gemma-7B at 8k: D = 256, uncut.
        for (const auto& [heads, St] :
             std::vector<std::pair<uint32_t, uint32_t>>{{6U, 256U}, {6U, 512U}, {16U, 256U}}) {
            SCOPED_TRACE(fmt::format("Hq={} St={}", heads, St));
            const SDPAForwardShape shape = causal_shape(1U, heads, heads == 6U ? 1U : heads, St, 8U);
            const ttml::metal::SDPAForwardProgramConfig config{};
            const SDPAForwardChunks chunks = resolve_chunks(config, shape, budget, cores);
            const SDPAForwardSchedule picked = schedule_for(config, shape, chunks, cores);
            EXPECT_EQ(picked.num_slots, 0U);
            check_schedule(shape, chunks, picked, 1U);
            const SDPAForwardSchedule pairs = make_schedule(shape, chunks, cores, 1U, /* causal_pairs */ true);
            EXPECT_EQ(items_per_core(picked), items_per_core(pairs)) << "an uncut D = 256 schedule is main's pairs";
            // The same shape at D = 128 goes longest first.
            const SDPAForwardShape narrow = causal_shape(1U, heads, heads == 6U ? 1U : heads, St, 4U);
            const SDPAForwardSchedule lpt = make_schedule(narrow, chunks, cores, kDefaultMaxPieces);
            EXPECT_NE(items_per_core(lpt), items_per_core(make_schedule(narrow, chunks, cores, 1U, true)));
        }
        // Qwen3.8 TP4 at 1k still cuts.
        const SDPAForwardShape short_shape = causal_shape(1U, 6U, 1U, 32U, 8U);
        const ttml::metal::SDPAForwardProgramConfig config{};
        const SDPAForwardChunks chunks = resolve_chunks(config, short_shape, budget, cores);
        EXPECT_GT(schedule_for(config, short_shape, chunks, cores).num_slots, 0U);
    }
}

// main's program on device, through the single-chip op: a shard that reaches the paired placement (144
// pairs over the grid) and one that falls back to blocks of rows (4 pairs on 8 cores). Nightly: 16 s, and
// NIGHTLY_RingChunking_SingleDevice already runs the rows placement; the host-side ring coverage above
// stays blocking.
TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_RingProgramOnDevice) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml::metal::ops::sdpa_fw::device;
    using ttml::metal::ops::ring_sdpa_fw::ring_chunking;
    auto* device = &ttml::autograd::ctx().get_device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t cores = static_cast<uint32_t>(grid.x * grid.y);
    struct Shard {
        uint32_t batch;
        uint32_t heads;
        uint32_t S;
        bool paired;
    };
    for (const Shard shard : {Shard{1U, 18U, 512U, true}, Shard{1U, 1U, 256U, false}}) {
        const uint32_t St = shard.S / 32U;
        const auto config = ring_chunking(St * 32U);
        const SDPAForwardShape shape = causal_shape(shard.batch, shard.heads, shard.heads, St, 1U);
        const auto chunks = resolve_chunks(config, shape, ttml::metal::available_l1_bytes(*device), cores);
        const SDPAForwardSchedule schedule = schedule_for(config, shape, chunks, cores);
        ASSERT_EQ(schedule.num_slots, 0U);
        const uint32_t pairs = shard.batch * shard.heads * (St / 2U);
        ASSERT_EQ(pairs >= cores, shard.paired) << "the shard must land in the intended placement";
        ASSERT_EQ(schedule.per_core.size(), shard.paired ? cores : std::min(cores, shard.batch * shard.heads * St));
        run_sdpa_test(SDPATestConfig{
            .batch_size = shard.batch,
            .sequence_length = shard.S,
            .query_dim = shard.heads * 32U,
            .key_value_dim = shard.heads * 32U,
            .num_query_heads = shard.heads,
            .num_key_heads = shard.heads,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .program_config = config,
            .test_name =
                shard.paired ? "ChunkKnobs_RingProgramOnDevice_Paired" : "ChunkKnobs_RingProgramOnDevice_Rows"});
    }
}

// The production pick (four-row chunks, eight K/V tiles) only lands on device when the items keep the
// cores busy; every other blocking shape is too small for that and resolves to one-row chunks. B is sized
// from the grid: S=512 gives four chunks per sequence, so B*H = cores/2 + 2 sequences give about two items
// per core, as TinyLlama has. D=32 keeps the host references cheap; the pick does not depend on it below 128.
TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_DefaultPairedOnDevice) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml::metal::ops::sdpa_fw::device;
    constexpr uint32_t H = 2U, S = 512U, D = 32U;
    auto* device = &ttml::autograd::ctx().get_device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t cores = static_cast<uint32_t>(grid.x * grid.y);
    const uint32_t B = (cores / 2U + 2U + H - 1U) / H;
    const SDPAForwardShape shape{
        .batch = B,
        .q_heads = H,
        .kv_heads = H,
        .St = S / 32U,
        .Kt = S / 32U,
        .qWt = D / 32U,
        .vWt = D / 32U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .has_gate = false,
        .return_intermediates = true};
    const auto picked = resolve_chunks({}, shape, ttml::metal::available_l1_bytes(*device), cores);
    ASSERT_EQ(picked.Sq_chunk_t, 4U) << "the shape must take the production pick";
    ASSERT_EQ(picked.Sk_chunk_t, 8U);
    ASSERT_GE(num_work_items(shape, picked), cores) << "an item per core, so the pick keeps four rows";
    run_sdpa_test(SDPATestConfig{
        .batch_size = B,
        .sequence_length = S,
        .query_dim = H * D,
        .key_value_dim = H * D,
        .num_query_heads = H,
        .num_key_heads = H,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_DefaultPairedOnDevice"});
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_DefaultFitsLargeHeadDim) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    run_sdpa_test(SDPATestConfig{
        .batch_size = 1U,
        .sequence_length = 256U,
        .query_dim = 1024U,  // 2 heads * 512
        .key_value_dim = 1024U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_DefaultFitsLargeHeadDim"});
    // At D=1024 the split units' CBs do not fit beside even one-tile chunks: the default config must still
    // run, uncut, instead of being refused by validate for knobs that are not pinned.
    using namespace ttml::metal::ops::sdpa_fw::device;
    const SDPATestConfig wide{
        .batch_size = 1U,
        .sequence_length = 256U,
        .query_dim = 2048U,  // 2 heads * 1024
        .key_value_dim = 2048U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_DefaultWideHeadsRunUncut"};
    const auto [shape, chunks] = host_shape_and_chunks(wide);
    EXPECT_FALSE(chunks.allow_split) << "the partials' CBs can not fit beside D=1024 chunks";
    EXPECT_EQ(host_schedule(wide).num_slots, 0U) << "a chunking without room for the partials must not cut";
    SDPATestConfig pinned = wide;
    pinned.program_config = {.q_chunk_size = 32U, .k_chunk_size = 32U, .heads_per_item = 1U};
    pinned.test_name = "ChunkKnobs_PinnedWideHeadsRunUncut";
    EXPECT_EQ(host_schedule(pinned).num_slots, 0U);
}

// The default-pick D=1024 shape above on device. The host-side checks are what guard the behaviour this is
// about (the pick giving up the cut rather than refusing the shape), so only the pick runs, nightly.
TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_DefaultWideHeadsRunUncut) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    const SDPATestConfig wide{
        .batch_size = 1U,
        .sequence_length = 256U,
        .query_dim = 2048U,  // 2 heads * 1024
        .key_value_dim = 2048U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "ChunkKnobs_DefaultWideHeadsRunUncut"};
    run_sdpa_test(wide);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_Rejected) {
    using namespace ttml;
    const uint32_t S = 256U;
    const std::array<std::size_t, 4> shape{1U, 2U, S, 64U};
    auto make = [&](uint32_t seed) {
        return core::from_xtensor(
            test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), &autograd::ctx().get_device());
    };
    auto query = make(1U);
    auto key = make(2U);
    auto value = make(3U);
    auto run_cfg = [&](const metal::SDPAForwardProgramConfig& program_config) {
        return metal::sdpa_fw(
            query,
            key,
            value,
            metal::AttentionMaskType::Causal,
            std::nullopt,
            0.0F,
            false,
            std::nullopt,
            program_config);
    };
    auto run = [&](uint32_t q_chunk_size, uint32_t k_chunk_size, uint32_t heads_per_item = 0U) {
        return run_cfg({.q_chunk_size = q_chunk_size, .k_chunk_size = k_chunk_size, .heads_per_item = heads_per_item});
    };
    EXPECT_NO_THROW(run(0U, 0U));
    EXPECT_THAT([&] { run(48U, 0U); }, ThrowsMessage<std::exception>(HasSubstr("q_chunk_size (48)")));
    EXPECT_THAT([&] { run(0U, 48U); }, ThrowsMessage<std::exception>(HasSubstr("k_chunk_size (48)")));
    EXPECT_THAT([&] { run(96U, 0U); }, ThrowsMessage<std::exception>(HasSubstr("q_chunk_size (96)")));
    EXPECT_THAT([&] { run(0U, 2U * S); }, ThrowsMessage<std::exception>(HasSubstr("k_chunk_size (512)")));
    EXPECT_THAT([&] { run(0U, 0U, 2U); }, ThrowsMessage<std::exception>(HasSubstr("heads_per_item (2)")));
    EXPECT_THAT([&] { run_cfg({.max_pieces = 64U}); }, ThrowsMessage<std::exception>(HasSubstr("max_pieces (64)")));
    EXPECT_THAT(
        [&] { run_cfg({.num_cores = 100000U}); }, ThrowsMessage<std::exception>(HasSubstr("num_cores (100000)")));

    // Head dim 512 with whole-sequence chunks: the circular buffers do not fit L1.
    const std::array<std::size_t, 4> wide_shape{1U, 2U, S, 512U};
    auto make_wide = [&](uint32_t seed) {
        return core::from_xtensor(
            test_utils::make_uniform_xarray<float>(wide_shape, -1.0F, 1.0F, seed), &autograd::ctx().get_device());
    };
    auto wide_query = make_wide(4U);
    auto wide_key = make_wide(5U);
    auto wide_value = make_wide(6U);
    EXPECT_THAT(
        [&] {
            metal::sdpa_fw(
                wide_query,
                wide_key,
                wide_value,
                metal::AttentionMaskType::Causal,
                std::nullopt,
                0.0F,
                false,
                std::nullopt,
                {.q_chunk_size = S, .k_chunk_size = S});
        },
        ThrowsMessage<std::exception>(HasSubstr("SDPA forward circular buffers need")))
        << "a user config that overflows L1 must be refused with a message, not die in the allocator";

    // validate rejects a config that cannot fit even with the unset chunk sizes at one tile, and accepts one
    // that fits at the floor, without building a program.
    {
        using namespace ttml::metal::ops::sdpa_fw::device;
        const SDPAForwardShape wide = shape_of(
            wide_query,
            wide_key,
            wide_value,
            metal::AttentionMaskType::Causal,
            /*has_gate=*/false,
            /*return_intermediates=*/false);
        const uint64_t budget = ttml::metal::available_l1_bytes(ttml::autograd::ctx().get_device());
        const auto grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
        const uint32_t kGridCores = grid.x * grid.y;
        EXPECT_THAT(
            [&] { check_chunks({.q_chunk_size = S}, wide, budget, kGridCores); },
            ThrowsMessage<std::exception>(HasSubstr("SDPA forward circular buffers need")));
        EXPECT_NO_THROW(check_chunks({.k_chunk_size = 32U}, wide, budget, kGridCores));
        // main's placement never cuts, so it refuses a max_pieces above one.
        EXPECT_THAT(
            [&] { check_chunks({.max_pieces = 2U, .causal_pairs = true}, wide, budget, kGridCores); },
            ThrowsMessage<std::exception>(HasSubstr("causal_pairs never cuts")));
        EXPECT_NO_THROW(check_chunks({.causal_pairs = true}, wide, budget, kGridCores));
        // The work list numbers items in a 20-bit field: one tile-row of one head is the most items.
        SDPAForwardShape too_many = wide;
        too_many.batch = 1U;
        too_many.q_heads = 32U;
        too_many.kv_heads = 32U;
        too_many.St = 32768U;  // 32 * 32768 = 2^20 items fit
        too_many.Kt = 32768U;
        EXPECT_NO_THROW(check_chunks({}, too_many, budget, kGridCores));
        too_many.St = 32769U;
        too_many.Kt = 32769U;
        EXPECT_THAT(
            [&] { check_chunks({}, too_many, budget, kGridCores); },
            ThrowsMessage<std::exception>(HasSubstr("exceeds the work list's item range")));
        EXPECT_NO_THROW(check_chunks({}, wide, budget, kGridCores));
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_ProgramCacheMissAndHit) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Two chunkings on the same tensors are two cached programs; the first one again is a hit, also on a
    // second set of inputs at other addresses. The first chunking splits, so the hit reuses the cached
    // program's scratch tensor, its semaphores (reset by every merger) and its slots; the second does not
    // cut, so the two agree to the uncut cross-chunking bound.
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    const SDPATestConfig shape_config{
        .batch_size = 1U,
        .sequence_length = 1024U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = metal::AttentionMaskType::Causal,
        .return_intermediates = false};
    const std::array<std::size_t, 4> shape{1U, 2U, 1024U, 64U};
    const SplitDeviceInputs first = on_device(split_host_inputs(shape, 1U));
    // The second set's host copies feed the anticausal reference below. Both sets stay alive: other addresses.
    const SplitHostInputs second_host = split_host_inputs(shape, 4U);
    const SplitDeviceInputs second = on_device(second_host);
    const xt::xarray<float>&second_q = second_host.query, &second_k = second_host.key, &second_v = second_host.value;
    auto run = [&](const metal::SDPAForwardProgramConfig& cfg, const SplitDeviceInputs& in) {
        return run_causal_split(cfg, in);
    };
    const metal::SDPAForwardProgramConfig a{.q_chunk_size = 64U, .k_chunk_size = 128U};
    const metal::SDPAForwardProgramConfig a_unsplit{.q_chunk_size = 64U, .k_chunk_size = 128U, .max_pieces = 1U};
    const metal::SDPAForwardProgramConfig b{.q_chunk_size = 128U, .k_chunk_size = 256U, .max_pieces = 1U};
    SDPATestConfig split_config = shape_config;
    split_config.program_config = a;
    const auto split_schedule = host_schedule(split_config);
    ASSERT_GT(split_schedule.num_slots, 0U) << "the twice-run config must split";
    const auto entries0 = device->num_program_cache_entries();
    const xt::xarray<float> out_a = run(a, first);
    const auto entries_a = device->num_program_cache_entries();
    ASSERT_GT(entries_a, entries0) << "first config did not populate the cache";
    const xt::xarray<float> out_b = run(b, first);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 1U) << "second config must miss: different program";
    const xt::xarray<float> out_a_second = run(a, second);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 1U) << "first config on new inputs must hit";
    const xt::xarray<float> out_a_again = run(a, first);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 1U) << "first config again must hit";
    EXPECT_TRUE(xt::all(xt::equal(out_a, out_a_again))) << "cache hit must reproduce the first run";
    EXPECT_LT(xt::mean(xt::abs(out_a - out_b))(), kCrossChunkingMeanAbsTol) << "both chunkings compute the same op";

    // Same shapes at other addresses: the hits must compute the new inputs. The hits agreeing with each other
    // would not show a stale Q/K/V address (both would be wrong the same way), so the reference is a program
    // run for the first time on these tensors, a miss whose addresses are set from scratch: the uncut
    // chunking of a, which also checks that the hit merged its partials right.
    const xt::xarray<float> out_a_second_unsplit = run(a_unsplit, second);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 2U) << "the uncut config must miss";
    EXPECT_FALSE(xt::allclose(out_a_second, out_a, 1e-3F, 1e-3F)) << "hit reproduced the first inputs: stale addresses";
    expect_split_matches_unsplit(
        out_a_second,
        out_a_second_unsplit,
        fold_error_terms(split_config, split_schedule),
        "ProgramCacheMissAndHit_second_inputs");
    const xt::xarray<float> out_b_second = run(b, second);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 2U) << "second config on new inputs must hit";
    EXPECT_LT(xt::mean(xt::abs(out_b_second - out_a_second_unsplit))(), kCrossChunkingMeanAbsTol)
        << "the hit on the second inputs must agree with the uncached run: stale addresses";

    // The mask address is a reader runtime arg of its own: a hit with a second live mask tensor (same shape,
    // other values and address) must read the new mask, not the first one. The anticausal mask runs at the
    // four-step K chunking: for the later rows the first K steps are fully masked, so alpha = 0 has to wipe
    // what those steps accumulated (the packed-sequence / sliding-window case), and the result is held
    // against the host reference, not just against the causal run.
    constexpr std::size_t kSeq = 1024U;
    const std::array<std::size_t, 4> mask_shape{1U, 1U, kSeq, kSeq};
    xt::xarray<float> lower = xt::tril(xt::ones<float>({kSeq, kSeq}));
    lower.reshape(mask_shape);
    xt::xarray<float> upper = xt::triu(xt::ones<float>({kSeq, kSeq}));
    upper.reshape(mask_shape);
    const ttnn::Tensor causal_mask = core::from_xtensor(lower, device);
    const ttnn::Tensor anticausal_mask = core::from_xtensor(upper, device);  // both stay alive
    const auto entries_before_masked = device->num_program_cache_entries();  // the uploads cache their own ops
    // Mask-tensor programs are never cut, so the run is held against the uncut causal run on the same inputs.
    // The two differ by real rounding, not by chunking: the mask-tensor path walks every K/V step, and each
    // fully masked step multiplies the running sum by alpha = 1 on the FPU, whose inputs are 19-bit, so the
    // sum is truncated once more than on the causal path (2^-11 relative); the output is bf16 (2^-9). With V in
    // [0, 1] the outputs sit near 0.5, so the bound is relative to the mean output: 1e-2 is ten times the
    // measured gap and a hundred times under a misread mask (which flips whole rows).
    auto run_masked = [&](const ttnn::Tensor& mask) {
        return core::to_xtensor(metal::sdpa_fw(
                                    second.query,
                                    second.key,
                                    second.value,
                                    metal::AttentionMaskType::Arbitrary,
                                    mask,
                                    0.0F,
                                    false,
                                    std::nullopt,
                                    b)[0]
                                    .value());
    };
    const xt::xarray<float> out_causal = run_masked(causal_mask);
    const auto entries_masked = device->num_program_cache_entries();
    EXPECT_EQ(entries_masked, entries_before_masked + 1U) << "the mask tensor variant is its own program";
    const xt::xarray<float> out_anticausal = run_masked(anticausal_mask);
    EXPECT_EQ(device->num_program_cache_entries(), entries_masked) << "the second mask must hit";
    constexpr float kMaskPathMeanRelTol = 1e-2F;
    EXPECT_LT(
        xt::mean(xt::abs(out_causal - out_a_second_unsplit))(),
        kMaskPathMeanRelTol * xt::mean(xt::abs(out_a_second_unsplit))())
        << "the lower-triangular mask tensor must agree with the causal kernel mask";
    const xt::xarray<float> anticausal_ref =
        sdpa_split_heads_naive_with_intermediates(second_q, second_k, second_v, upper).first;
    EXPECT_TRUE(xt::allclose(out_anticausal, anticausal_ref, 2e-2F, 2e-2F))
        << "hit with the second mask does not match the anticausal reference: stale mask address, or the "
           "fully masked first K steps leaked into the output";
    EXPECT_LT(ttml::test_utils::relative_l2(out_anticausal, anticausal_ref), 1e-2F);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_ChangeProgramHash) {
    // The op hashes its attributes by reflection; the chunk knobs must take part, or a second config on
    // the same shapes would silently reuse the first config's cached program.
    using Params = ttml::metal::ops::sdpa_fw::device::SDPAForwardParams;
    const Params base{.mask_type = ttml::metal::AttentionMaskType::Causal};
    Params q_changed = base;
    q_changed.program_config.q_chunk_size = 128U;
    Params k_changed = base;
    k_changed.program_config.k_chunk_size = 128U;
    Params h_changed = base;
    h_changed.program_config.heads_per_item = 2U;
    Params p_changed = base;
    p_changed.program_config.max_pieces = 2U;
    EXPECT_NE(ttsl::hash::hash_objects_with_default_seed(base), ttsl::hash::hash_objects_with_default_seed(p_changed));
    Params pairs_changed = base;
    pairs_changed.program_config.causal_pairs = true;
    EXPECT_NE(
        ttsl::hash::hash_objects_with_default_seed(base), ttsl::hash::hash_objects_with_default_seed(pairs_changed));
    Params c_changed = base;
    c_changed.program_config.num_cores = 8U;
    EXPECT_NE(ttsl::hash::hash_objects_with_default_seed(base), ttsl::hash::hash_objects_with_default_seed(c_changed));
    EXPECT_NE(ttsl::hash::hash_objects_with_default_seed(base), ttsl::hash::hash_objects_with_default_seed(h_changed));
    EXPECT_NE(ttsl::hash::hash_objects_with_default_seed(base), ttsl::hash::hash_objects_with_default_seed(q_changed));
    EXPECT_NE(ttsl::hash::hash_objects_with_default_seed(base), ttsl::hash::hash_objects_with_default_seed(k_changed));
    EXPECT_NE(
        ttsl::hash::hash_objects_with_default_seed(q_changed), ttsl::hash::hash_objects_with_default_seed(k_changed));
}

TEST_F(SDPAForwardTest, SDPAForwardTest_RingPrimitive_SingleDevice) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    const std::array<std::size_t, 4> q_shape{1U, 2U, 64U, 64U}, kv_shape{1U, 1U, 64U, 64U};
    for (const auto mask_type : {metal::AttentionMaskType::Causal, metal::AttentionMaskType::None}) {
        SCOPED_TRACE(mask_type == metal::AttentionMaskType::Causal ? "causal" : "none");
        std::vector<ttnn::Tensor> first_buffers;
        std::size_t entries = 0U;
        for (uint32_t run = 0U; run < 2U; ++run) {
            const uint32_t seed = 11U + 3U * run;
            const auto q = round_to_bf16(test_utils::make_uniform_xarray<float>(q_shape, -1.0F, 1.0F, seed));
            const auto k = round_to_bf16(test_utils::make_uniform_xarray<float>(kv_shape, -1.0F, 1.0F, seed + 1U));
            const auto v = round_to_bf16(test_utils::make_uniform_xarray<float>(kv_shape, -1.0F, 1.0F, seed + 2U));
            const auto query = core::from_xtensor(q, device);
            const auto key = core::from_xtensor(k, device);
            const auto value = core::from_xtensor(v, device);
            const auto output = core::zeros(ttnn::Shape{1U, 2U, 64U, 64U}, device);
            const auto intermediates =
                core::zeros(ttnn::Shape{1U, 2U, 64U, tt::constants::TILE_WIDTH}, device, ttnn::DataType::FLOAT32);
            // Invoke the ring factory itself, including its runtime-argument override on the second call.
            ttnn::prim::ttml_ring_sdpa_fw(
                {metal::ops::ring_sdpa_fw::RingSDPAFwChunk{
                    .query = query, .key = key, .value = value, .output = output, .intermediates = intermediates}},
                /*ring_size=*/1U,
                /*ring_axis=*/0U,
                /*step=*/0U,
                mask_type);
            const std::vector<ttnn::Tensor> buffers{query, key, value, output, intermediates};
            if (run == 0U) {
                first_buffers = buffers;
                entries = device->num_program_cache_entries();
            } else {
                EXPECT_EQ(device->num_program_cache_entries(), entries);
                for (std::size_t i = 0; i < buffers.size(); ++i) {
                    EXPECT_NE(buffers[i].buffer()->address(), first_buffers[i].buffer()->address());
                }
            }
            const xt::xarray<float> mask = mask_type == metal::AttentionMaskType::Causal
                                               ? generate_mask(q)
                                               : xt::xarray<float>(xt::ones<float>({1UL, 1UL, 64UL, 64UL}));
            const auto [expected, expected_lse] = sdpa_split_heads_naive_with_intermediates(q, k, v, mask);
            const auto actual = core::to_xtensor(output);
            const auto actual_lse = core::to_xtensor(intermediates);
            EXPECT_TRUE(xt::allclose(actual, expected, 2e-2F, 2e-2F));
            EXPECT_LT(test_utils::relative_l2(actual, expected), 1e-2F);
            // amax drops a NaN that is not the last element, so finiteness is checked on its own.
            EXPECT_TRUE(xt::all(xt::isfinite(actual_lse))) << "non-finite LSE";
            EXPECT_LT(xt::amax(xt::abs(actual_lse - expected_lse))(), 3e-2F);
        }
    }
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_RingChunking_SingleDevice) {
    // Ring SDPA runs this op once per ring step with ring_chunking's config and the mask the step calls for
    // (causal on the diagonal shard, none on the earlier shards), on per-device shards as short as a tile
    // or two. Only the Galaxy ring test runs that path end to end, so this walks the same steps on one
    // device: every (shard length, mask) the ring sends, each twice, so the second shard of a shape is a
    // program-cache hit that must read the new buffers. The op only sees the (shard, mask) pair, so a mask
    // the ring sends a device at several steps (none, at steps 1 and 2 of a 4-ring) runs once.
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml;
    constexpr uint32_t kRingSize = 4U, kDeviceRingId = 2U;  // steps 0..2 run: causal, none, none; step 3 skips
    constexpr uint32_t kQHeads = 4U, kKvHeads = 2U, kHeadDim = 64U;
    std::vector<metal::AttentionMaskType> masks;
    for (uint32_t step = 0; step < kRingSize; ++step) {
        const auto [runs, mask_type] = metal::ops::get_device_execution_info(
            kDeviceRingId,
            step,
            kRingSize,
            metal::AttentionMaskType::Causal,
            ttnn_fixed::distributed::RingShiftDirection::Forward);
        if (runs && std::find(masks.begin(), masks.end(), mask_type) == masks.end()) {
            masks.push_back(mask_type);
        }
    }
    ASSERT_EQ(masks.size(), 2U) << "device 2 of a 4-ring sees the causal and the unmasked step";
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    for (const uint32_t shard_len : {32U, 64U, 96U, 256U}) {  // 1, 2, 3 (no pairs) and 8 tiles
        const metal::SDPAForwardProgramConfig config = metal::ops::ring_sdpa_fw::ring_chunking(shard_len);
        ASSERT_EQ(config.q_chunk_size, 32U) << "ring runs one query tile-row per item";
        ASSERT_EQ(shard_len % config.k_chunk_size, 0U) << "the K/V step must divide the shard";
        for (const auto mask_type : masks) {
            const std::string name = "RingChunking_S" + std::to_string(shard_len) +
                                     (mask_type == metal::AttentionMaskType::Causal ? "_causal" : "_none");
            const SDPATestConfig shard{
                .batch_size = 1U,
                .sequence_length = shard_len,
                .query_dim = kQHeads * kHeadDim,
                .key_value_dim = kKvHeads * kHeadDim,
                .num_query_heads = kQHeads,
                .num_key_heads = kKvHeads,
                .mask_type = mask_type,
                .program_config = config,
                .test_name = name};
            // The first shard's inputs stay alive through the second run, so the second run's land at other
            // addresses (freed inputs of the same size would be reallocated where the first ones were, and a
            // stale address would still read the right data).
            std::vector<ttnn::Tensor> first_inputs;
            run_sdpa_test(shard, nullptr, nullptr, nullptr, &first_inputs);
            const auto entries = device->num_program_cache_entries();
            std::vector<ttnn::Tensor> second_inputs;
            run_sdpa_test(shard, nullptr, nullptr, nullptr, &second_inputs);
            EXPECT_EQ(device->num_program_cache_entries(), entries) << name << ": the second shard must hit";
            ASSERT_EQ(first_inputs.size(), second_inputs.size());
            for (std::size_t i = 0; i < first_inputs.size(); ++i) {
                EXPECT_NE(first_inputs[i].buffer()->address(), second_inputs[i].buffer()->address())
                    << name << ": the second shard's inputs must sit at other addresses";
            }
        }
    }
}

// =============================================================================
// Long rows: the online softmax state against an fp64 reference. Then host fuzz of the scheduler and the
// pick (every schedule's units cover their item's steps exactly, and whatever validate accepts the factory
// resolves), and device edge cases of the split path (one-tile shapes, odd row counts and head widths,
// scores large enough to overflow a fully masked row's partial).
// =============================================================================

namespace {

// Unmasked single-head attention in double, row by row: out (S, D) as float, lse (S) as double.
std::pair<xt::xarray<float>, std::vector<double>> sdpa_single_head_fp64(
    const xt::xarray<float>& q, const xt::xarray<float>& k, const xt::xarray<float>& v) {
    const std::size_t S = q.shape()[2], D = q.shape()[3], Dv = v.shape()[3];
    const std::vector<double> qd(q.begin(), q.end()), kd(k.begin(), k.end()), vd(v.begin(), v.end());
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    xt::xarray<float> out = xt::zeros<float>({1UL, 1UL, S, Dv});
    std::vector<double> lse(S);
    std::vector<double> scores(S), acc(Dv);
    for (std::size_t i = 0; i < S; ++i) {
        double row_max = -INFINITY;
        for (std::size_t j = 0; j < S; ++j) {
            double dot = 0.0;
            for (std::size_t t = 0; t < D; ++t) {
                dot += qd[i * D + t] * kd[j * D + t];
            }
            scores[j] = dot * scale;
            row_max = std::max(row_max, scores[j]);
        }
        double sum = 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (std::size_t j = 0; j < S; ++j) {
            const double p = std::exp(scores[j] - row_max);
            sum += p;
            for (std::size_t t = 0; t < Dv; ++t) {
                acc[t] += p * vd[j * Dv + t];
            }
        }
        lse[i] = row_max + std::log(sum);
        for (std::size_t t = 0; t < Dv; ++t) {
            out(0, 0, i, t) = static_cast<float>(acc[t] / sum);
        }
    }
    return {out, lse};
}

uint64_t schedule_signature(const ttml::metal::ops::sdpa_fw::device::SDPAForwardSchedule& s) {
    using namespace ttml::metal::ops::sdpa_fw::device;
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(s.num_slots);
    mix(s.per_core.size());
    for (const auto& units : s.per_core) {
        mix(units.size());
        for (const WorkUnit& u : units) {
            std::vector<uint32_t> words;
            append_unit_words(words, u, 0U, 0U);
            for (uint32_t w : words) {
                mix(w);
            }
            mix(u.merger_core);
        }
    }
    return h;
}

}  // namespace

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_LongRows_Fp64Reference) {
    // O and the LSE against an fp64 reference on unmasked rows, at step counts the tests above never reach
    // (they stay at <= 8). The kernel carries a bias per K/V step: measured on p150b (D=128, V in [0, 1]),
    // O comes out high by about 0.037% per step and the LSE by about 0.00057 per step, linear in the step
    // count and independent of S: at 64 steps O is 2.4% high and the LSE 0.037 high, at 8 steps 0.3% and
    // 0.0024, at one step 0.003% and 0.0004. With Q = 0 (every score zero, the max never moves, alpha = exp(0))
    // the LSE still grows by 0.00065 per step, consistent with a bias in alpha = exp(0). These are
    // end-to-end device measurements; they do not isolate the contribution of TF32 truncation of the
    // running sum in the Src registers. Pre-existing, main has the same loop; the
    // bounds here hold the current error so a fix (or a regression) shows. See the TODO at step (2) of
    // process_q_chunk in sdpa_fw_compute_kernel.cpp and https://github.com/tenstorrent/tt-metal/issues/64302.
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml;
    constexpr std::size_t D = 128U;
    constexpr double kMeanRatioTol = 0.04;  // 64 steps: 2.4% measured
    constexpr double kLseAbsTol = 0.06;     // 64 steps: 0.040 measured
    struct Row {
        std::size_t S;
        uint32_t k_chunk_size;  // 0 = the pick
    };
    for (const Row row : {Row{2048U, 32U}, Row{2048U, 256U}, Row{8192U, 0U}}) {  // 64, 8 and (at the pick) 64 steps
        const std::array<std::size_t, 4> shape{1U, 1U, row.S, D};
        const xt::xarray<float> q = round_to_bf16(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 11U));
        const xt::xarray<float> k = round_to_bf16(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 12U));
        const xt::xarray<float> v = round_to_bf16(test_utils::make_uniform_xarray<float>(shape, 0.0F, 1.0F, 13U));
        const auto [out_ref, lse_ref] = sdpa_single_head_fp64(q, k, v);
        auto* device = &autograd::ctx().get_device();
        const metal::SDPAForwardProgramConfig cfg{
            .q_chunk_size = row.k_chunk_size == 0U ? 0U : 32U, .k_chunk_size = row.k_chunk_size};
        auto result = metal::sdpa_fw(
            core::from_xtensor(q, device),
            core::from_xtensor(k, device),
            core::from_xtensor(v, device),
            metal::AttentionMaskType::None,
            std::nullopt,
            0.0F,
            /*return_intermediates=*/true,
            std::nullopt,
            cfg);
        const xt::xarray<float> out = core::to_xtensor(result[0].value());
        const xt::xarray<float> interm = core::to_xtensor(result[1].value());
        // std::max below keeps its first argument against a NaN, so finiteness is checked on its own.
        ASSERT_TRUE(xt::all(xt::isfinite(interm))) << "non-finite LSE at S=" << row.S;
        // The sum error is a scale error on every element of a row, so the mean ratio to the reference shows
        // it where an elementwise or L2 check would mix it with the bf16 rounding of the output.
        double ratio_sum = 0.0, lse_diff_max = 0.0;
        for (std::size_t i = 0; i < row.S; ++i) {
            lse_diff_max = std::max(lse_diff_max, std::abs(static_cast<double>(interm(0, 0, i, 0)) - lse_ref[i]));
            for (std::size_t t = 0; t < D; ++t) {
                ratio_sum += static_cast<double>(out(0, 0, i, t)) / out_ref(0, 0, i, t);
            }
        }
        const double mean_ratio = ratio_sum / static_cast<double>(row.S * D);
        const std::string what = fmt::format("S={} k_chunk_size={}", row.S, row.k_chunk_size);
        EXPECT_NEAR(mean_ratio, 1.0, kMeanRatioTol) << "mean O / O_ref at " << what;
        EXPECT_LT(lse_diff_max, kLseAbsTol) << "max |LSE - LSE_ref| at " << what;
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_ScheduleFuzz) {
    // Random shapes, chunkings, core counts and piece limits through make_schedule: every schedule must
    // satisfy check_schedule, be deterministic, drop idle trailing cores and carry a prediction.
    using namespace ttml::metal::ops::sdpa_fw::device;
    std::mt19937 rng(20261102U);
    auto pick = [&](const std::vector<uint32_t>& v) { return pick_from(rng, v); };
    const std::vector<uint32_t> st_choices{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512};
    const std::vector<uint32_t> cores_choices{1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 32, 64, 100, 110, 120, 130};
    const std::vector<uint32_t> pieces_choices{1, 2, 3, 4, 5, 8, 16, 63};
    uint32_t cut_schedules = 0;
    uint32_t most_mergers = 0;
    std::string most_mergers_case;
    uint32_t cut_rated_slower_than_fewer_cores = 0;
    for (int it = 0; it < 4000; ++it) {
        const uint32_t batch = pick({1, 2, 3});
        const uint32_t kv_heads = pick({1, 2, 3, 4});
        const uint32_t group = pick({1, 1, 2, 3, 4});
        const uint32_t q_heads = kv_heads * group;
        const uint32_t St = pick(st_choices);
        const uint32_t qWt = pick({1, 2, 4, 8});
        const uint32_t vWt = pick({1, 2, 3, 4, 8});
        const uint32_t mask_pick = pick({0, 0, 0, 1, 2});
        const SDPAForwardShape shape{
            .batch = batch,
            .q_heads = q_heads,
            .kv_heads = kv_heads,
            .St = St,
            .Kt = St,
            .qWt = qWt,
            .vWt = vWt,
            .mask_type = mask_pick == 0   ? ttml::metal::AttentionMaskType::Causal
                         : mask_pick == 1 ? ttml::metal::AttentionMaskType::None
                                          : ttml::metal::AttentionMaskType::Arbitrary,
            .has_gate = (rng() % 2U) == 0U,
            .return_intermediates = (rng() % 2U) == 0U};
        if (static_cast<uint64_t>(batch) * q_heads * St >
            sdpa_items::unit_field_max(sdpa_items::kUnitItemBits) + 1ULL) {
            continue;
        }
        const SDPAForwardChunks chunks{
            .Sq_chunk_t = pick(divisors(St)),
            .Sk_chunk_t = pick(divisors(St)),
            .heads_per_item = pick(divisors(group))};
        const uint32_t cores = pick(cores_choices);
        uint32_t max_pieces = pick(pieces_choices);
        const bool causal_pairs = max_pieces == 1U && (rng() % 3U) == 0U;
        const std::string trace = fmt::format(
            "it {}: B={} Hq={} Hkv={} St={} qWt={} vWt={} mask={} gate={} lse={} Sq={} Sk={} h={} cores={} pieces={} "
            "pairs={}",
            it,
            batch,
            q_heads,
            kv_heads,
            St,
            qWt,
            vWt,
            mask_pick,
            shape.has_gate,
            shape.return_intermediates,
            chunks.Sq_chunk_t,
            chunks.Sk_chunk_t,
            chunks.heads_per_item,
            cores,
            max_pieces,
            causal_pairs);
        SCOPED_TRACE(trace);
        SDPAForwardSchedule s;
        ASSERT_NO_THROW(s = make_schedule(shape, chunks, cores, max_pieces, causal_pairs));
        ASSERT_FALSE(s.per_core.empty());
        EXPECT_LE(s.per_core.size(), cores);
        EXPECT_FALSE(s.per_core.back().empty()) << "idle trailing cores must be dropped";
        EXPECT_GT(s.predicted_us, 0.0);
        check_schedule(shape, chunks, s, max_pieces);
        EXPECT_LE(most_mergers_on_a_core(s), kMaxMergersPerCore);
        EXPECT_EQ(
            schedule_signature(s), schedule_signature(make_schedule(shape, chunks, cores, max_pieces, causal_pairs)))
            << "make_schedule is not deterministic";
        if (shape.mask_type != ttml::metal::AttentionMaskType::Causal || causal_pairs) {
            EXPECT_EQ(s.num_slots, 0U) << "only causal items without causal_pairs may be cut";
        }
        if (s.num_slots > 0U) {
            ++cut_schedules;
            // The cut schedule was kept because the model rated it faster than the same items uncut on the
            // same core count. It may still be rated slower than the schedule make_schedule builds at
            // max_pieces = 1, and that is not a bug: with max_pieces = 1 the uncut items run on
            // min(cores, items) cores, so the model hands each of them a larger share of the DRAM
            // bandwidth (dram_us divides by the core count) than the cut schedule's cores get. The two
            // ratings are not on the same scale, which is why make_schedule compares the cut against an
            // uncut schedule on its own core count instead of against this one. There is no assertion to
            // make: on the shapes where it happens the comparison itself is meaningless. It is counted and
            // printed instead, so a change in how often it happens shows up.
            const SDPAForwardSchedule uncut = make_schedule(shape, chunks, cores, 1U, false);
            if (s.predicted_us > uncut.predicted_us) {
                ++cut_rated_slower_than_fewer_cores;
            }
            if (most_mergers_on_a_core(s) > most_mergers) {
                most_mergers = most_mergers_on_a_core(s);
                most_mergers_case = trace;
            }
        }
        // What schedule_for adds over make_schedule is the translation of a config into its arguments, so
        // that is what is checked here: passing the config's own max_pieces and cores straight to
        // make_schedule reproduces the call schedule_for makes and could never disagree.
        constexpr uint32_t kGrid = 130U;
        const ttml::metal::SDPAForwardProgramConfig all_cores{
            .max_pieces = max_pieces, .num_cores = 0U, .causal_pairs = causal_pairs};
        EXPECT_EQ(
            schedule_signature(schedule_for(all_cores, shape, chunks, kGrid)),
            schedule_signature(make_schedule(shape, chunks, kGrid, max_pieces, causal_pairs)))
            << "num_cores 0 must mean the whole grid";
        const ttml::metal::SDPAForwardProgramConfig over_grid{
            .max_pieces = max_pieces, .num_cores = kGrid + 7U, .causal_pairs = causal_pairs};
        EXPECT_EQ(
            schedule_signature(schedule_for(over_grid, shape, chunks, kGrid)),
            schedule_signature(schedule_for(all_cores, shape, chunks, kGrid)))
            << "num_cores above the grid must cap at it";
        if (!causal_pairs) {
            const ttml::metal::SDPAForwardProgramConfig defaulted{.max_pieces = 0U, .num_cores = cores};
            EXPECT_EQ(
                schedule_signature(schedule_for(defaulted, shape, chunks, kGrid)),
                schedule_signature(make_schedule(shape, chunks, std::min(cores, kGrid), kDefaultMaxPieces, false)))
                << "max_pieces 0 must mean kDefaultMaxPieces";
        }
        const ttml::metal::SDPAForwardProgramConfig paired{
            .max_pieces = 1U, .num_cores = cores, .causal_pairs = true};
        EXPECT_EQ(schedule_for(paired, shape, chunks, kGrid).num_slots, 0U) << "causal_pairs must never cut";
        SDPAForwardChunks no_split = chunks;
        no_split.allow_split = false;
        const ttml::metal::SDPAForwardProgramConfig greedy{.max_pieces = kMaxPieces, .num_cores = cores};
        EXPECT_EQ(schedule_for(greedy, shape, no_split, kGrid).num_slots, 0U)
            << "a chunking whose partials do not fit L1 must never cut, whatever max_pieces says";
    }
    fmt::print(
        "schedule fuzz: {} cut schedules; most mergers on a core {} ({}); cut rated slower than the fewer-core uncut "
        "schedule {} times\n",
        cut_schedules,
        most_mergers,
        most_mergers_case,
        cut_rated_slower_than_fewer_cores);
    EXPECT_GT(cut_schedules, 100U) << "the fuzz must reach the cut path";
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_PickFuzz) {
    // validate (check_chunks) and the factory (resolve_chunks + schedule_for) must agree: whatever validate
    // accepts, the factory must resolve, and the resolved chunks must fit the budget with the partials' CBs
    // exactly when the schedule cuts.
    using namespace ttml::metal::ops::sdpa_fw::device;
    std::mt19937 rng(42U);
    auto pick = [&](const std::vector<uint32_t>& v) { return pick_from(rng, v); };
    const std::vector<uint32_t> st_choices{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024};
    const std::vector<uint32_t> grid_choices{1, 2, 8, 64, 110, 120, 130, 140};
    const std::vector<uint64_t> budgets{200'000U, 600'000U, 1'300'000U, 1'400'000U};
    uint32_t accepted = 0;
    uint32_t cut_picks = 0;
    for (int it = 0; it < 3000; ++it) {
        // A third of the draws are the shape the cut exists for: one or two causal head stacks over a long
        // sequence on a full grid, where the items are too few to fill the cores. Drawn uniformly the fuzz
        // reached the cut path 14 times in 3000 iterations, which is thin coverage of the branch that sizes
        // the partials' circular buffers and allocates the scratch.
        const bool few_item_causal = (rng() % 3U) == 0U;
        const uint32_t kv_heads = few_item_causal ? 1U : pick({1, 2, 4, 8});
        const uint32_t group = few_item_causal ? pick({1, 2}) : pick({1, 1, 2, 4, 8});
        const uint32_t St = few_item_causal ? pick({32, 64, 128, 256, 512}) : pick(st_choices);
        const uint32_t qWt = pick({1, 2, 4, 8, 12});
        const uint32_t vWt = pick({1, 2, 3, 4, 8});
        const uint32_t mask_pick = few_item_causal ? 0U : pick({0, 0, 1, 2});
        const SDPAForwardShape shape{
            .batch = few_item_causal ? 1U : pick({1, 2, 4}),
            .q_heads = kv_heads * group,
            .kv_heads = kv_heads,
            .St = St,
            .Kt = St,
            .qWt = qWt,
            .vWt = vWt,
            .mask_type = mask_pick == 0   ? ttml::metal::AttentionMaskType::Causal
                         : mask_pick == 1 ? ttml::metal::AttentionMaskType::None
                                          : ttml::metal::AttentionMaskType::Arbitrary,
            .has_gate = (rng() % 2U) == 0U,
            .return_intermediates = (rng() % 2U) == 0U};
        const auto st_divs = divisors(St);
        const auto group_divs = divisors(group);
        ttml::metal::SDPAForwardProgramConfig config{
            .q_chunk_size = (rng() % 2U) ? pick(st_divs) * 32U : 0U,
            .k_chunk_size = (rng() % 2U) ? pick(st_divs) * 32U : 0U,
            .heads_per_item = (rng() % 2U) ? pick(group_divs) : 0U,
            .max_pieces = few_item_causal ? pick({0, 2, 4, 8, 63}) : pick({0, 0, 1, 2, 4, 8, 63}),
            .num_cores = few_item_causal ? 0U : pick({0, 0, 1, 3, 16, 64, 120}),
            .causal_pairs = !few_item_causal && (rng() % 4U) == 0U};
        if (config.causal_pairs && config.max_pieces > 1U) {
            config.max_pieces = 1U;
        }
        const uint32_t grid = few_item_causal ? pick({110, 120, 130}) : pick(grid_choices);
        if (config.num_cores > grid) {
            config.num_cores = grid;
        }
        const uint64_t budget = budgets[rng() % budgets.size()];
        const std::string trace = fmt::format(
            "it {}: B={} Hq={} Hkv={} St={} qWt={} vWt={} mask={} gate={} lse={} q={} k={} h={} pieces={} cores={} "
            "pairs={} grid={} budget={}",
            it,
            shape.batch,
            shape.q_heads,
            kv_heads,
            St,
            qWt,
            vWt,
            mask_pick,
            shape.has_gate,
            shape.return_intermediates,
            config.q_chunk_size,
            config.k_chunk_size,
            config.heads_per_item,
            config.max_pieces,
            config.num_cores,
            config.causal_pairs,
            grid,
            budget);
        SCOPED_TRACE(trace);
        bool valid = true;
        try {
            check_chunks(config, shape, budget, grid);
        } catch (const std::exception&) {
            valid = false;
        }
        if (!valid) {
            continue;
        }
        ++accepted;
        SDPAForwardChunks chunks{};
        ASSERT_NO_THROW(chunks = resolve_chunks(config, shape, budget, grid)) << "validate accepted, the factory threw";
        EXPECT_EQ(St % chunks.Sq_chunk_t, 0U);
        EXPECT_EQ(St % chunks.Sk_chunk_t, 0U);
        EXPECT_EQ(group % chunks.heads_per_item, 0U);
        if (config.q_chunk_size != 0U) {
            EXPECT_EQ(chunks.Sq_chunk_t * 32U, config.q_chunk_size) << "a pinned knob must be kept";
        }
        if (config.k_chunk_size != 0U) {
            EXPECT_EQ(chunks.Sk_chunk_t * 32U, config.k_chunk_size) << "a pinned knob must be kept";
        }
        if (config.heads_per_item != 0U) {
            EXPECT_EQ(chunks.heads_per_item, config.heads_per_item) << "a pinned knob must be kept";
        }
        SDPAForwardSchedule schedule;
        ASSERT_NO_THROW(schedule = schedule_for(config, shape, chunks, grid));
        const bool cuts = schedule.num_slots > 0U;
        cut_picks += cuts ? 1U : 0U;
        // That the CBs fit the budget is resolve_chunks' own check_l1, which the ASSERT_NO_THROW above
        // already covers, so it is not re-stated here. What is worth pinning is that the plan the factory
        // runs is self-consistent: resolve_plan rates its candidates by building schedules and hands one
        // back, and that one must be the schedule schedule_for builds for the chunking it returned.
        const auto plan = resolve_plan(config, shape, budget, grid);
        EXPECT_EQ(plan.chunks.Sq_chunk_t, chunks.Sq_chunk_t);
        EXPECT_EQ(plan.chunks.Sk_chunk_t, chunks.Sk_chunk_t);
        EXPECT_EQ(plan.chunks.heads_per_item, chunks.heads_per_item);
        EXPECT_EQ(schedule_signature(plan.schedule), schedule_signature(schedule))
            << "the plan's schedule is not the one schedule_for builds for its chunking";
        EXPECT_LE(schedule.per_core.size(), effective_num_cores(config, grid));
        check_schedule(shape, chunks, schedule, effective_max_pieces(config));
        // Every unit's words must encode with real NoC coordinates (the factory's path).
        for (const auto& units : schedule.per_core) {
            for (const WorkUnit& unit : units) {
                std::vector<uint32_t> words;
                EXPECT_NO_THROW(append_unit_words(words, unit, 17U, 11U));
            }
        }
    }
    fmt::print("pick fuzz: {} configs accepted by validate, {} of them cut\n", accepted, cut_picks);
    EXPECT_GT(accepted, 500U);
    EXPECT_GT(cut_picks, 200U) << "the few-item causal draws must keep the cut path well covered";
}

// Device edge cases of the split path, each against the same rows uncut (run_split_vs_unsplit) and the
// references.
TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitEdge_OneTileEverything) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // One-row items, one K tile per step, one-tile-wide head (vWt = qWt = 1, block_size 1): up to eight
    // pieces an item, partial rows of 3 tiles moved one row at a time (on 5 cores the model refuses to cut).
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 512U,
        .query_dim = 32U,
        .key_value_dim = 32U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "SplitEdge_OneTileEverything"};
    const ChunkKnobs knobs{32, 32, 1, 8, 0};
    SDPATestConfig split = base;
    split.program_config = knobs;
    const auto schedule = host_schedule(split);
    fmt::print(
        "SplitEdge_OneTileEverything: {} slots, most mergers on a core {}\n",
        schedule.num_slots,
        most_mergers_on_a_core(schedule));
    run_split_vs_unsplit(base, knobs);
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitEdge_OddRows) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Three stacked heads of one tile-row: rows = 3, so the partials move one row per NoC batch.
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 512U,
        .query_dim = 192U,  // 3 heads * 64
        .key_value_dim = 64U,
        .num_query_heads = 3U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "SplitEdge_OddRows"};
    run_split_vs_unsplit(base, {32, 32, 3, 4, 16});
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitEdge_OddVWidth) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // D_qk = 128 with D_v = 96: vWt = 3 (block_size 3), partial rows of 5 tiles, two-row items.
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 1024U,
        .query_dim = 256U,
        .key_value_dim = 256U,
        .value_dim = 192U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "SplitEdge_OddVWidth"};
    run_split_vs_unsplit(base, {64, 64, 1, 4, 0});
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitEdge_NonPow2) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // S = 1536 (48 tiles) with 96-row chunks and 96-row steps: 16 chunks of three rows, 3 K/V tiles a step.
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 1536U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "SplitEdge_NonPow2"};
    run_split_vs_unsplit(base, {96, 96, 1, 4, 0});
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitEdge_SmallestCut) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // The smallest cut there is: two items of eight tile-rows at one K tile per step on three cores, the
    // heavy one cut into a single sender and its merger, the light one whole, one unit per core. (An item
    // that holds tile row 0 is never cut, because every step past the first lies past that row's diagonal
    // and only the merger may own those; a one-item shape therefore runs whole.)
    const SDPATestConfig base{
        .batch_size = 1U,
        .sequence_length = 512U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 1U,
        .num_key_heads = 1U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .test_name = "SplitEdge_SmallestCut"};
    run_split_vs_unsplit(base, {256, 32, 1, 4, 3});
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitEdge_BatchGQAGateNoLse) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Two batches, 4 heads over 2 kv heads stacked two per item (four-row items), a gate, no logsumexp. At
    // S=512 with two-row items the model refuses to cut these 32 items on the full grid: it charges each
    // merger's partial reads a 120-way share of the DRAM bandwidth (dram_us), 19 us a partial, and rates the
    // cut schedule slower than leaving 88 cores idle.
    SDPATestConfig base{
        .batch_size = 2U,
        .sequence_length = 1024U,
        .query_dim = 512U,
        .key_value_dim = 256U,
        .value_dim = 128U,
        .num_query_heads = 4U,
        .num_key_heads = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .use_gate = true,
        .return_intermediates = false,
        .test_name = "SplitEdge_BatchGQAGateNoLse"};
    run_split_vs_unsplit(base, {128, 64, 2, 4, 0});
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_ChunkKnobs_SplitEdge_DefaultPickFewHeads) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // The production pick (all knobs 0) on two tensor-parallel shapes that cut, against the pick with cutting
    // off; whatever the pick chooses must match the uncut run. The D=256 row is the Qwen3.8 TP4 training
    // shape, which the pick cuts on a 110-core grid and which is the only split coverage of vWt = 8
    // partials (a partial row of 10 tiles); every other split test here runs vWt = 4 or less. The GQA row
    // is Llama-3-8B TP4. Three more rows (S = 4k, D = 64 and one head) took 50 s of the p100 nightly leg
    // and cut as the blocking SplitUnits rows do.
    for (const auto [heads, kv, S, D] :
         std::vector<std::array<uint32_t, 4>>{{8U, 2U, 2048U, 128U}, {6U, 1U, 1024U, 256U}}) {
        SDPATestConfig base{
            .batch_size = 1U,
            .sequence_length = S,
            .query_dim = heads * D,
            .key_value_dim = kv * D,
            .num_query_heads = heads,
            .num_key_heads = kv,
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .test_name = fmt::format("SplitEdge_DefaultPick_h{}_kv{}_s{}_d{}", heads, kv, S, D)};
        SCOPED_TRACE(base.test_name);
        const auto schedule = host_schedule(base);
        if (schedule.num_slots == 0U) {
            fmt::print("{}: the default pick does not cut on this grid, skipped\n", base.test_name);
            continue;
        }
        run_split_vs_unsplit(base, {0, 0, 0, 0, 0});
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_HoistedExpInit_MultiTilePasses) {
    // apply_exp_inplace_and_find_exp_sum and update_exp_max_diffs set the scaled exp's state once per call
    // (Blackhole: the scale in LREG12/13) and reuse it for every exp of a DST pass, across
    // the subtracts and packs that run between the tiles. A pass holds several exps once the item has several
    // rows (alpha: one per row, up to four per pass) or the score block has more than one tile (P: four per
    // pass, spanning rows). If that state did not survive, every exp after the first of a pass would be
    // wrong: P, alpha and the LSE silently off. Each row below runs multi-exp passes in both helpers and is
    // held against an fp64 reference and against the q = k = 32 run, where every pass holds one exp.
    // The scores rise along the keys, so every row's max moves on every K step and alpha = exp(scale *
    // (prev - cur)) is well below one; with a static max alpha = exp(0) = 1 whatever the scale.
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml;
    constexpr std::size_t S = 256U, D = 64U, kQHeads = 2U;
    // Q in [0.5, 1] and K rising from 0 to 2 along the sequence: score(i, j) ~ 12 * j / S after the 1/8
    // scale, so the max of a row climbs about 1.5 per K tile and P spans a few dozen keys.
    const xt::xarray<float> q = round_to_bf16(
        test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, kQHeads, S, D}, 0.5F, 1.0F, 31U));
    xt::xarray<float> k =
        test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 1U, S, D}, -0.1F, 0.1F, 32U);
    for (std::size_t j = 0; j < S; ++j) {
        xt::view(k, 0, 0, j, xt::all()) += 2.0F * static_cast<float>(j) / static_cast<float>(S);
    }
    k = round_to_bf16(k);
    const xt::xarray<float> v = round_to_bf16(
        test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 1U, S, D}, 0.0F, 1.0F, 33U));

    // Both query heads read the one K/V head (GQA 2:1), so the reference is single-head attention per head.
    std::vector<std::pair<xt::xarray<float>, std::vector<double>>> ref;
    for (std::size_t h = 0; h < kQHeads; ++h) {
        const xt::xarray<float> q_head = xt::view(q, xt::range(0, 1), xt::range(h, h + 1), xt::all(), xt::all());
        ref.push_back(sdpa_single_head_fp64(q_head, k, v));
    }

    auto* device = &autograd::ctx().get_device();
    const ttnn::Tensor query = core::from_xtensor(q, device);
    const ttnn::Tensor key = core::from_xtensor(k, device);
    const ttnn::Tensor value = core::from_xtensor(v, device);
    auto run = [&](const metal::SDPAForwardProgramConfig& cfg) {
        auto result = metal::sdpa_fw(
            query,
            key,
            value,
            metal::AttentionMaskType::None,
            std::nullopt,
            0.0F,
            /*return_intermediates=*/true,
            std::nullopt,
            cfg);
        return std::pair{core::to_xtensor(result[0].value()), core::to_xtensor(result[1].value())};
    };

    struct Row {
        const char* name;
        metal::SDPAForwardProgramConfig cfg;
    };
    // rows = q_chunk_size / 32 * heads_per_item tile-rows per item, Sk_chunk_t = k_chunk_size / 32; P runs
    // passes of four of the rows x Sk_chunk_t score tiles, alpha passes of min(rows, 4) rows.
    const std::array<Row, 2> rows{
        Row{"four rows x two K tiles: P passes span two rows, alpha 4 per pass",
            {.q_chunk_size = 128U, .k_chunk_size = 64U, .heads_per_item = 1U}},
        Row{"two stacked heads x four K tiles: P passes of one row each, alpha 2 per pass",
            {.q_chunk_size = 32U, .k_chunk_size = 128U, .heads_per_item = 2U}},
    };
    const auto [single_out, single_lse] = run({.q_chunk_size = 32U, .k_chunk_size = 32U, .heads_per_item = 1U});

    // Bounds about three times the error measured on Blackhole (bf16-rounded inputs, so the reference sees
    // what the kernel sees): O / O_ref within 6.1e-4 on average and the LSE within 5.7e-3 on every row, and
    // 1.6e-4 mean |O gap| and 8.1e-4 max |LSE gap| to the one-exp-per-pass run. Re-running the unscaled exp
    // init after every exp (the state lost mid-pass) moves O / O_ref by 0.6-1.4%, the O gap to 7-10e-2 and
    // the LSE by 2.1, and leaves the one-exp-per-pass run unchanged.
    constexpr double kMeanRatioTol = 2e-3;
    constexpr double kLseAbsTol = 2e-2;
    constexpr double kVsSingleExpMeanAbsTol = kCrossChunkingMeanAbsTol;
    constexpr double kVsSingleExpLseAbsTol = 3e-3;
    auto check = [&](const std::string& what, const xt::xarray<float>& out, const xt::xarray<float>& lse) {
        // std::max and amax below drop a NaN, so finiteness is checked on its own.
        EXPECT_TRUE(xt::all(xt::isfinite(lse))) << "non-finite LSE, " << what;
        double ratio_sum = 0.0, lse_diff_max = 0.0;
        for (std::size_t h = 0; h < kQHeads; ++h) {
            const auto& [out_ref, lse_ref] = ref[h];
            for (std::size_t i = 0; i < S; ++i) {
                lse_diff_max = std::max(lse_diff_max, std::abs(static_cast<double>(lse(0, h, i, 0)) - lse_ref[i]));
                for (std::size_t t = 0; t < D; ++t) {
                    ratio_sum += static_cast<double>(out(0, h, i, t)) / out_ref(0, 0, i, t);
                }
            }
        }
        const double mean_ratio = ratio_sum / static_cast<double>(kQHeads * S * D);
        EXPECT_NEAR(mean_ratio, 1.0, kMeanRatioTol) << "mean O / O_ref, " << what;
        EXPECT_LT(lse_diff_max, kLseAbsTol) << "max |LSE - LSE_ref|, " << what;
    };
    check("one exp per pass", single_out, single_lse);
    for (const Row& row : rows) {
        const auto [out, lse] = run(row.cfg);
        check(row.name, out, lse);
        const double mean_abs_gap = xt::mean(xt::abs(out - single_out))();
        const double lse_gap = xt::amax(xt::abs(
            xt::view(lse, xt::all(), xt::all(), xt::all(), 0) -
            xt::view(single_lse, xt::all(), xt::all(), xt::all(), 0)))();
        EXPECT_LT(mean_abs_gap, kVsSingleExpMeanAbsTol) << "mean |O - O_one_exp_per_pass|, " << row.name;
        EXPECT_LT(lse_gap, kVsSingleExpLseAbsTol) << "max |LSE - LSE_one_exp_per_pass|, " << row.name;
    }
}

// ---------------------------------------------------------------------------
// Program-cache hits on fresh tensors. A launch on new tensors of the same shapes reuses the program, so its outputs
// must match a cache miss on the same tensors bit for bit, and the earlier launch's outputs must stay as they were. One
// case per work split: light/heavy chunk pairs for causal attention, a contiguous item split where some cores take one
// item more, and a mask read from DRAM.
// ---------------------------------------------------------------------------

namespace {

struct SdpaFwCacheInputs {
    ttnn::Tensor query;
    ttnn::Tensor key;
    ttnn::Tensor value;
    std::optional<ttnn::Tensor> mask;
};

SdpaFwCacheInputs make_sdpa_fw_cache_inputs(
    uint32_t B, uint32_t H, uint32_t S, uint32_t D, bool with_mask, uint32_t seed) {
    auto* device = &ttml::autograd::ctx().get_device();
    auto random_tensor = [&](uint32_t tensor_seed) {
        return ttml::core::from_xtensor(
            ttml::test_utils::make_uniform_xarray<float>(
                std::array<std::size_t, 4>{B, H, S, D}, -1.0F, 1.0F, tensor_seed),
            device);
    };
    SdpaFwCacheInputs inputs{random_tensor(seed), random_tensor(seed + 1U), random_tensor(seed + 2U), std::nullopt};
    if (with_mask) {
        // 1 keeps a score and 0 masks it; the diagonal is kept so that no row is fully masked.
        const auto uniform = ttml::test_utils::make_uniform_xarray<float>(
            std::array<std::size_t, 4>{1U, 1U, S, S}, 0.0F, 1.0F, seed + 3U);
        xt::xarray<float> mask = xt::cast<float>(uniform > 0.3F);
        for (uint32_t i = 0; i < S; ++i) {
            mask(0, 0, i, i) = 1.0F;
        }
        inputs.mask = ttml::core::from_xtensor(mask, device);
    }
    return inputs;
}

std::vector<ttnn::Tensor> run_sdpa_fw_with_intermediates(
    const SdpaFwCacheInputs& inputs, ttml::metal::AttentionMaskType mask_type) {
    auto outputs = ttml::metal::sdpa_fw(
        inputs.query, inputs.key, inputs.value, mask_type, inputs.mask, 0.0F, /*return_intermediates=*/true);
    return {outputs[0].value(), outputs[1].value()};
}

void expect_cache_hit_on_fresh_tensors_matches_miss(
    uint32_t B,
    uint32_t H,
    uint32_t S,
    uint32_t D,
    ttml::metal::AttentionMaskType mask_type,
    const std::string& label) {
    using ttml::test_utils::CacheExpectation;
    const bool with_mask = mask_type == ttml::metal::AttentionMaskType::Arbitrary;
    auto& device = ttml::test_utils::device_with_empty_program_cache();
    const auto first_inputs = make_sdpa_fw_cache_inputs(B, H, S, D, with_mask, /*seed=*/11U);
    const auto second_inputs = make_sdpa_fw_cache_inputs(B, H, S, D, with_mask, /*seed=*/21U);

    auto entries = device.num_program_cache_entries();
    const auto first = run_sdpa_fw_with_intermediates(first_inputs, mask_type);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Miss, label + ": first launch");
    const auto first_output = ttml::core::to_xtensor(first[0]);
    const auto first_intermediates = ttml::core::to_xtensor(first[1]);

    entries = device.num_program_cache_entries();
    const auto hit = run_sdpa_fw_with_intermediates(second_inputs, mask_type);
    ttml::test_utils::expect_cache(entries, CacheExpectation::Hit, label + ": launch on fresh tensors");
    ttml::test_utils::expect_new_buffers(
        {first_inputs.query, first_inputs.key, first_inputs.value, first[0], first[1]},
        {second_inputs.query, second_inputs.key, second_inputs.value, hit[0], hit[1]},
        label);
    ttml::test_utils::expect_unchanged(first[0], first_output, label + ": first launch's output");
    ttml::test_utils::expect_unchanged(first[1], first_intermediates, label + ": first launch's intermediates");
    const auto hit_output = ttml::core::to_xtensor(hit[0]);
    const auto hit_intermediates = ttml::core::to_xtensor(hit[1]);

    device.clear_program_cache();
    const auto miss = run_sdpa_fw_with_intermediates(second_inputs, mask_type);
    EXPECT_EQ(ttml::test_utils::count_bit_mismatches(ttml::core::to_xtensor(miss[0]), hit_output), 0U)
        << label << ": the cache hit's output differs from a cache miss on the same tensors";
    EXPECT_EQ(ttml::test_utils::count_bit_mismatches(ttml::core::to_xtensor(miss[1]), hit_intermediates), 0U)
        << label << ": the cache hit's intermediates differ from a cache miss on the same tensors";
}

}  // namespace

TEST_F(SDPAForwardTest, ProgramCacheHit_CausalBalancedPairs) {
    // 2 * 8 heads of 32 tile rows: the pick shrinks the Q chunk until every core has a light/heavy pair, to 128
    // two-row pairs on grids of up to 128 cores and 256 one-row pairs on 130.
    expect_cache_hit_on_fresh_tensors_matches_miss(
        2U, 8U, 1024U, 64U, ttml::metal::AttentionMaskType::Causal, "causal balanced pairs");
}

TEST_F(SDPAForwardTest, ProgramCacheHit_RowSplitOverTwoCoreGroups) {
    // One tile row per head and 2 * cores + 3 heads, one item each: three cores take three items and the others two
    // (split_work_to_cores' two core groups; here one compute kernel walks each core's item list).
    expect_cache_hit_on_fresh_tensors_matches_miss(
        1U,
        ttml::test_utils::two_core_group_units(3U),
        32U,
        64U,
        ttml::metal::AttentionMaskType::None,
        "row split over two core groups");
}

TEST_F(SDPAForwardTest, ProgramCacheHit_ArbitraryMask) {
    // Two tile rows per head and cores + 3 heads: the pick makes one two-row item per head (no K/V group to stack),
    // so three cores take two items and the others one.
    expect_cache_hit_on_fresh_tensors_matches_miss(
        1U,
        ttml::test_utils::num_worker_cores() + 3U,
        64U,
        64U,
        ttml::metal::AttentionMaskType::Arbitrary,
        "arbitrary mask");
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitNoProgramCache) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // With the program cache off every launch builds its program anew: a fresh scratch tensor and fresh
    // semaphores, the previous launch's scratch freed with its program. Two split launches of the same inputs
    // must agree bit for bit, with an uncut launch of other inputs between them so a reuse of the freed
    // scratch address lands on a launch that still runs, and the split launch must match the uncut one.
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    device->disable_and_clear_program_cache();
    const std::array<std::size_t, 4> shape{1U, 2U, 1024U, 64U};
    const SplitDeviceInputs first = on_device(split_host_inputs(shape, 11U));
    const SplitDeviceInputs second = on_device(split_host_inputs(shape, 14U));
    auto run = [&](const metal::SDPAForwardProgramConfig& cfg, const SplitDeviceInputs& in) {
        return run_causal_split(cfg, in);
    };
    const metal::SDPAForwardProgramConfig split{.q_chunk_size = 64U, .k_chunk_size = 128U, .max_pieces = 4U};
    const metal::SDPAForwardProgramConfig unsplit{.q_chunk_size = 64U, .k_chunk_size = 128U, .max_pieces = 1U};
    const SDPATestConfig split_config{
        .batch_size = 1U,
        .sequence_length = 1024U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 2U,
        .num_key_heads = 2U,
        .mask_type = metal::AttentionMaskType::Causal,
        .program_config = split,
        .return_intermediates = false};
    const auto split_schedule = host_schedule(split_config);
    ASSERT_GT(split_schedule.num_slots, 0U) << "the split config must cut";
    const xt::xarray<float> out_first = run(split, first);
    const xt::xarray<float> out_second_unsplit = run(unsplit, second);
    const xt::xarray<float> out_first_again = run(split, first);
    const xt::xarray<float> out_second = run(split, second);
    EXPECT_EQ(device->num_program_cache_entries(), 0U) << "the program cache must stay off";
    EXPECT_TRUE(xt::all(xt::equal(out_first, out_first_again)))
        << "two uncached launches of the same inputs must agree bit for bit";
    EXPECT_FALSE(xt::all(xt::equal(out_first, out_second))) << "a later launch must read its own inputs";
    expect_split_matches_unsplit(
        out_second, out_second_unsplit, fold_error_terms(split_config, split_schedule), "SplitNoProgramCache");
    device->enable_program_cache();
}

// Two chips: the op runs as one mesh workload, so each chip gets the program, its own copy of the DRAM
// scratch (one mesh buffer) and its own semaphores, and the batch is sharded across the chips so each one cuts
// and merges its own rows. Named Mesh1x2 so the QuietBox 2 job runs it; skipped on a single chip.
class Mesh1x2SDPAForwardTest : public ttml::test_utils::Mesh1x2Fixture {
protected:
    Mesh1x2SDPAForwardTest() : Mesh1x2Fixture(/*seed=*/42) {
    }
};

TEST_F(Mesh1x2SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitOnTwoChips) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    ASSERT_EQ(device->num_devices(), 2U);
    constexpr uint32_t kBatch = 2U, kHeads = 2U, kS = 1024U, kD = 64U;
    const std::array<std::size_t, 4> shape{kBatch, kHeads, kS, kD};
    const auto mapper = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, /* dim */ 0);
    const auto composer = ttnn::distributed::concat_mesh_to_tensor_composer(*device, /* dim */ 0);
    const auto [query_host, key_host, value_host] = split_host_inputs(shape, 31U);
    const ttnn::Tensor query = core::from_xtensor(query_host, device, ttnn::Layout::TILE, mapper.get());
    const ttnn::Tensor key = core::from_xtensor(key_host, device, ttnn::Layout::TILE, mapper.get());
    const ttnn::Tensor value = core::from_xtensor(value_host, device, ttnn::Layout::TILE, mapper.get());
    ASSERT_EQ(query.logical_shape()[0], 1U) << "each chip must hold one batch";
    auto run = [&](const metal::SDPAForwardProgramConfig& cfg) {
        return core::to_xtensor(
            metal::sdpa_fw(
                query, key, value, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, false, std::nullopt, cfg)[0]
                .value(),
            *composer);
    };
    // What each chip schedules: one batch of the shape.
    SDPATestConfig per_chip{
        .batch_size = 1U,
        .sequence_length = kS,
        .query_dim = kHeads * kD,
        .key_value_dim = kHeads * kD,
        .num_query_heads = kHeads,
        .num_key_heads = kHeads,
        .mask_type = metal::AttentionMaskType::Causal,
        .return_intermediates = false};
    const auto [reference, reference_lse] =
        sdpa_split_heads_naive_with_intermediates(query_host, key_host, value_host, generate_mask(query_host));
    // Rows: a pinned chunking that cuts on any grid, and the production pick where it cuts on this one.
    struct Row {
        const char* name;
        metal::SDPAForwardProgramConfig split;
        metal::SDPAForwardProgramConfig unsplit;
    };
    for (const Row& row : {
             Row{"TwoChips_pinned",
                 {.q_chunk_size = 64U, .k_chunk_size = 128U, .max_pieces = 4U},
                 {.q_chunk_size = 64U, .k_chunk_size = 128U, .max_pieces = 1U}},
             Row{"TwoChips_default", {}, {.max_pieces = 1U}},
         }) {
        SCOPED_TRACE(row.name);
        per_chip.program_config = row.split;
        const auto split_schedule = host_schedule(per_chip);
        if (split_schedule.num_slots == 0U) {
            fmt::print("{}: does not cut on this grid, skipped\n", row.name);
            continue;
        }
        per_chip.program_config = row.unsplit;
        ASSERT_EQ(host_schedule(per_chip).num_slots, 0U) << "the uncut row cuts";
        per_chip.program_config = row.split;
        const xt::xarray<float> out_split = run(row.split);
        const xt::xarray<float> out_unsplit = run(row.unsplit);
        ASSERT_EQ(out_split.shape()[0], kBatch) << "the composed output must hold both chips' batches";
        EXPECT_FALSE(xt::all(xt::equal(xt::view(out_split, 0), xt::view(out_split, 1))))
            << "the chips must have computed different batches";
        expect_split_matches_unsplit(out_split, out_unsplit, fold_error_terms(per_chip, split_schedule), row.name);
        EXPECT_TRUE(xt::allclose(out_split, reference, 2e-2F, 2e-2F)) << row.name << " is off the float reference";
    }
}
