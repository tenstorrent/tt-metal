// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt_stl/reflection.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/shape/shape.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <utility>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/system_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/const_utils.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/operations.hpp"
#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/ring_sdpa_fw/device/ring_sdpa_fw_device_operation.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_config.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_device_operation_types.hpp"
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

    // Intermediates: (B, q_heads, S, 32) - logsumexp replicated across all 32 columns
    constexpr std::size_t kIntermediateWidth = 32U;
    xt::xarray<float> Intermediates = xt::xarray<float>::from_shape({B, q_heads, S, kIntermediateWidth});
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

                // Store intermediate: logsumexp = max + log(sum_exp) replicated across all 32 columns
                xt::view(Intermediates, b, h, i, xt::all()) = rmax + std::log(denom);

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

    // Intermediates: (B, q_heads, S, 32) - logsumexp replicated across all 32 columns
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

                // Store intermediate: logsumexp = max + log(sum_exp) replicated across all 32 columns
                xt::view(Intermediates, b, h, i, xt::all()) = rmax + std::log(denom);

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
    // Format: logsumexp = max + log(sum_exp) replicated across all 32 columns
    auto lse = ttnn::add(max_value, ttnn::log(sum_exp));  // (B, H, S, 1)
    auto intermediates = ttnn::repeat(lse, ttnn::Shape{1U, 1U, 1U, 32U});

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
    float dropout_prob = 0.0F;
    // 0 = program factory default.
    ttml::metal::SDPAForwardProgramConfig program_config{};
    bool return_intermediates = true;
    std::optional<uint32_t> seed;  // input RNG seed; unset = fresh from the context generator
    float result_atol = 2e-2F;
    float result_rtol = 2e-2F;
    float intermediate_atol = 2e-2F;
    float intermediate_rtol = 2e-2F;
    std::string test_name = "SDPA Test";
};

// kernel_output, when given, receives the kernel's output so callers can compare runs with each other.
// kernel_output receives the kernel's output; keep_alive receives the device inputs (Q, K, V, the mask tensor if
// any), so a caller can hold them past the call and force the next call's inputs to other addresses.
void run_sdpa_test(
    const SDPATestConfig& config,
    xt::xarray<float>* kernel_output = nullptr,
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
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(value_shape, -1.0F, 1.0F, seed + 2U));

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
    } else {
        ASSERT_FALSE(result[1].has_value()) << "intermediates returned although not requested in " << config.test_name;
    }

    // Run composite SDPA implementation with split tensors - output is (B, H, S, D)
    // Composite always needs the mask tensor for comparison (even when kernel generates it on-the-fly)
    auto attn_mask_device = core::from_xtensor(attn_mask_tensor, &autograd::ctx().get_device());
    auto composite_result_split = composite_sdpa_fw(query, key, value, attn_mask_device, kernel_gate);
    xt::xarray<float> composite_result_xtensor = core::to_xtensor(composite_result_split[0]);  // Already (B, H, S, D)
    xt::xarray<float> composite_interm_xtensor = core::to_xtensor(composite_result_split[1]);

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
        const auto picked = ttml::metal::ops::sdpa_fw::device::resolve_chunks(
            config.program_config,
            ttml::metal::ops::sdpa_fw::device::SDPAForwardShape{
                .batch = config.batch_size,
                .q_heads = config.num_query_heads,
                .kv_heads = config.num_key_heads,
                .St = config.sequence_length / 32U,
                .Kt = config.sequence_length / 32U,
                .qWt = head_dim_kv / 32U,
                .vWt = head_dim_v / 32U,
                .mask_type = config.mask_type,
                .has_gate = true,
                .return_intermediates = return_intermediates},
            l1_budget_bytes,
            grid.x * grid.y);
        const ttml::metal::SDPAForwardProgramConfig pinned{
            .q_chunk_size = picked.Sq_chunk_t * 32U,
            .k_chunk_size = picked.Sk_chunk_t * 32U,
            .heads_per_item = picked.heads_per_item};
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

        // (2) the logsumexp is packed before the gate path runs, so it must be bit-identical.
        if (return_intermediates) {
            xt::xarray<float> ungated_interm_xtensor = core::to_xtensor(ungated[1].value());
            EXPECT_TRUE(xt::all(xt::equal(interm_xtensor, ungated_interm_xtensor)))
                << "Gate changed the intermediates (logsumexp) in " << config.test_name;
        }
    }

    // All results are now in split format (B, H, S, D) - heads NOT fused
    // Shape validation - all should be in split format (B, H, S, D)
    ASSERT_EQ(result_xtensor.shape(), float_result.shape()) << "Kernel result shape mismatch in " << config.test_name;
    ASSERT_EQ(composite_result_xtensor.shape(), float_result.shape())
        << "Composite result shape mismatch in " << config.test_name;
    if (return_intermediates) {
        ASSERT_EQ(interm_xtensor.shape(), float_intermediates.shape())
            << "Intermediate shape mismatch in " << config.test_name;
    }

    // Compute MSE for validation
    float mse_kernel_vs_composite = compute_mse(result_xtensor, composite_result_xtensor);
    float mse_kernel_vs_float = compute_mse(result_xtensor, float_result);
    float mse_composite_vs_float = compute_mse(composite_result_xtensor, float_result);
    float mse_kernel_vs_composite_interm =
        return_intermediates ? compute_mse(interm_xtensor, composite_interm_xtensor) : 0.0F;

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

struct ChunkKnobs {
    uint32_t q_chunk_size;
    uint32_t k_chunk_size;
    uint32_t heads_per_item = 0U;
};

// One Q row with a wide K step, many Q rows with one K tile, square, and both rectangles.
const std::vector<ChunkKnobs> kChunkKnobSweep = {{32, 256}, {128, 32}, {64, 64}, {128, 64}, {64, 256}};

// Every chunking computes the same fp32 math in a different order and rounds once to bf16, so besides the
// reference checks each row is held against the default pick: a mean absolute gap of 5e-4 is a few
// bf16 ULP at the ~0.03-0.1 output magnitudes here, where the 2e-2 reference tolerance would let a
// uniform few-percent rescale error through.
constexpr float kCrossChunkingMeanAbsTol = 5e-4F;

void run_chunk_knob_sweep(SDPATestConfig base, const std::vector<ChunkKnobs>& sweep) {
    base.check_gate_against_ungated = false;  // see SDPATestConfig
    if (!base.seed.has_value()) {
        base.seed = ttml::autograd::ctx().get_generator()();  // every row sees the same inputs
    }
    xt::xarray<float> default_output;
    {
        SDPATestConfig config = base;
        config.program_config = {};
        config.test_name = base.test_name + "_default";
        SCOPED_TRACE(config.test_name);
        run_sdpa_test(config, &default_output);
    }
    for (const auto& knobs : sweep) {
        SDPATestConfig config = base;
        config.program_config = {
            .q_chunk_size = knobs.q_chunk_size,
            .k_chunk_size = knobs.k_chunk_size,
            .heads_per_item = knobs.heads_per_item};
        config.test_name =
            fmt::format("{}_q{}_k{}_h{}", base.test_name, knobs.q_chunk_size, knobs.k_chunk_size, knobs.heads_per_item);
        SCOPED_TRACE(config.test_name);
        xt::xarray<float> output;
        run_sdpa_test(config, &output);
        const float mean_abs_gap = xt::mean(xt::abs(output - default_output))();
        EXPECT_LT(mean_abs_gap, kCrossChunkingMeanAbsTol)
            << config.test_name << " differs from the default chunking by " << mean_abs_gap << " on average";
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
        // Items of 5 and 6 rows, which the per-row state passes (up to four rows each) split into a full pass and a
        // short one, with several items per core, so a pass that left a CB's pointers off its start would carry into
        // the next item. GQA, 8 sequences x 8 heads. Nightly: only pinned knobs give 5 or 6 rows.
        ChunkKnobCase{
            SDPATestConfig{
                .batch_size = 8U,
                .sequence_length = 480U,
                .query_dim = 512U,      // 8 heads * 64
                .key_value_dim = 128U,  // 2 kv heads * 64
                .num_query_heads = 8U,
                .num_key_heads = 2U,
                .mask_type = ttml::metal::AttentionMaskType::Causal,
                .test_name = "NIGHTLY_RowsNotMultipleOf4"},
            {{160, 160, 1}, {96, 96, 2}}},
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

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_DefaultPick) {
    // With the knobs at 0 the shape rule picks the chunking: larger than main's one Q row / four K tiles
    // where L1 allows, and always something that fits.
    using namespace ttml::metal::ops::sdpa_fw::device;
    constexpr uint64_t kBudget = 1'300'000U;  // a test budget a little under a Blackhole core's L1
    constexpr uint32_t kCores = 130U;         // the Blackhole p150 compute grid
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
    const auto picked = resolve_chunks({}, tinyllama, kBudget, kCores);
    EXPECT_GE(picked.rows(), 4U) << "Sq=" << picked.Sq_chunk_t << " h=" << picked.heads_per_item;
    EXPECT_GE(picked.Sk_chunk_t, 4U);
    EXPECT_LE(l1_bytes(cb_tiles(tinyllama, picked)), kBudget);

    SDPAForwardShape wide = tinyllama;  // head dim 512: the biggest chunks do not fit, the pick must degrade
    wide.qWt = 16U;
    wide.vWt = 16U;
    const auto picked_wide = resolve_chunks({}, wide, kBudget, kCores);
    EXPECT_LE(l1_bytes(cb_tiles(wide, picked_wide)), kBudget);

    // A user knob pins its axis; the others are still picked.
    const auto pinned = resolve_chunks({.k_chunk_size = 32U}, tinyllama, kBudget, kCores);
    EXPECT_EQ(pinned.Sk_chunk_t, 1U);
    EXPECT_GE(pinned.rows(), 4U);

    // Few causal sequences (8 heads, S=2048): four-row chunks give 64 light/heavy pairs for 130 cores, so
    // the pick shrinks to one row per chunk (256 pairs) and keeps every core on a balanced pair, as main
    // did, instead of falling back to an unbalanced contiguous split.
    SDPAForwardShape few_seqs = tinyllama;
    few_seqs.q_heads = 8U;
    few_seqs.kv_heads = 8U;
    const auto picked_few = resolve_chunks({}, few_seqs, kBudget, kCores);
    EXPECT_EQ(picked_few.Sq_chunk_t, 1U);
    EXPECT_GE(num_work_units(few_seqs, picked_few, kCores), kCores);
    EXPECT_EQ(picked_few.Sk_chunk_t, picked.Sk_chunk_t) << "the K/V step does not depend on the core count";

    // The benchmark's per-chip tensor-parallel rows at S=8192 (one K/V head; Llama-70B TP8 at D=128, Qwen3.8
    // TP4 at D=256): qWt >= 4 takes four K/V tiles per step instead of eight, and 192 or more pairs keep the
    // four-row chunks.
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

    // An odd chunk count cannot pair: S=384 (12 tiles) gives three four-row chunks, and main paired every
    // even tile count. With 64 sequences the pick shrinks to two-row chunks (six per sequence, 192 pairs for
    // 130 cores) instead of keeping four-row chunks on an unbalanced contiguous split.
    SDPAForwardShape odd_chunks = tinyllama;
    odd_chunks.batch = 2U;
    odd_chunks.St = 12U;
    odd_chunks.Kt = 12U;
    const auto picked_odd = resolve_chunks({}, odd_chunks, kBudget, kCores);
    EXPECT_EQ(picked_odd.Sq_chunk_t, 2U);
    EXPECT_GE(num_causal_pairs(odd_chunks, picked_odd), kCores);
    EXPECT_EQ(num_work_units(odd_chunks, picked_odd, kCores), num_causal_pairs(odd_chunks, picked_odd))
        << "the split must hand out pairs";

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

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_SplitWork) {
    // Host-only: causal chunks go out as (i, n-1-i) pairs, every item exactly once, when there is a pair for
    // every core (main's rule); fewer pairs than cores, an odd chunk count and the other mask modes get
    // contiguous blocks of items.
    using namespace ttml::metal::ops::sdpa_fw::device;
    constexpr uint32_t kCores = 130U;
    const auto items_of = [](const CoreItemRuns& runs) {
        std::vector<uint32_t> items;
        for (const auto& run : runs) {
            for (uint32_t i = 0; i < run.num_items; ++i) {
                items.push_back(run.first_item + i);
            }
        }
        return items;
    };
    const auto check_each_item_once = [&](const std::vector<CoreItemRuns>& per_core, uint32_t total_items) {
        std::vector<uint32_t> seen(total_items, 0U);
        for (const auto& runs : per_core) {
            EXPECT_FALSE(runs.empty()) << "a core without work";
            for (const uint32_t item : items_of(runs)) {
                ASSERT_LT(item, total_items);
                ++seen[item];
            }
        }
        EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](uint32_t n) { return n == 1U; }))
            << "every item must be handed out exactly once";
    };

    SDPAForwardShape causal{
        .batch = 1U,
        .q_heads = 32U,
        .kv_heads = 32U,
        .St = 16U,
        .Kt = 16U,
        .qWt = 2U,
        .vWt = 2U,
        .mask_type = ttml::metal::AttentionMaskType::Causal,
        .has_gate = false,
        .return_intermediates = true};
    const SDPAForwardChunks four_rows{.Sq_chunk_t = 4U, .Sk_chunk_t = 8U, .heads_per_item = 1U};
    // 32 sequences x 4 chunks = 128 items = 64 pairs. With 130 cores that is fewer pairs than cores, so as
    // on main the items go out contiguously, one per core on 128 cores.
    ASSERT_EQ(num_work_items(causal, four_rows), 128U);
    ASSERT_EQ(num_causal_pairs(causal, four_rows), 64U);
    EXPECT_EQ(num_work_units(causal, four_rows, kCores), 128U);
    const auto unpaired = split_work(causal, four_rows, 128U, kCores);
    ASSERT_EQ(unpaired.size(), 128U);
    check_each_item_once(unpaired, 128U);
    for (const auto& runs : unpaired) {
        EXPECT_EQ(items_of(runs).size(), 1U) << "one item per core";
    }
    // With 64 cores every core gets a pair: paired on 64 cores.
    constexpr uint32_t kPairCores = 64U;
    ASSERT_EQ(num_work_units(causal, four_rows, kPairCores), 64U);
    const uint32_t num_cores = std::min(kPairCores, num_work_units(causal, four_rows, kPairCores));
    EXPECT_EQ(num_cores, 64U);
    const auto paired = split_work(causal, four_rows, num_cores, kPairCores);
    ASSERT_EQ(paired.size(), num_cores);
    check_each_item_once(paired, 128U);
    constexpr uint32_t kChunksPerSeq = 4U;
    for (const auto& runs : paired) {
        const auto items = items_of(runs);
        ASSERT_EQ(items.size(), 2U) << "one pair per core";
        const uint32_t seq = items[0] / kChunksPerSeq;
        EXPECT_EQ(items[1] / kChunksPerSeq, seq) << "a pair stays inside one sequence";
        EXPECT_EQ(items[0] % kChunksPerSeq + items[1] % kChunksPerSeq, kChunksPerSeq - 1U)
            << "chunk i goes with chunk n-1-i";
    }
    // Fewer cores than pairs: pairs are shared out contiguously, still each item once.
    const auto paired_fewer = split_work(causal, four_rows, 40U, 40U);
    ASSERT_EQ(paired_fewer.size(), 40U);
    check_each_item_once(paired_fewer, 128U);

    // Odd chunk count (St=12, Sq=4 -> 3 chunks): contiguous over min(cores, items).
    SDPAForwardShape odd = causal;
    odd.St = 12U;
    odd.Kt = 12U;
    EXPECT_EQ(num_causal_pairs(odd, four_rows), 0U);
    EXPECT_EQ(num_work_units(odd, four_rows, kCores), num_work_items(odd, four_rows));
    const auto contiguous =
        split_work(odd, four_rows, std::min(kCores, num_work_units(odd, four_rows, kCores)), kCores);
    ASSERT_EQ(contiguous.size(), 96U);
    check_each_item_once(contiguous, 96U);
    for (const auto& runs : contiguous) {
        EXPECT_EQ(runs.size(), 1U) << "a contiguous block is one run";
    }

    // No mask: items, not pairs.
    SDPAForwardShape none = causal;
    none.mask_type = ttml::metal::AttentionMaskType::None;
    EXPECT_EQ(num_work_units(none, four_rows, kCores), 128U);
    const uint32_t none_cores = std::min(kCores, num_work_units(none, four_rows, kCores));
    const auto none_split = split_work(none, four_rows, none_cores, kCores);
    ASSERT_EQ(none_split.size(), none_cores);
    check_each_item_once(none_split, 128U);

    EXPECT_THAT(
        [&] { split_work(causal, four_rows, 65U, kPairCores); },
        ThrowsMessage<std::exception>(HasSubstr("split_work: need 1..64 cores, got 65")))
        << "more cores than pairs is a caller bug";
}

// The production pick (four-row chunks, eight K/V tiles, light/heavy pairs) only lands on device when there
// is a pair per core; the small blocking shapes resolve to one-row chunks. B is
// sized from the grid: S=512 gives four chunks per sequence (two pairs), so B*H = cores/2 + 2 sequences give
// cores + 4 pairs. A core with the (0, 3) pair walks two non-consecutive runs of its work list, and the two
// cores with two pairs run the multi-item list, as TinyLlama does. D=32 keeps the host references cheap; the
// pick does not depend on it below 128.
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
    ASSERT_GE(num_causal_pairs(shape, picked), cores) << "a pair per core, so the split pairs";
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
    auto run = [&](uint32_t q_chunk_size, uint32_t k_chunk_size, uint32_t heads_per_item = 0U) {
        return metal::sdpa_fw(
            query,
            key,
            value,
            metal::AttentionMaskType::Causal,
            std::nullopt,
            0.0F,
            false,
            std::nullopt,
            {.q_chunk_size = q_chunk_size, .k_chunk_size = k_chunk_size, .heads_per_item = heads_per_item});
    };
    EXPECT_NO_THROW(run(0U, 0U));
    EXPECT_THAT([&] { run(48U, 0U); }, ThrowsMessage<std::exception>(HasSubstr("q_chunk_size (48)")));
    EXPECT_THAT([&] { run(0U, 48U); }, ThrowsMessage<std::exception>(HasSubstr("k_chunk_size (48)")));
    EXPECT_THAT([&] { run(96U, 0U); }, ThrowsMessage<std::exception>(HasSubstr("q_chunk_size (96)")));
    EXPECT_THAT([&] { run(0U, 2U * S); }, ThrowsMessage<std::exception>(HasSubstr("k_chunk_size (512)")));
    EXPECT_THAT([&] { run(0U, 0U, 2U); }, ThrowsMessage<std::exception>(HasSubstr("heads_per_item (2)")));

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
        EXPECT_THAT(
            [&] { check_chunks({.q_chunk_size = S}, wide, budget); },
            ThrowsMessage<std::exception>(HasSubstr("SDPA forward circular buffers need")));
        EXPECT_NO_THROW(check_chunks({.k_chunk_size = 32U}, wide, budget));
        EXPECT_NO_THROW(check_chunks({}, wide, budget));
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_ChunkKnobs_ProgramCacheMissAndHit) {
    // Two chunkings on the same tensors are two cached programs, and the first one again is a hit. A hit on
    // fresh Q, K, V at the default pick is checked bit for bit against a miss by the ProgramCacheHit_* rows
    // below; this test keeps the knob misses and a hit on a second mask tensor.
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    const std::array<std::size_t, 4> shape{1U, 2U, 256U, 64U};
    auto make_host = [&](uint32_t seed) {
        return round_to_bf16(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed));
    };
    auto make = [&](const xt::xarray<float>& host) { return core::from_xtensor(host, device); };
    struct Inputs {
        ttnn::Tensor query, key, value;
    };
    const xt::xarray<float> first_q = make_host(1U), first_k = make_host(2U), first_v = make_host(3U);
    const Inputs first{make(first_q), make(first_k), make(first_v)};
    auto run = [&](const Inputs& in, const metal::SDPAForwardProgramConfig& cfg) {
        return core::to_xtensor(metal::sdpa_fw(
                                    in.query,
                                    in.key,
                                    in.value,
                                    metal::AttentionMaskType::Causal,
                                    std::nullopt,
                                    0.0F,
                                    false,
                                    std::nullopt,
                                    cfg)[0]
                                    .value());
    };
    const metal::SDPAForwardProgramConfig a{.q_chunk_size = 128U, .k_chunk_size = 256U};
    const metal::SDPAForwardProgramConfig b{.q_chunk_size = 32U, .k_chunk_size = 64U};
    const auto entries0 = device->num_program_cache_entries();
    const xt::xarray<float> out_a = run(first, a);
    const auto entries_a = device->num_program_cache_entries();
    ASSERT_GT(entries_a, entries0) << "first config did not populate the cache";
    const xt::xarray<float> out_b = run(first, b);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 1U) << "second config must miss: different program";
    const xt::xarray<float> out_a_again = run(first, a);
    EXPECT_EQ(device->num_program_cache_entries(), entries_a + 1U) << "first config again must hit";
    EXPECT_TRUE(xt::all(xt::equal(out_a, out_a_again))) << "cache hit must reproduce the first run";
    EXPECT_LT(xt::mean(xt::abs(out_a - out_b))(), kCrossChunkingMeanAbsTol) << "both chunkings compute the same op";

    // The mask address is a reader runtime arg of its own: a hit with a second live mask tensor (same shape,
    // other values and address) must read the new mask, not the first one. The anticausal mask runs at the
    // four-step K chunking: for the later rows the first K steps are fully masked, so alpha = 0 has to wipe
    // what those steps accumulated (the packed-sequence / sliding-window case), and the result is held
    // against the host reference, not just against the causal run.
    const std::array<std::size_t, 4> mask_shape{1U, 1U, 256U, 256U};
    xt::xarray<float> lower = xt::tril(xt::ones<float>({256UL, 256UL}));
    lower.reshape(mask_shape);
    xt::xarray<float> upper = xt::triu(xt::ones<float>({256UL, 256UL}));
    upper.reshape(mask_shape);
    const ttnn::Tensor causal_mask = core::from_xtensor(lower, device);
    const ttnn::Tensor anticausal_mask = core::from_xtensor(upper, device);  // both stay alive
    const auto entries_before_masked = device->num_program_cache_entries();  // the uploads cache their own ops
    auto run_masked = [&](const ttnn::Tensor& mask) {
        return core::to_xtensor(metal::sdpa_fw(
                                    first.query,
                                    first.key,
                                    first.value,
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
    EXPECT_LT(xt::mean(xt::abs(out_causal - out_a))(), kCrossChunkingMeanAbsTol)
        << "the lower-triangular mask tensor must agree with the causal kernel mask";
    const xt::xarray<float> anticausal_ref =
        sdpa_split_heads_naive_with_intermediates(first_q, first_k, first_v, upper).first;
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
            run_sdpa_test(shard, nullptr, &first_inputs);
            const auto entries = device->num_program_cache_entries();
            std::vector<ttnn::Tensor> second_inputs;
            run_sdpa_test(shard, nullptr, &second_inputs);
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
// Long rows: the online softmax state against an fp64 reference.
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

// O and the LSE of one long unmasked head against an fp64 reference, at step counts the other tests never reach (they
// stay at <= 8 K/V steps): the rescale factor alpha = exp(scale * (prev_max - cur_max)) multiplies the running sum and
// the output accumulator once per K/V step, so a bias in alpha or in the sum's rescale shows up linearly in the step
// count. Also checks that the LSE fills every column of its tile. k_chunk_size 0 = the pick.
void check_long_row_against_fp64(
    const xt::xarray<float>& q,
    const xt::xarray<float>& k,
    const xt::xarray<float>& v,
    uint32_t k_chunk_size,
    const std::string& what) {
    using namespace ttml;
    // On random rows main gave 2.4e-2 / 3.7e-2 at 64 steps and 3e-3 / 2.4e-3 at 8, which these reject.
    constexpr double kMeanRatioTol = 1e-3;
    constexpr double kLseAbsTol = 5e-3;
    const std::size_t S = q.shape()[2], D = q.shape()[3];
    const auto [out_ref, lse_ref] = sdpa_single_head_fp64(q, k, v);
    auto* device = &autograd::ctx().get_device();
    const metal::SDPAForwardProgramConfig cfg{
        .q_chunk_size = k_chunk_size == 0U ? 0U : 32U, .k_chunk_size = k_chunk_size};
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
    ASSERT_TRUE(xt::all(xt::isfinite(interm))) << "non-finite LSE, " << what;
    // The sum error is a scale error on every element of a row, so the mean ratio to the reference shows it where an
    // elementwise or L2 check would mix it with the bf16 rounding of the output.
    double ratio_sum = 0.0, lse_diff_max = 0.0;
    std::size_t lse_column_mismatches = 0U;
    for (std::size_t i = 0; i < S; ++i) {
        lse_diff_max = std::max(lse_diff_max, std::abs(static_cast<double>(interm(0, 0, i, 0)) - lse_ref[i]));
        for (std::size_t c = 1; c < interm.shape()[3]; ++c) {
            lse_column_mismatches += interm(0, 0, i, c) != interm(0, 0, i, 0) ? 1U : 0U;
        }
        for (std::size_t t = 0; t < D; ++t) {
            ratio_sum += static_cast<double>(out(0, 0, i, t)) / out_ref(0, 0, i, t);
        }
    }
    const double mean_ratio = ratio_sum / static_cast<double>(S * D);
    std::printf(
        "LongRows %s: mean O/O_ref - 1 = %.6g, max |LSE - LSE_ref| = %.6g\n",
        what.c_str(),
        mean_ratio - 1.0,
        lse_diff_max);
    EXPECT_NEAR(mean_ratio, 1.0, kMeanRatioTol) << "mean O / O_ref, " << what;
    EXPECT_LT(lse_diff_max, kLseAbsTol) << "max |LSE - LSE_ref|, " << what;
    EXPECT_EQ(lse_column_mismatches, 0U) << "LSE columns 1..31 differ from column 0, " << what;
}

// Uniform random Q, K in [-1, 1] and V in [0, 1], bf16-rounded so the reference sees what the kernel sees.
std::array<xt::xarray<float>, 3> long_row_random_inputs(std::size_t S, std::size_t D) {
    const std::array<std::size_t, 4> shape{1U, 1U, S, D};
    return {
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 11U)),
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 12U)),
        round_to_bf16(ttml::test_utils::make_uniform_xarray<float>(shape, 0.0F, 1.0F, 13U))};
}

}  // namespace

TEST_F(SDPAForwardTest, SDPAForwardTest_LongRows_64Steps_Fp64Reference) {
    // 64 K/V steps (S = 2048, k_chunk_size = 32) on random rows.
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    constexpr std::size_t S = 2048U, D = 128U;
    const auto [q, k, v] = long_row_random_inputs(S, D);
    check_long_row_against_fp64(q, k, v, /*k_chunk_size=*/32U, "random, S=2048 k_chunk_size=32");
}

TEST_F(SDPAForwardTest, NIGHTLY_SDPAForwardTest_LongRows_Fp64Reference) {
    // As SDPAForwardTest_LongRows_64Steps_Fp64Reference, on random rows at 8 steps and at the pick for S = 8192 (64
    // steps).
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    constexpr std::size_t D = 128U;
    {
        const auto [q, k, v] = long_row_random_inputs(2048U, D);
        check_long_row_against_fp64(q, k, v, /*k_chunk_size=*/256U, "random, S=2048 k_chunk_size=256");
    }
    {
        const auto [q, k, v] = long_row_random_inputs(8192U, D);
        check_long_row_against_fp64(q, k, v, /*k_chunk_size=*/0U, "random, S=8192 at the pick");
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_PTruncatedBeforeRowSum_UnbiasedOutput) {
    // The P @ V matmul reads P through SrcA/SrcB as Tf32, so the kernel truncates P to Tf32 before it both packs P and
    // sums its row: O is then divided by the sum of exactly the weights the matmul used. Without that truncation the
    // sum is taken over the full fp32 P and every row of O comes out small by about 2^-12 on average. The long-row
    // fp64 test's bounds are far looser than that, so this checks the mean O / O_ref on a short row, where the per-step
    // drift is negligible. Measured on Blackhole p150 (S = 256..8192, V in [0, 1], 2 seeds): within +-0.006% with the
    // truncation, -0.029% to -0.041% without it.
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    using namespace ttml;
    constexpr std::size_t S = 1024U, D = 128U;
    constexpr double kMeanRatioTol = 1.5e-4;  // 0.015%
    auto* device = &autograd::ctx().get_device();
    for (const uint32_t seed : {11U, 21U}) {
        const std::array<std::size_t, 4> shape{1U, 1U, S, D};
        const xt::xarray<float> q = round_to_bf16(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed));
        const xt::xarray<float> k =
            round_to_bf16(test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 1U));
        // V in [0, 1]: O is a weighted mean of positive values, so a scale error on the weights shows in the mean.
        const xt::xarray<float> v = round_to_bf16(test_utils::make_uniform_xarray<float>(shape, 0.0F, 1.0F, seed + 2U));
        const xt::xarray<float> out_ref = sdpa_single_head_fp64(q, k, v).first;
        auto result = metal::sdpa_fw(
            core::from_xtensor(q, device),
            core::from_xtensor(k, device),
            core::from_xtensor(v, device),
            metal::AttentionMaskType::None,
            std::nullopt,
            0.0F,
            /*return_intermediates=*/false);
        const xt::xarray<float> out = core::to_xtensor(result[0].value());
        // Averaged over S * D outputs, the bf16 rounding of O (RNE, unbiased) leaves well under 0.001% in the mean.
        double ratio_sum = 0.0;
        for (std::size_t i = 0; i < S; ++i) {
            for (std::size_t t = 0; t < D; ++t) {
                ratio_sum += static_cast<double>(out(0, 0, i, t)) / out_ref(0, 0, i, t);
            }
        }
        const double mean_ratio = ratio_sum / static_cast<double>(S * D);
        EXPECT_NEAR(mean_ratio, 1.0, kMeanRatioTol) << "mean O / O_ref at seed " << seed;
    }
}

TEST_F(SDPAForwardTest, SDPAForwardTest_HoistedExpInit_MultiTilePasses) {
    // apply_exp_inplace_and_find_exp_sum sets the scaled exp's state once per call (Blackhole: the scale in
    // LREG12/13) and reuses it for every exp of a DST pass, across the subtracts and packs that run between the
    // tiles; update_exp_max_diffs inits the SFPU once per pass and runs the scaled accurate exp on each of its rows. A
    // pass holds several exps once the item has several rows (alpha: one per row, up to four per pass) or the score
    // block has more than one tile (P: four per pass, spanning rows). If either went wrong after the first tile of a
    // pass, P, alpha and the LSE would be silently off. Each row below runs multi-exp passes in both helpers and is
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
