// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <sys/types.h>

#include <cmath>
#include <functional>
#include <initializer_list>
#include <xtensor-blas/xlinalg.hpp>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/system_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/sdpa_bw_grouping.hpp"
#include "metal/operations.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_kv_device_operation.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_q_device_operation.hpp"
#include "ops/scaled_dot_product_attention.hpp"
#include "test_utils/program_cache.hpp"
#include "test_utils/random_data.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/repeat/repeat.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn_fixed/matmuls.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

class SDPABackwardTest : public ::testing::Test {
protected:
    void SetUp() override {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(42);
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }
};

xt::xarray<float> generate_attn_mask(const xt::xarray<float>& query) {
    const auto shape = query.shape();
    const size_t S = shape[2];
    // Create causal mask (lower triangular) with shape (1, 1, S, S)
    xt::xarray<float> mask = xt::tril(xt::ones<float>({S, S}));
    return mask.reshape({1UL, 1UL, S, S});
}

// A (1, 1, Sq, Sk) mask that keeps about 70 percent of the scores at random. Row i also keeps key i % Sk, so that no
// row is fully masked.
xt::xarray<float> make_random_attn_mask(std::size_t Sq, std::size_t Sk, uint32_t seed) {
    const auto uniform =
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 1U, Sq, Sk}, 0.0F, 1.0F, seed);
    xt::xarray<float> mask = xt::cast<float>(uniform > 0.3F);
    for (std::size_t i = 0; i < Sq; ++i) {
        mask(0, 0, i, i % Sk) = 1.0F;
    }
    return mask;
}

// Error analysis utility function
void print_error_analysis(
    const xt::xarray<float>& result,
    const xt::xarray<float>& groundtruth,
    const std::pair<float, float> threshold,  // {atol, rtol}
    const size_t num_elements_to_print,
    const std::string& name) {
    assert(result.shape() == groundtruth.shape() && "Tensors must have the same shape");

    const double atol = static_cast<double>(threshold.first);
    const double rtol = static_cast<double>(threshold.second);
    const size_t total_elements = result.size();
    const auto shape = result.shape();

    // Compute statistics using vectorized operations
    const xt::xarray<float> abs_diff = xt::abs(result - groundtruth);
    const float mean_error = xt::mean(abs_diff)();
    const float mse = xt::mean(xt::square(abs_diff))();
    const float max_diff = xt::amax(abs_diff)();

    // Print statistics
    fmt::print("=== Error Analysis: {} ===\n", name);
    fmt::print("Shape: {}\n", shape);
    fmt::print("Total elements: {}\n", total_elements);
    fmt::print("Mean Absolute Error: {:.6e}\n", mean_error);
    fmt::print("Mean Squared Error (MSE): {:.6e}\n", mse);
    fmt::print("Max absolute difference: {:.6e}\n", max_diff);
    fmt::print("Threshold: atol={:.6e}, rtol={:.6e}\n\n", atol, rtol);

    // Find and print first k elements where error exceeds threshold
    fmt::print("First {} elements where error exceeds threshold:\n", num_elements_to_print);
    fmt::print("(index: result_val, groundtruth_val, abs_diff, threshold)\n");

    size_t error_count = 0;

    for (size_t b = 0; b < shape[0]; ++b) {
        for (size_t h = 0; h < shape[1]; ++h) {
            for (size_t s = 0; s < shape[2]; ++s) {
                for (size_t d = 0; d < shape[3]; ++d) {
                    const double result_val = static_cast<double>(result(b, h, s, d));
                    const double gt_val = static_cast<double>(groundtruth(b, h, s, d));
                    const double diff = std::abs(result_val - gt_val);
                    const double tolerance = std::max(atol, rtol * std::abs(gt_val));
                    const bool is_close =
                        (diff <= atol || diff <= rtol * std::max(std::abs(result_val), std::abs(gt_val)));
                    if (!is_close) {
                        if (error_count <= num_elements_to_print) {
                            fmt::print(
                                "[{},{},{},{}]: {:.3e}, {:.3e}, {:.3e}, {:.3e}\n",
                                b,
                                h,
                                s,
                                d,
                                result_val,
                                gt_val,
                                diff,
                                tolerance);
                        }
                        error_count++;
                    }
                }
            }
        }
    }

    fmt::print(" Total elements exceeding threshold: {}\n", error_count);
    fmt::print("=== End Error Analysis ===\n\n");
}

// Helper function to scale a tensor by a scalar factor
// Used to pre-scale Query or Key tensors to match kernel's mathematical flow
xt::xarray<float> scale_tensor(const xt::xarray<float>& tensor, const float scale_factor) {
    return tensor * scale_factor;
}

// Helper: Expand K/V from (B, G, S, D) to (B, H, S, D) for grouped query attention
xt::xarray<float> expand_kv_heads(const xt::xarray<float>& kv, size_t H) {
    const auto shape = kv.shape();
    const size_t B = shape[0], G = shape[1], S = shape[2], D = shape[3];
    if (H == G) {
        return kv;  // No expansion needed
    }
    const size_t heads_per_group = H / G;
    xt::xarray<float> expanded = xt::zeros<float>({B, H, S, D});
    for (size_t b = 0; b < B; ++b) {
        for (size_t g = 0; g < G; ++g) {
            for (size_t hg = 0; hg < heads_per_group; ++hg) {
                xt::view(expanded, b, g * heads_per_group + hg, xt::all(), xt::all()) =
                    xt::view(kv, b, g, xt::all(), xt::all());
            }
        }
    }
    return expanded;
}

// Helper: Reduce gradients from (B, H, S, D) to (B, G, S, D) by summing over head groups
xt::xarray<float> reduce_grad_to_groups(const xt::xarray<float>& grad, size_t G) {
    const auto shape = grad.shape();
    const size_t B = shape[0], H = shape[1], S = shape[2], D = shape[3];
    if (H == G) {
        return grad;  // No reduction needed
    }
    const size_t heads_per_group = H / G;
    xt::xarray<float> reduced = xt::zeros<float>({B, G, S, D});
    for (size_t b = 0; b < B; ++b) {
        for (size_t g = 0; g < G; ++g) {
            for (size_t hg = 0; hg < heads_per_group; ++hg) {
                xt::view(reduced, b, g, xt::all(), xt::all()) +=
                    xt::view(grad, b, g * heads_per_group + hg, xt::all(), xt::all());
            }
        }
    }
    return reduced;
}

// Pure float implementation of SDPA backward pass using xtensor
// HYBRID VERSION: Uses xt::linalg::dot for matmuls, loop-based softmax backward
// This serves as the reference ground truth for testing
// Returns: {dQ, dK, dV, intermediates}
std::vector<xt::xarray<float>> float_sdpa_backward(
    const xt::xarray<float>& Q,
    const xt::xarray<float>& K,
    const xt::xarray<float>& V,
    const xt::xarray<float>& grad_output,
    const std::optional<xt::xarray<float>>& attn_mask = std::nullopt) {
    const auto shape = Q.shape();
    const size_t B = shape[0], H = shape[1], Sq = shape[2], D = shape[3], intermediate_size = 32;
    const size_t D_v = V.shape()[3];

    const auto kv_shape = K.shape();
    const size_t G = kv_shape[1];   // number of KV heads (groups)
    const size_t Sk = kv_shape[2];  // key/value sequence length

    const float scale = 1.0F / std::sqrt(static_cast<float>(D));

    // ========== Forward Pass (need intermediate values) ==========

    // Step 1: Scale query
    const xt::xarray<float> Q_scaled = Q * scale;

    // Step 2: Compute attention scores: S = Q_scaled @ K^T using xt::linalg::dot
    const xt::xarray<float> K_expanded = expand_kv_heads(K, H);
    xt::xarray<float> scores = xt::zeros<float>({B, H, Sq, Sk});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            auto q_slice = xt::view(Q_scaled, b, h, xt::all(), xt::all());    // (Sq, D)
            auto k_slice = xt::view(K_expanded, b, h, xt::all(), xt::all());  // (Sk, D)
            xt::view(scores, b, h, xt::all(), xt::all()) = xt::linalg::dot(q_slice, xt::transpose(k_slice));
        }
    }

    // Step 3: Apply attention mask if provided (vectorized)
    if (attn_mask.has_value()) {
        const auto& mask = attn_mask.value();
        scores = xt::where(mask < 0.5F, -1e9F, scores);
    }

    // Step 4: Softmax over last dimension and store intermediates (loop-based for correctness)
    xt::xarray<float> intermediates = xt::zeros<float>({B, H, Sq, intermediate_size});
    xt::xarray<float> attention_weights = xt::zeros<float>({B, H, Sq, Sk});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t i = 0; i < Sq; ++i) {
                // Find max for numerical stability
                float max_val = scores(b, h, i, 0);
                for (size_t j = 1; j < Sk; ++j) {
                    max_val = std::max(max_val, scores(b, h, i, j));
                }
                // Compute exp and sum
                float sum_exp = 0.0F;
                for (size_t j = 0; j < Sk; ++j) {
                    float exp_val = std::exp(scores(b, h, i, j) - max_val);
                    attention_weights(b, h, i, j) = exp_val;
                    sum_exp += exp_val;
                }
                intermediates(b, h, i, 0) = max_val + std::log(sum_exp);

                // Normalize
                for (size_t j = 0; j < Sk; ++j) {
                    attention_weights(b, h, i, j) /= sum_exp;
                }
            }
        }
    }

    // Float forward output (P @ V_expanded): the bf16-free reference for the
    // kernel's forward attn_output. Composite (bf16) already drifts from this by
    // bf16 ULP, so this is what we should compare the kernel against for training.
    xt::xarray<float> attn_output_float = xt::zeros<float>({B, H, Sq, D_v});
    {
        const xt::xarray<float> V_expanded_fw = expand_kv_heads(V, H);
        for (size_t b = 0; b < B; ++b) {
            for (size_t h = 0; h < H; ++h) {
                auto p_slice = xt::view(attention_weights, b, h, xt::all(), xt::all());  // (Sq, Sk)
                auto v_slice = xt::view(V_expanded_fw, b, h, xt::all(), xt::all());      // (Sk, D_v)
                xt::view(attn_output_float, b, h, xt::all(), xt::all()) = xt::linalg::dot(p_slice, v_slice);
            }
        }
    }

    // ========== Backward Pass ==========
    const auto& dO = grad_output;

    // Step 4: dV = P^T @ dO using xt::linalg::dot, then reduce to groups
    xt::xarray<float> dV_expanded = xt::zeros<float>({B, H, Sk, D_v});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            auto p_slice = xt::view(attention_weights, b, h, xt::all(), xt::all());  // (Sq, Sk)
            auto do_slice = xt::view(dO, b, h, xt::all(), xt::all());                // (Sq, D)
            xt::view(dV_expanded, b, h, xt::all(), xt::all()) = xt::linalg::dot(xt::transpose(p_slice), do_slice);
        }
    }
    const xt::xarray<float> dV = reduce_grad_to_groups(dV_expanded, G);

    // Step 5: dP = dO @ V^T using xt::linalg::dot
    const xt::xarray<float> V_expanded = expand_kv_heads(V, H);
    xt::xarray<float> dP = xt::zeros<float>({B, H, Sq, Sk});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            auto do_slice = xt::view(dO, b, h, xt::all(), xt::all());         // (Sq, D)
            auto v_slice = xt::view(V_expanded, b, h, xt::all(), xt::all());  // (Sk, D)
            xt::view(dP, b, h, xt::all(), xt::all()) = xt::linalg::dot(do_slice, xt::transpose(v_slice));
        }
    }

    // Step 6: Softmax backward (LOOP-BASED for correctness): dS = P * (dP - sum(P * dP))
    xt::xarray<float> dS = xt::zeros<float>({B, H, Sq, Sk});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t i = 0; i < Sq; ++i) {
                // Compute sum(P * dP) for this row
                float sum_p_dp = 0.0F;
                for (size_t j = 0; j < Sk; ++j) {
                    sum_p_dp += attention_weights(b, h, i, j) * dP(b, h, i, j);
                }
                // Compute dS = P * (dP - sum_p_dp)
                for (size_t j = 0; j < Sk; ++j) {
                    dS(b, h, i, j) = attention_weights(b, h, i, j) * (dP(b, h, i, j) - sum_p_dp);
                }
            }
        }
    }

    // Apply scale to dS
    dS = dS * scale;

    // Step 7: dQ = dS @ K using xt::linalg::dot
    xt::xarray<float> dQ = xt::zeros<float>({B, H, Sq, D});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            auto ds_slice = xt::view(dS, b, h, xt::all(), xt::all());         // (Sq, Sk)
            auto k_slice = xt::view(K_expanded, b, h, xt::all(), xt::all());  // (Sk, D)
            xt::view(dQ, b, h, xt::all(), xt::all()) = xt::linalg::dot(ds_slice, k_slice);
        }
    }

    // Step 8: dK = dS^T @ Q using xt::linalg::dot, then reduce to groups
    xt::xarray<float> dK_expanded = xt::zeros<float>({B, H, Sk, D});
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            auto ds_slice = xt::view(dS, b, h, xt::all(), xt::all());  // (Sq, Sk)
            auto q_slice = xt::view(Q, b, h, xt::all(), xt::all());    // (Sq, D) - UNSCALED!
            xt::view(dK_expanded, b, h, xt::all(), xt::all()) = xt::linalg::dot(xt::transpose(ds_slice), q_slice);
        }
    }
    const xt::xarray<float> dK = reduce_grad_to_groups(dK_expanded, G);

    return {dQ, dK, dV, intermediates, attn_output_float};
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
ttnn::Tensor groups_shared_matmul(
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& kv_tensor,
    const bool transpose_a = false,
    const bool transpose_b = false) {
    using namespace ttml;
    const auto [batch_num, heads, seq_len, embedding_dim] = query_tensor.logical_shape().to_array_4D();
    const auto [batch_num_v, groups, seq_len_v, embedding_dim_v] = kv_tensor.logical_shape().to_array_4D();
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
    const auto M = transpose_a ? embedding_dim : seq_len;
    const auto N = transpose_b ? seq_len_v : embedding_dim_v;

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

// helper function to collect grads from the query groups associated
// with each key/value
ttnn::Tensor sum_over_groups(const ttnn::Tensor& ungrouped_grads, const uint32_t groups) {
    using namespace ttml;
    if (ungrouped_grads.logical_shape().rank() != 4) {
        throw std::invalid_argument(
            fmt::format("ungrouped_grads must have rank 4, but got rank {}", ungrouped_grads.logical_shape().rank()));
    }
    // [B,H,S,E]
    const auto [batch_num, num_heads, seq_len, embedding_dim] = ungrouped_grads.logical_shape().to_array_4D();
    if (groups == num_heads) {
        // group size is 1, nothing to do
        return ungrouped_grads;
    }
    // sum over groups:
    // [B,H,S,E] -> [B*G,H/G,S,E] -> [B*G,1,S,E] -> [B,G,S,E]
    auto grouped_grads =
        ttnn::reshape(ungrouped_grads, ttnn::Shape{batch_num * groups, num_heads / groups, seq_len, embedding_dim});
    auto summed_grads = ttnn_fixed::sum_ttnn(grouped_grads, /*dim=*/1, /*keep_dim=*/true);
    return ttnn::reshape(summed_grads, ttnn::Shape{batch_num, groups, seq_len, embedding_dim});
}

std::vector<ttnn::Tensor> composite_sdpa(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& grad_output,
    const std::optional<ttnn::Tensor>& attn_mask,
    const bool return_intermediate = false) {
    // Forward pass with intermediates returned
    // Backward pass return 3 gradients
    using namespace ttml;

    const auto [batch_num, heads, seq_len, embedding_dim] = query.logical_shape().to_array_4D();
    const auto groups = value.logical_shape().to_array_4D()[1];

    const float scale = 1.0F / std::sqrt(static_cast<float>(embedding_dim));
    constexpr auto none = ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam>{};
    auto q_scaled = ttnn::multiply(query, scale, std::nullopt, std::nullopt, std::nullopt, none, none, none);

    // σQ @ K
    ttnn::Tensor qk_scaled = groups_shared_matmul(q_scaled, key, /*transpose_a=*/false, /*transpose_b=*/true);

    if (attn_mask.has_value()) {
        auto mask_tensor = attn_mask.value();
        // ttnn::where when mask is not of the same shape as qk_scaled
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
    // Calculate logsumexp intermediate to test against kernel implementation
    auto max_value = ttnn::max(qk_scaled, /* dim */ 3, /* keepdim */ true);
    auto qk_scaled_sub_max = ttnn::subtract(qk_scaled, max_value);
    auto exp_qk_scaled = ttnn::exp(qk_scaled_sub_max);
    auto sum_exp = ttnn::sum(exp_qk_scaled, /* dim */ 3, /* keepdim */ true);
    auto log_sum_exp = ttnn::log(sum_exp);
    auto lse = ttnn::add(max_value, log_sum_exp);

    // (B, H, S, S)
    auto attention_weights = ttml::metal::softmax(qk_scaled, /* axis */ 3);
    // TODO: add dropout here

    // softmax(σQ@K+mask) @ V
    auto attention_qkv = groups_shared_matmul(attention_weights, value, /*transpose_a=*/false, /*transpose_b=*/false);

    // compute gradients(backward pass)
    auto dL_dout = grad_output;  // (B, H, S, embedding_dim)
    // dL_d(softmax(σQK+mask)) = dL_dout @ value^T
    ttnn::Tensor dL_dattention_weights =
        groups_shared_matmul(dL_dout, value, /*transpose_a=*/false, /*transpose_b=*/true);

    auto dL_dscaled_dot = ttml::metal::softmax_backward(attention_weights, dL_dattention_weights, /* axis */ 3);
    dL_dattention_weights.deallocate();

    dL_dscaled_dot =
        ttnn::multiply(dL_dscaled_dot, scale, std::nullopt, std::nullopt, std::nullopt, none, none, none);  // [B,H,S,S]

    // dL_dQ = dL_dscaled_dot @ key
    ttnn::Tensor dL_dQ = groups_shared_matmul(dL_dscaled_dot, key, /*transpose_a=*/false, /*transpose_b=*/false);

    // dL_dK = Σ_g [dL_dscaled_dot^T @ query]
    ttnn::Tensor dL_dK = ttnn_fixed::matmul(
        dL_dscaled_dot,
        query,
        /*transpose_a=*/true,
        /*transpose_b=*/false);
    dL_dK = sum_over_groups(dL_dK, groups);  // no-op when groups == heads

    // dL_dV = Σ_g [attention_weights^T @ dL_dout]
    ttnn::Tensor dL_dV = ttnn_fixed::matmul(
        attention_weights,
        dL_dout,
        /*transpose_a=*/true,
        /*transpose_b=*/false);
    dL_dV = sum_over_groups(dL_dV, groups);  // no-op when groups == heads

    return {
        /* forward pass output*/ attention_qkv,
        /* logsumexp */ lse,
        /* dL_dQ */ dL_dQ,
        /* dL_dK */ dL_dK,
        /* dL_dV */ dL_dV,
        /*attention_weights*/ qk_scaled};
}

// ========== Test Configuration ==========
struct SDPABackwardTestConfig {
    uint32_t batch_size;
    uint32_t sequence_length;
    uint32_t key_sequence_length = 0U;  // 0 means same as sequence_length (the query length)
    uint32_t query_dim;
    uint32_t key_value_dim;
    uint32_t value_dim = 0U;  // 0 means same as key_value_dim; total V dim = num_kv_heads * head_dim_v
    uint32_t num_query_heads;
    uint32_t num_kv_heads;
    float dropout_prob = 0.0F;
    // Tolerance for backward gradient checks (dQ/dK/dV vs float reference).
    float atol = 3e-2F;
    float rtol = 3e-2F;
    // Tolerance for the recomputed forward attn output / intermediates checks.
    // Kept separate because bf16 cancellation outliers in the FW pass appear at deep-causal
    // rows with small output magnitudes, but they don't propagate to dQ/dK/dV at the same
    // magnitude, so gradient checks can stay tight even when FW output needs wider tol.
    float fw_atol = 3e-2F;
    float fw_rtol = 3e-2F;
    std::string test_name = "SDPA Backward Test";
    ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Arbitrary;
    // Gated attention: forward returns Y = O * sigmoid(G) and backward also produces grad_gate.
    bool use_gate = false;
    // Gate logits G are drawn uniformly from [gate_min, gate_max]. Wide ranges saturate the
    // sigmoid (s -> 0 or 1), which drives dG -> 0 and dO -> {0, dY}; gate_min == gate_max == 0
    // gives s == 0.5 exactly.
    float gate_min = -2.0F;
    float gate_max = 2.0F;
    // Forced grouping (0 = the program factory's pick).
    ttml::metal::SDPABackwardProgramConfig program_config{};
};

void run_sdpa_backward_test(const SDPABackwardTestConfig& config) {
    using namespace ttml;

    ASSERT_GT(config.num_query_heads, 0U) << "num_query_heads must be greater than zero";
    ASSERT_GT(config.num_kv_heads, 0U) << "num_kv_heads must be greater than zero";
    // In the BW test config, query_dim and key_value_dim are already per-head dims.
    // value_dim (when > 0) is a TOTAL dim that gets divided by num_kv_heads.
    // When value_dim == 0, V uses the same per-head dim as K.
    if (config.value_dim > 0) {
        ASSERT_EQ(config.value_dim % config.num_kv_heads, 0U) << "value_dim must be divisible by num_kv_heads";
    }

    const uint32_t B = config.batch_size;
    const uint32_t qNH = config.num_query_heads;
    const uint32_t kvNH = config.num_kv_heads;
    const uint32_t S = config.sequence_length;
    const uint32_t Sk = config.key_sequence_length > 0U ? config.key_sequence_length : S;
    const uint32_t qD = config.query_dim;
    const uint32_t kvD = config.key_value_dim;
    const uint32_t vD = config.value_dim > 0 ? config.value_dim / config.num_kv_heads : config.key_value_dim;
    const float dropout_probability = config.dropout_prob;
    const float atol = config.atol;
    const float rtol = config.rtol;
    const float fw_atol = config.fw_atol;
    const float fw_rtol = config.fw_rtol;
    const ttml::metal::AttentionMaskType mask_type = config.mask_type;
    const float scale_factor = 1.0F / std::sqrt(static_cast<float>(qD));

    auto* device = &autograd::ctx().get_device();

    auto& rng = ttml::autograd::ctx().get_generator();
    uint32_t seed = rng();

    // Generate input tensors
    const std::array<std::size_t, 4> query_shape{B, qNH, S, qD};
    const std::array<std::size_t, 4> kv_shape{B, kvNH, Sk, kvD};

    xt::xarray<float> query_tensor = ttml::test_utils::make_uniform_xarray<float>(query_shape, -1.0F, 1.0F, seed);

    // Each input gets its own seed: the generator's values depend only on the seed and the position, so with equal
    // head dims one seed would make dO == Q and V == K bit for bit, and a swapped operand would go unnoticed.
    xt::xarray<float> key_tensor = ttml::test_utils::make_uniform_xarray<float>(kv_shape, -1.0F, 1.0F, seed + 1U);

    const std::array<std::size_t, 4> value_shape{B, kvNH, Sk, vD};
    xt::xarray<float> value_tensor = ttml::test_utils::make_uniform_xarray<float>(value_shape, -1.0F, 1.0F, seed + 2U);

    // Create attention mask in kernel-expected format (1, 1, S, Sk) - broadcasted across batches/heads
    // For AttentionMaskType::None the kernel attends everywhere, so the float and composite
    // references must see an all-ones mask. With equal lengths Causal and Arbitrary both use the
    // lower-triangular mask; with unequal lengths (Arbitrary only) the mask is random, so every K tile
    // is attended and no two rows share a mask.
    xt::xarray<float> attn_mask_tensor;
    if (config.mask_type == ttml::metal::AttentionMaskType::None) {
        attn_mask_tensor = xt::ones<float>({std::size_t{1}, std::size_t{1}, std::size_t{S}, std::size_t{Sk}});
    } else if (Sk == S) {
        attn_mask_tensor = generate_attn_mask(query_tensor);
    } else {
        attn_mask_tensor = make_random_attn_mask(S, Sk, seed + 4U);
    }

    const std::array<std::size_t, 4> grad_output_shape{B, qNH, S, vD};
    xt::xarray<float> grad_output_tensor =
        ttml::test_utils::make_uniform_xarray<float>(grad_output_shape, -1.0F, 1.0F, seed + 3U);

    const xt::xarray<float> scale_query_tensor = scale_tensor(query_tensor, scale_factor);
    const auto scaled_query = core::from_xtensor(scale_query_tensor, device);

    const auto query = core::from_xtensor(query_tensor, device);
    const auto key = core::from_xtensor(key_tensor, device);
    const auto value = core::from_xtensor(value_tensor, device);
    const auto attn_mask = core::from_xtensor(attn_mask_tensor, device);
    const auto grad_output = core::from_xtensor(grad_output_tensor, device);

    // ========== Optional gate ==========
    // Forward: Y = O * s with s = sigmoid(G), G shaped like grad_output (B, qNH, S, vD).
    // Backward receives dY (grad_output) and Y (attn_output). The ungated float reference below is
    // fed dO = dY * s, which is the gradient that reaches the attention block. The gate gradient
    // is dG = dY * O * s * (1 - s). G has its own seed too, so G != dY.
    const bool use_gate = config.use_gate;
    xt::xarray<float> gate_sigmoid;
    xt::xarray<float> effective_grad_output_tensor = grad_output_tensor;
    std::optional<ttnn::Tensor> gate = std::nullopt;
    if (use_gate) {
        const xt::xarray<float> gate_tensor =
            config.gate_min == config.gate_max ? xt::xarray<float>(xt::full_like(grad_output_tensor, config.gate_min))
                                               : ttml::test_utils::make_uniform_xarray<float>(
                                                     grad_output_shape, config.gate_min, config.gate_max, seed + 5U);
        gate_sigmoid = 1.0F / (1.0F + xt::exp(-gate_tensor));
        effective_grad_output_tensor = grad_output_tensor * gate_sigmoid;
        gate = core::from_xtensor(gate_tensor, device);
    }

    // ========== Pure Float Reference (Ground Truth) ==========
    auto float_gradients =
        float_sdpa_backward(query_tensor, key_tensor, value_tensor, effective_grad_output_tensor, attn_mask_tensor);
    const auto& float_dQ = float_gradients[0];
    const auto& float_dK = float_gradients[1];
    const auto& float_dV = float_gradients[2];
    const auto& float_intermediates = float_gradients[3];
    const auto& float_attn_output = float_gradients[4];  // ungated O

    // ========== Composite Implementation (uses ttnn ops) ==========
    // Ungated rows only. Only the composite's forward output is asserted; its gradients feed shape checks and
    // the informational comparisons below. Gated rows already check the forward against the float reference,
    // so they skip the composite and the full set of ttnn backward compiles it costs per row.
    xt::xarray<float> composite_attn_output_cpu;
    xt::xarray<float> composite_dQ;
    xt::xarray<float> composite_dK;
    xt::xarray<float> composite_dV;
    if (!use_gate) {
        auto composite_output = composite_sdpa(query, key, value, grad_output, attn_mask, /*return_intermediate=*/true);
        composite_attn_output_cpu = core::to_xtensor(/* attn_output */ composite_output[0]);
        composite_dQ = core::to_xtensor(/* dL_dQ */ composite_output[2]);
        composite_dK = core::to_xtensor(/* dL_dK */ composite_output[3]);
        composite_dV = core::to_xtensor(/* dL_dV */ composite_output[4]);
    }

    // ========== SDPA Forward Kernel (get attn_output and intermediates) ==========
    const auto sdpa_fw_result = ttml::metal::sdpa_fw(
        query,
        key,
        value,
        mask_type,
        mask_type == ttml::metal::AttentionMaskType::Arbitrary ? std::make_optional(attn_mask) : std::nullopt,
        dropout_probability,
        /*return_intermediates=*/true,
        gate);

    // sdpa_fw returns std::vector<std::optional<ttnn::Tensor>>, unwrap with .value()
    const auto kernel_attn_output = sdpa_fw_result[0].value();  // Y when gated, O otherwise
    const auto kernel_intermediates = sdpa_fw_result[1].value();

    // ========== SDPA Backward Kernel (using forward kernel outputs) ==========
    // For Causal mask: both sdpa_bw_q and sdpa_bw_kv now support on-the-fly causal mask generation
    // For Arbitrary mask: pass the mask tensor
    // When gated, pass the raw upstream dY and the gated forward output Y; the kernel applies the gate.
    const auto op_result = ttml::metal::sdpa_bw(
        grad_output,
        kernel_attn_output,
        query,
        key,
        value,
        kernel_intermediates,
        mask_type,
        mask_type == ttml::metal::AttentionMaskType::Arbitrary ? std::make_optional(attn_mask) : std::nullopt,
        dropout_probability,
        gate,
        /*preallocated_grad_gate=*/std::nullopt,
        /*grads=*/{},
        config.program_config);

    // Convert forward kernel outputs for comparison
    const xt::xarray<float> kernel_attn_output_cpu = core::to_xtensor(kernel_attn_output);
    const xt::xarray<float> kernel_intermediates_cpu = core::to_xtensor(kernel_intermediates);

    // The kernel forward output is gated; the float reference is not.
    const xt::xarray<float> expected_float_attn_output =
        use_gate ? xt::eval(float_attn_output * gate_sigmoid) : float_attn_output;

    const auto& [kernel_dQ, kernel_dK, kernel_dV, kernel_dGate] = op_result;
    const xt::xarray<float> sdpa_bw_dQ = core::to_xtensor(kernel_dQ.value());  // dL_dQ
    const xt::xarray<float> sdpa_bw_dK = core::to_xtensor(kernel_dK.value());  // dL_dK
    const xt::xarray<float> sdpa_bw_dV = core::to_xtensor(kernel_dV.value());  // dL_dV

    // Verify shapes match
    ASSERT_EQ(sdpa_bw_dQ.shape(), float_dQ.shape()) << "kernel_dQ shape != float_dQ shape";
    ASSERT_EQ(sdpa_bw_dK.shape(), float_dK.shape()) << "kernel_dK shape != float_dK shape";
    ASSERT_EQ(sdpa_bw_dV.shape(), float_dV.shape()) << "kernel_dV shape != float_dV shape";
    if (!use_gate) {
        ASSERT_EQ(sdpa_bw_dQ.shape(), composite_dQ.shape()) << "kernel_dQ shape != composite_dQ shape";
        ASSERT_EQ(sdpa_bw_dK.shape(), composite_dK.shape()) << "kernel_dK shape != composite_dK shape";
        ASSERT_EQ(sdpa_bw_dV.shape(), composite_dV.shape()) << "kernel_dV shape != composite_dV shape";
    }

    // Check for NaN/Inf values
    EXPECT_TRUE(xt::all(xt::isfinite(float_dQ))) << "float_dQ contains NaN or Inf values";
    EXPECT_TRUE(xt::all(xt::isfinite(float_dK))) << "float_dK contains NaN or Inf values";
    EXPECT_TRUE(xt::all(xt::isfinite(float_dV))) << "float_dV contains NaN or Inf values";
    if (!use_gate) {
        EXPECT_TRUE(xt::all(xt::isfinite(composite_dQ))) << "composite_dQ contains NaN or Inf values";
        EXPECT_TRUE(xt::all(xt::isfinite(composite_dK))) << "composite_dK contains NaN or Inf values";
        EXPECT_TRUE(xt::all(xt::isfinite(composite_dV))) << "composite_dV contains NaN or Inf values";
    }
    EXPECT_TRUE(xt::all(xt::isfinite(sdpa_bw_dQ))) << "kernel_dQ contains NaN or Inf values";
    EXPECT_TRUE(xt::all(xt::isfinite(sdpa_bw_dK))) << "kernel_dK contains NaN or Inf values";
    EXPECT_TRUE(xt::all(xt::isfinite(sdpa_bw_dV))) << "kernel_dV contains NaN or Inf values";

    // ========== Comparisons ==========
    // Forward pass checks (use fw_atol/fw_rtol — bf16 cancellation outliers in attn
    // output don't propagate to dQ/dK/dV at the same magnitude, so the gradient checks
    // below stay on the tighter atol/rtol).
    const bool fw_attn_output_matches =
        use_gate || xt::allclose(kernel_attn_output_cpu, composite_attn_output_cpu, fw_rtol, fw_atol);
    // Kernel forward attn output vs FLOAT reference — the bf16-free check that tells us
    // whether the kernel is the outlier (vs composite which is also bf16).
    const bool fw_attn_output_matches_float =
        xt::allclose(kernel_attn_output_cpu, expected_float_attn_output, fw_rtol, fw_atol);
    // Compare kernel intermediates (FP32 logsumexp) vs float reference (value at pos 0 only)
    const bool fw_intermediates_matches = xt::allclose(kernel_intermediates_cpu, float_intermediates, fw_rtol, fw_atol);

    // Backward pass checks
    const bool kernel_dQ_matches_float = xt::allclose(sdpa_bw_dQ, float_dQ, rtol, atol);
    const bool kernel_dK_matches_float = xt::allclose(sdpa_bw_dK, float_dK, rtol, atol);
    const bool kernel_dV_matches_float = xt::allclose(sdpa_bw_dV, float_dV, rtol, atol);
    [[maybe_unused]] const bool composite_dQ_matches_float =
        use_gate || xt::allclose(composite_dQ, float_dQ, rtol, atol);
    [[maybe_unused]] const bool composite_dK_matches_float =
        use_gate || xt::allclose(composite_dK, float_dK, rtol, atol);
    [[maybe_unused]] const bool composite_dV_matches_float =
        use_gate || xt::allclose(composite_dV, float_dV, rtol, atol);

    // Assertions
    EXPECT_TRUE(fw_attn_output_matches) << "Forward attn output (vs composite) mismatch in " << config.test_name;
    EXPECT_TRUE(fw_attn_output_matches_float) << "Forward attn output (vs float) mismatch in " << config.test_name;
    EXPECT_TRUE(fw_intermediates_matches) << "Forward intermediates mismatch in " << config.test_name;
    EXPECT_TRUE(kernel_dQ_matches_float) << "Kernel dQ vs Float mismatch in " << config.test_name;
    EXPECT_TRUE(kernel_dK_matches_float) << "Kernel dK vs Float mismatch in " << config.test_name;
    EXPECT_TRUE(kernel_dV_matches_float) << "Kernel dV vs Float mismatch in " << config.test_name;

    // ========== Gate gradient ==========
    if (use_gate) {
        ASSERT_TRUE(kernel_dGate.has_value()) << "sdpa_bw must return grad_gate when a gate is passed";
        const xt::xarray<float> sdpa_bw_dG = core::to_xtensor(kernel_dGate.value());
        // dG = dY * O * s * (1 - s), with O the ungated float reference output.
        const xt::xarray<float> float_dG =
            grad_output_tensor * float_attn_output * gate_sigmoid * (1.0F - gate_sigmoid);
        ASSERT_EQ(sdpa_bw_dG.shape(), float_dG.shape()) << "kernel_dG shape != float_dG shape";
        EXPECT_TRUE(xt::all(xt::isfinite(sdpa_bw_dG))) << "kernel_dG contains NaN or Inf values";
        EXPECT_TRUE(xt::allclose(sdpa_bw_dG, float_dG, rtol, atol))
            << "Kernel dG vs Float mismatch in " << config.test_name;

        // |dG| <= |dY| / 4 and is mostly below 2e-2, so the gradient tolerance above would let a dG that is off by
        // ~10% everywhere through. As the forward does for the gate, check dG against the kernel's own Y and the
        // bf16 dY and gate the device sees: dG = dY * Y * (1 - s) = dY * Y * sigmoid(-G). That leaves the
        // SFPU sigmoid and a few bf16 roundings.
        constexpr float kGateGradAtol = 1e-4F;
        constexpr float kGateGradRtol = 1e-2F;
        const xt::xarray<float> device_dG =
            core::to_xtensor(grad_output) * kernel_attn_output_cpu / (1.0F + xt::exp(core::to_xtensor(gate.value())));
        EXPECT_TRUE(xt::allclose(sdpa_bw_dG, device_dG, kGateGradRtol, kGateGradAtol))
            << "Kernel dG != dY * Y * sigmoid(-G) on the device's own bf16 values in " << config.test_name;
    } else {
        EXPECT_FALSE(kernel_dGate.has_value()) << "sdpa_bw must not return grad_gate without a gate";
    }

    // Note: Composite implementation (ttnn ops based) may have slightly larger numerical errors
    // for larger batch/sequence sizes due to accumulated precision loss in intermediate ops.
    // These checks are informational - the kernel implementation is the authoritative reference.
    // Uncomment for debugging if needed:
    // EXPECT_TRUE(composite_dQ_matches_float) << "Composite dQ vs Float mismatch in " << config.test_name;
    // EXPECT_TRUE(composite_dK_matches_float) << "Composite dK vs Float mismatch in " << config.test_name;
    // EXPECT_TRUE(composite_dV_matches_float) << "Composite dV vs Float mismatch in " << config.test_name;
}

// ========== Test Cases ==========

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_SmallBatch) {
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .test_name = "SmallBatch (B=2, S=128, D=64, H=4)"};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, NIGHTLY_NanoGPTConfig) {
    // D=128 needs wider tolerance: 2x inner dim accumulation depth in BF16 matmul
    // causes larger forward-to-backward precision cascade for dQ/dK
    SDPABackwardTestConfig config{
        .batch_size = 64U,
        .sequence_length = 256U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 6U,
        .num_kv_heads = 6U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "NanoGPTConfig (B=64, S=256, D=128, H=6)"};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, NIGHTLY_LargerSequence) {
    SDPABackwardTestConfig config{
        .batch_size = 4U,
        .sequence_length = 1024U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 8U,
        .num_kv_heads = 8U,
        .dropout_prob = 0.0F,
        .test_name = "LargerSequence (B=4, S=1024, D=128, H=8)"};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_GroupedQueryAttention) {
    // Test GQA: more query heads than kv heads
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 8U,
        .num_kv_heads = 2U,  // 4 query heads per kv head
        .dropout_prob = 0.0F,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .test_name = "GroupedQueryAttention (qH=8, kvH=2)"};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_TinyLlamaConfig) {
    // Match TinyLlama training config from configs/training_shakespeare_tinyllama.yaml
    // num_heads: 32, num_groups: 4, embedding_dim: 2048, max_sequence_length: 2048
    // head_dim = 2048 / 32 = 64
    // heads_per_group = 32 / 4 = 8
    //
    // Widened atol/rtol from 2e-2 to 3e-2 for HiFi3 (Wormhole default). HiFi3 vs HiFi4 on
    // dV gives essentially identical bulk error (MAE 1.24e-3 vs 1.27e-3, max_abs 3.16e-2 in
    // both), but HiFi3 leaves a handful of small-|y| elements (|y| ~ 0.5–1) with
    // |d| ~ 0.020–0.022 just above the 2e-2 atol — xt::allclose passes if
    // |d| <= atol OR |d| <= rtol*max(|a|,|b|), so small-|y| elements need atol headroom.
    // 3e-2 covers the observed worst small-|y| outlier (0.022) with margin.
    SDPABackwardTestConfig config{
        .batch_size = 1U,
        .sequence_length = 256U,  // Using smaller seq for faster test (full is 2048)
        .query_dim = 64U,         // head_dim = embedding_dim / num_heads = 2048 / 32
        .key_value_dim = 64U,
        .num_query_heads = 32U,  // num_heads from config
        .num_kv_heads = 4U,      // num_groups from config (8 query heads per kv head)
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "TinyLlamaConfig (B=1, S=256, D=64, qH=32, kvH=4)"};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, NIGHTLY_Arbitrary_GQA_HeadDim128) {
    // Qwen3 training path: explicit (arbitrary) mask, no gate, head_dim 128, 8 query heads per K/V head.
    // Same tolerance as NIGHTLY_NanoGPTConfig, the other D=128 row.
    SDPABackwardTestConfig config{
        .batch_size = 1U,
        .sequence_length = 256U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 16U,
        .num_kv_heads = 2U,
        .dropout_prob = 0.0F,
        .test_name = "NIGHTLY_Arbitrary_GQA_HeadDim128 (B=1, S=256, D=128, qH=16, kvH=2)"};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, NIGHTLY_Arbitrary_GQA_Gated_HeadDim256) {
    // Qwen3.8 full-attention layers: explicit (arbitrary) mask, output gate, head_dim 256, 6 query heads per K/V head.
    SDPABackwardTestConfig config{
        .batch_size = 1U,
        .sequence_length = 256U,
        .query_dim = 256U,
        .key_value_dim = 256U,
        .num_query_heads = 24U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .test_name = "NIGHTLY_Arbitrary_GQA_Gated_HeadDim256 (B=1, S=256, D=256, qH=24, kvH=4)",
        .use_gate = true};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_CausalMask_MHA) {
    // Test causal mask with Multi-Head Attention
    // Both sdpa_bw_q and sdpa_bw_kv support on-the-fly causal mask generation
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .test_name = "CausalMask_MHA (B=2, S=128, D=64, H=4)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_CausalMask_GQA) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // Test causal mask with Grouped Query Attention
    // Both sdpa_bw_q and sdpa_bw_kv support on-the-fly causal mask generation
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 256U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 8U,
        .num_kv_heads = 2U,  // GQA: 4 query heads per KV head
        .dropout_prob = 0.0F,
        .atol = 2e-2F,
        .rtol = 2e-2F,
        .test_name = "CausalMask_GQA (B=2, S=256, D=64, qH=8, kvH=2)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, NIGHTLY_CausalMask_NanoGPTConfig) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    // D=128 + S=1024: wider tolerance for accumulated BF16 rounding
    SDPABackwardTestConfig config{
        .batch_size = 64U,
        .sequence_length = 256U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 6U,
        .num_kv_heads = 6U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "CausalMask_NanoGPTConfig (B=64, S=256, D=128, H=6)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, NIGHTLY_CausalMask_LargerSequence) {
    SKIP_FOR_LLK_ASSERTS("Skip due to too large code size when assert is enabled.");
    SDPABackwardTestConfig config{
        .batch_size = 4U,
        .sequence_length = 1024U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 8U,
        .num_kv_heads = 8U,
        .dropout_prob = 0.0F,
        .test_name = "CausalMask_LargerSeq (B=4, S=1024, D=128, H=8)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

// ========== Different V Dimension Tests (qE == kE != vE) ==========

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_DiffVDim_Causal_SmallV) {
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "DiffVDim_Causal_SmallV (qD=32, vD=16)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_DiffVDim_Causal_LargeV) {
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .value_dim = 128U,
        .num_query_heads = 4U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "DiffVDim_Causal_LargeV (qD=16, vD=32)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_DiffVDim_ArbitraryMask) {
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "DiffVDim_ArbitraryMask (qD=32, vD=16)",
        .mask_type = ttml::metal::AttentionMaskType::Arbitrary};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_DiffVDim_GQA_Causal) {
    SDPABackwardTestConfig config{
        .batch_size = 2U,
        .sequence_length = 128U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .value_dim = 32U,
        .num_query_heads = 8U,
        .num_kv_heads = 2U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "DiffVDim_GQA_Causal (qD=8, vD=16, qH=8, kvH=2)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

TEST_F(SDPABackwardTest, DiffVDim_SingleTile) {
    SDPABackwardTestConfig config{
        .batch_size = 1U,
        .sequence_length = 32U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .value_dim = 32U,
        .num_query_heads = 2U,
        .num_kv_heads = 2U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "DiffVDim_SingleTile (qD=32, vD=16, S=32)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

// Disabled: non-deterministic accuracy failures — https://github.com/tenstorrent/tt-metal/issues/46121
TEST_F(SDPABackwardTest, DISABLED_DiffVDim_MultiBatch) {
    SDPABackwardTestConfig config{
        .batch_size = 4U,
        .sequence_length = 128U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 4U,
        .dropout_prob = 0.0F,
        .atol = 3e-2F,
        .rtol = 3e-2F,
        .test_name = "DiffVDim_MultiBatch (B=4, qD=32, vD=16)",
        .mask_type = ttml::metal::AttentionMaskType::Causal};
    run_sdpa_backward_test(config);
}

// ========== Gated attention ==========
// Forward: Y = (P @ V) * sigmoid(G). Backward receives dY and Y, gates dO = dY * sigmoid(G)
// internally, hands the gated dO to the KV kernel, and additionally returns dG.
//
// Three things in the gate path can break, and the table below covers each of them once:
//   * the Q kernel's gate helper and the dP matmul over vWt tiles per row: Dh_v 16 / 64 / 128
//     give vWt 1 / 2 / 4, with Dh_v != Dh_qk in two rows so gate rows are sized by V, not Q;
//   * row indexing of gate / grad_gate / gated dO: batch, head, GQA accumulation of several
//     query heads' gated dO into one K/V head, and (nightly) balanced light/heavy row pairs;
//   * the runtime-arg layout with (Arbitrary) and without (Causal / None) a DRAM mask.
// Every row checks dQ / dK / dV against the ungated references fed dO = dY * sigmoid(G), and dG
// against dY * O * s * (1 - s). The saturated-gate row reuses the first row's shape, so it hits
// the program cache and only pays for the kernel run.

class SDPABackwardGateTest : public ::testing::TestWithParam<SDPABackwardTestConfig> {
protected:
    void SetUp() override {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(42);
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }
};

TEST_P(SDPABackwardGateTest, MatchesReference) {
    run_sdpa_backward_test(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    GateShapes,
    SDPABackwardGateTest,
    ::testing::Values(
        // Dh_v = 16 -> vWt = 1, Dh_v < Dh_qk, causal, standard (non-balanced) path.
        SDPABackwardTestConfig{
            .batch_size = 1U,
            .sequence_length = 32U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .value_dim = 32U,  // 2 heads * 16
            .num_query_heads = 2U,
            .num_kv_heads = 2U,
            .test_name = "NIGHTLY_SmallV_Causal",
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .use_gate = true},
        // Same shape as above (program-cache hit) with |G| up to 10: s -> 0 closes the gate (dO -> 0),
        // s -> 1 opens it (dO -> dY), and dG -> 0 at both ends. Catches sign errors and NaNs in the
        // (1 - s) path.
        SDPABackwardTestConfig{
            .batch_size = 1U,
            .sequence_length = 32U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .value_dim = 32U,  // 2 heads * 16
            .num_query_heads = 2U,
            .num_kv_heads = 2U,
            .test_name = "NIGHTLY_SmallV_Causal_SaturatedGate",
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .use_gate = true,
            .gate_min = -10.0F,
            .gate_max = 10.0F},
        // Dh_v = 64 -> vWt = 2. Three batches, a DRAM mask and GQA: gate / grad_gate / gated dO rows are
        // indexed by global row across batches, the gate runtime args follow the mask args, and the KV
        // kernel accumulates the gated dO of two query heads into each K/V head.
        SDPABackwardTestConfig{
            .batch_size = 3U,
            .sequence_length = 64U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .num_query_heads = 4U,
            .num_kv_heads = 2U,
            .test_name = "NIGHTLY_Arbitrary_GQA_3B",
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary,
            .use_gate = true},
        // Dh_v = 128 -> vWt = 4 with Dh_qk = 32: the gate helper loops over four tiles per row and the dP
        // matmul accumulates four gated dO tiles. No mask, so the gate helper is the only extra work
        // between u_scaler and the K/V loop.
        SDPABackwardTestConfig{
            .batch_size = 1U,
            .sequence_length = 64U,
            .query_dim = 32U,
            .key_value_dim = 32U,
            .value_dim = 256U,  // 2 heads * 128
            .num_query_heads = 2U,
            .num_kv_heads = 2U,
            .test_name = "NIGHTLY_LargeV_NoMask",
            .mask_type = ttml::metal::AttentionMaskType::None,
            .use_gate = true},
        // Balanced-parallelism path combined with GQA: heavy and light rows of a pair belong to the same
        // query head, and their gated dO feeds a K/V head shared with three other query heads.
        SDPABackwardTestConfig{
            .batch_size = 4U,
            .sequence_length = 256U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .test_name = "NIGHTLY_Balanced_GQA_Causal",
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .use_gate = true}),
    [](const ::testing::TestParamInfo<SDPABackwardTestConfig>& info) { return info.param.test_name; });

// Forced grouping (several query heads per dQ item, several K/V rows per dK/dV item) against the float reference,
// independently of the bitwise comparison with the one-head, one-row backward in SDPABackwardGroupingTest; the
// one-head, one-row row checks that layout itself. 6 batches x 6 query heads (3 per K/V head) x 16 sequence tiles =
// 576 Q rows and 6 x 2 x 16 = 192 K/V rows, more than the 130 cores of a p150, so both kernels pair rows.
class SDPABackwardGroupedReferenceTest : public SDPABackwardGateTest {};

TEST_P(SDPABackwardGroupedReferenceTest, MatchesReference) {
    run_sdpa_backward_test(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    GroupedShapes,
    SDPABackwardGroupedReferenceTest,
    ::testing::Values(
        SDPABackwardTestConfig{
            .batch_size = 6U,
            .sequence_length = 512U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .num_query_heads = 6U,
            .num_kv_heads = 2U,
            .test_name = "NIGHTLY_Heads3_Rows2",
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .program_config = {.heads_per_item = 3U, .kv_rows_per_item = 2U}},
        SDPABackwardTestConfig{
            .batch_size = 6U,
            .sequence_length = 512U,
            .query_dim = 64U,
            .key_value_dim = 64U,
            .num_query_heads = 6U,
            .num_kv_heads = 2U,
            .test_name = "Heads1_Rows1",
            .mask_type = ttml::metal::AttentionMaskType::Causal,
            .program_config = {.heads_per_item = 1U, .kv_rows_per_item = 1U}}),
    [](const ::testing::TestParamInfo<SDPABackwardTestConfig>& info) { return info.param.test_name; });

// ========== Negative Shape-Mismatch Tests ==========

TEST_F(SDPABackwardTest, ShapeMismatch_GradOutputLastDim) {
    using namespace ttml;

    constexpr std::size_t B = 1U, H = 2U, S = 64U, D_qk = 64U, D_v = 32U;
    auto* device = &autograd::ctx().get_device();
    auto& rng = autograd::ctx().get_generator();
    uint32_t seed = rng();

    const std::array<std::size_t, 4> qk_shape{B, H, S, D_qk};
    const std::array<std::size_t, 4> v_shape{B, H, S, D_v};

    auto query = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(qk_shape, -1.0F, 1.0F, seed), device);
    auto key = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(qk_shape, -1.0F, 1.0F, seed), device);
    auto value = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(v_shape, -1.0F, 1.0F, seed), device);

    auto fw_result = metal::sdpa_fw(
        query, key, value, metal::AttentionMaskType::Causal, std::nullopt, 0.0F, /*return_intermediates=*/true);
    auto attn_output = fw_result[0].value();
    auto intermediates = fw_result[1].value();

    // grad_output with WRONG last dim (D_qk instead of D_v)
    auto bad_grad_output =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(qk_shape, -1.0F, 1.0F, seed), device);

    EXPECT_ANY_THROW(metal::sdpa_bw(
        bad_grad_output, attn_output, query, key, value, intermediates, metal::AttentionMaskType::Causal))
        << "sdpa_bw should reject grad_output whose last dim doesn't match value's last dim";
}

// ========== Validation-Contract Negative Tests ==========
// Each test below takes a minimal valid input set and corrupts exactly one property,
// checking that sdpa_bw rejects it instead of silently producing garbage gradients.

namespace {

struct SdpaBwInputs {
    ttnn::Tensor grad_output;
    ttnn::Tensor attn_output;
    ttnn::Tensor query;
    ttnn::Tensor key;
    ttnn::Tensor value;
    ttnn::Tensor intermediates;
};

SdpaBwInputs make_minimal_sdpa_bw_inputs() {
    using namespace ttml;
    constexpr std::size_t B = 1U, H = 1U, S = 32U, D = 32U;
    constexpr std::size_t kIntermediateWidth = 32U;  // one logsumexp tile per query row
    auto* device = &autograd::ctx().get_device();
    auto& rng = autograd::ctx().get_generator();
    const uint32_t seed = rng();

    const std::array<std::size_t, 4> shape{B, H, S, D};
    const std::array<std::size_t, 4> interm_shape{B, H, S, kIntermediateWidth};

    const auto make_bf16 = [&](const std::array<std::size_t, 4>& s) {
        return core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(s, -1.0F, 1.0F, seed), device);
    };
    return SdpaBwInputs{
        .grad_output = make_bf16(shape),
        .attn_output = make_bf16(shape),
        .query = make_bf16(shape),
        .key = make_bf16(shape),
        .value = make_bf16(shape),
        .intermediates = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
            ttml::test_utils::make_uniform_xarray<float>(interm_shape, -1.0F, 1.0F, seed), device)};
}

}  // namespace

TEST_F(SDPABackwardTest, Validation_RejectsFP32Inputs) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    auto* device = &autograd::ctx().get_device();

    const std::array<std::size_t, 4> shape{1U, 1U, 32U, 32U};
    const auto fp32_tensor = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device);

    EXPECT_ANY_THROW(metal::sdpa_bw(
        fp32_tensor, in.attn_output, in.query, in.key, in.value, in.intermediates, metal::AttentionMaskType::None))
        << "sdpa_bw should reject FP32 grad_output (input CBs are sized for BFLOAT16 tiles)";

    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output, fp32_tensor, in.query, in.key, in.value, in.intermediates, metal::AttentionMaskType::None))
        << "sdpa_bw should reject FP32 attn_output (input CBs are sized for BFLOAT16 tiles)";
}

TEST_F(SDPABackwardTest, Validation_RejectsMalformedGate) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    auto* device = &autograd::ctx().get_device();

    // Gate must have grad_output's shape (B, H, S, vE); here vE is doubled.
    const std::array<std::size_t, 4> wrong_shape{1U, 1U, 32U, 64U};
    const auto wrong_shape_gate =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(wrong_shape, -1.0F, 1.0F, 42U), device);
    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        in.intermediates,
        metal::AttentionMaskType::None,
        std::nullopt,
        0.0F,
        wrong_shape_gate))
        << "sdpa_bw should reject a gate whose shape differs from grad_output";

    // Gate must be BFLOAT16 (gate CB pages are sized for BFLOAT16 tiles).
    const std::array<std::size_t, 4> shape{1U, 1U, 32U, 32U};
    const auto fp32_gate = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device);
    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        in.intermediates,
        metal::AttentionMaskType::None,
        std::nullopt,
        0.0F,
        fp32_gate))
        << "sdpa_bw should reject an FP32 gate";
}

TEST_F(SDPABackwardTest, Validation_RejectsMalformedPreallocatedGradGate) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    auto* device = &autograd::ctx().get_device();

    const std::array<std::size_t, 4> shape{1U, 1U, 32U, 32U};
    const auto gate = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device);
    const auto call_with_grad_gate = [&](const ttnn::Tensor& grad_gate) {
        return metal::sdpa_bw(
            in.grad_output,
            in.attn_output,
            in.query,
            in.key,
            in.value,
            in.intermediates,
            metal::AttentionMaskType::None,
            std::nullopt,
            0.0F,
            gate,
            grad_gate);
    };

    // The writer fills grad_gate with grad_output-shaped (B, H, S, vE) tiles; here vE is doubled.
    const std::array<std::size_t, 4> wrong_shape{1U, 1U, 32U, 64U};
    const auto wrong_shape_grad_gate =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(wrong_shape, -1.0F, 1.0F, 42U), device);
    EXPECT_ANY_THROW(call_with_grad_gate(wrong_shape_grad_gate))
        << "sdpa_bw should reject a preallocated_grad_gate whose shape differs from grad_output";

    // The writer emits BFLOAT16 tiles, so an FP32 buffer would be misread.
    const auto fp32_grad_gate = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device);
    EXPECT_ANY_THROW(call_with_grad_gate(fp32_grad_gate)) << "sdpa_bw should reject an FP32 preallocated_grad_gate";

    const auto row_major_grad_gate = core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device, ttnn::Layout::ROW_MAJOR);
    EXPECT_ANY_THROW(call_with_grad_gate(row_major_grad_gate))
        << "sdpa_bw should reject a ROW_MAJOR preallocated_grad_gate";

    // A well-formed buffer is still rejected when no grad_gate is computed. Without a gate and with only grad_V
    // requested, the Q op (which validates the buffer) does not even run, so sdpa_bw has to check it itself.
    const auto grad_gate =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device);
    const auto call_with_grads = [&](const std::optional<ttnn::Tensor>& g, const metal::SDPABackwardGrads& grads) {
        return metal::sdpa_bw(
            in.grad_output,
            in.attn_output,
            in.query,
            in.key,
            in.value,
            in.intermediates,
            metal::AttentionMaskType::None,
            std::nullopt,
            0.0F,
            g,
            grad_gate,
            grads);
    };
    const auto rejects_preallocated_grad_gate = ::testing::ThrowsMessage<std::runtime_error>(
        ::testing::HasSubstr("preallocated_grad_gate needs a gate and grads.gate"));
    EXPECT_THAT([&] { call_with_grads(std::nullopt, {.query = false, .key = false}); }, rejects_preallocated_grad_gate)
        << "sdpa_bw should reject a preallocated_grad_gate without a gate";
    EXPECT_THAT([&] { call_with_grads(gate, {.gate = false}); }, rejects_preallocated_grad_gate)
        << "sdpa_bw should reject a preallocated_grad_gate when grad_gate is not requested";
}

// The Q and KV ops each reject a request for none of their outputs, so sdpa_bw launches neither when no grad is
// requested.
TEST_F(SDPABackwardTest, NoRequestedGradReturnsNoGrads) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    const auto [grad_q, grad_k, grad_v, grad_gate] = metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        in.intermediates,
        metal::AttentionMaskType::None,
        /*attn_mask=*/std::nullopt,
        /*dropout_probability=*/0.0F,
        /*gate=*/std::nullopt,
        /*preallocated_grad_gate=*/std::nullopt,
        {.query = false, .key = false, .value = false, .gate = false});
    EXPECT_FALSE(grad_q.has_value());
    EXPECT_FALSE(grad_k.has_value());
    EXPECT_FALSE(grad_v.has_value());
    EXPECT_FALSE(grad_gate.has_value());
}

TEST_F(SDPABackwardTest, Validation_RejectsRowMajorGate) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    auto* device = &autograd::ctx().get_device();

    // Gate must be TILE layout: the reader streams it tile by tile into the gate CB.
    const std::array<std::size_t, 4> shape{1U, 1U, 32U, 32U};
    const auto row_major_gate = core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, 42U), device, ttnn::Layout::ROW_MAJOR);
    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        in.intermediates,
        metal::AttentionMaskType::None,
        std::nullopt,
        0.0F,
        row_major_gate))
        << "sdpa_bw should reject a ROW_MAJOR gate";
}

TEST_F(SDPABackwardTest, GateTest_ProgramCacheHitReadsNewGate) {
    // On a program-cache hit, override_runtime_arguments patches three gate-related addresses in the Q kernel:
    // the gate input, the grad_gate output and the gated-dO buffer handed to the KV kernel. Run the gated
    // backward twice at identical shapes with two different gates alive at the same time, so the second gate
    // cannot land at the first gate's address. Every output of the second run is checked against references
    // built from the second gate, so a stale address for any of the three buffers shows up as a mismatch.
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();

    constexpr std::size_t B = 1U, H = 2U, S = 64U, D = 64U;
    constexpr auto mask_type = metal::AttentionMaskType::Causal;
    const std::array<std::size_t, 4> shape{B, H, S, D};
    auto& rng = autograd::ctx().get_generator();
    const uint32_t seed = rng();

    auto q = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), device);
    auto k = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 1U), device);
    auto v = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 2U), device);
    auto dY = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 3U), device);
    const xt::xarray<float> dY_host = core::to_xtensor(dY);

    // The second gate is the first shifted by a constant, so both sigmoid(g) and sigmoid(g) * (1 - sigmoid(g))
    // differ almost everywhere. (Negating the gate would not do: s(1 - s) is symmetric in g, so grad_gate would
    // be identical for both gates.) Read both back so the host references use the bf16 values the device sees.
    auto gate_a =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -4.0F, 4.0F, seed + 4U), device);
    const xt::xarray<float> gate_a_host = core::to_xtensor(gate_a);
    auto gate_b = core::from_xtensor(xt::eval(gate_a_host + 1.5F), device);
    const xt::xarray<float> gate_b_host = core::to_xtensor(gate_b);
    ASSERT_NE(gate_a.mesh_buffer().address(), gate_b.mesh_buffer().address())
        << "Both gates must be alive at distinct device addresses for this test to mean anything";
    const xt::xarray<float> s_b = 1.0F / (1.0F + xt::exp(-gate_b_host));

    // Ungated forward gives O and the logsumexp; gated forwards give Y_a and Y_b for the two backward runs.
    auto fw = metal::sdpa_fw(q, k, v, mask_type, std::nullopt, 0.0F, true);
    const auto O = fw[0].value();
    const auto lse = fw[1].value();
    const xt::xarray<float> O_host = core::to_xtensor(O);
    const auto Y_a = metal::sdpa_fw(q, k, v, mask_type, std::nullopt, 0.0F, true, gate_a)[0].value();
    const auto Y_b = metal::sdpa_fw(q, k, v, mask_type, std::nullopt, 0.0F, true, gate_b)[0].value();

    // Reference for the second run: the ungated backward fed dO = dY * sigmoid(gate_b). This also exercises
    // the ungated Q and KV programs, so the cache counts below only see the gated Q program.
    auto dO_b = core::from_xtensor(xt::eval(dY_host * s_b), device);
    const auto [dQ_ref, dK_ref, dV_ref, dG_none] = metal::sdpa_bw(dO_b, O, q, k, v, lse, mask_type);
    ASSERT_FALSE(dG_none.has_value());
    const xt::xarray<float> dQ_ref_host = core::to_xtensor(dQ_ref.value());
    const xt::xarray<float> dK_ref_host = core::to_xtensor(dK_ref.value());
    const xt::xarray<float> dV_ref_host = core::to_xtensor(dV_ref.value());
    const xt::xarray<float> dG_ref_host = dY_host * O_host * s_b * (1.0F - s_b);

    const auto entries_before = device->num_program_cache_entries();
    const auto [dQ_a, dK_a, dV_a, dG_a] = metal::sdpa_bw(dY, Y_a, q, k, v, lse, mask_type, std::nullopt, 0.0F, gate_a);
    const auto entries_after_first = device->num_program_cache_entries();
    // Guard against a vacuous test: the first gated run must actually populate the cache.
    ASSERT_GT(entries_after_first, entries_before) << "program cache not populated by the first gated run";

    const auto [dQ_b, dK_b, dV_b, dG_b] = metal::sdpa_bw(dY, Y_b, q, k, v, lse, mask_type, std::nullopt, 0.0F, gate_b);
    EXPECT_EQ(device->num_program_cache_entries(), entries_after_first)
        << "second gated run at identical shapes compiled a new program instead of hitting the cache";
    ASSERT_TRUE(dG_a.has_value());
    ASSERT_TRUE(dG_b.has_value());

    const xt::xarray<float> dQ_b_host = core::to_xtensor(dQ_b.value());
    const xt::xarray<float> dK_b_host = core::to_xtensor(dK_b.value());
    const xt::xarray<float> dV_b_host = core::to_xtensor(dV_b.value());
    const xt::xarray<float> dG_b_host = core::to_xtensor(dG_b.value());

    // The device applies sigmoid on the SFPU and the reference on the host, so allow a few bf16 ULP.
    constexpr float atol = 1e-2F, rtol = 2e-2F;
    EXPECT_TRUE(xt::allclose(dQ_b_host, dQ_ref_host, rtol, atol)) << "Cache-hit dQ does not match the second gate";
    EXPECT_TRUE(xt::allclose(dK_b_host, dK_ref_host, rtol, atol))
        << "Cache-hit dK does not match the second gate (stale gated-dO handoff buffer?)";
    EXPECT_TRUE(xt::allclose(dV_b_host, dV_ref_host, rtol, atol))
        << "Cache-hit dV does not match the second gate (stale gated-dO handoff buffer?)";
    // dG_ref_host already uses the device's O, dY and gate, so only the relative tolerance needs slack: an atol
    // of 3e-2 would exceed most of |dG|.
    EXPECT_TRUE(xt::allclose(dG_b_host, dG_ref_host, 3e-2F, 1e-4F))
        << "Cache-hit grad_gate does not match the second gate (stale gate or grad_gate address?)";

    // And the second run must not have reproduced the first run's outputs.
    EXPECT_FALSE(xt::allclose(dQ_b_host, core::to_xtensor(dQ_a.value()), rtol, atol))
        << "Cache-hit run reproduced the first gate's dQ: stale gate address";
    EXPECT_FALSE(xt::allclose(dG_b_host, core::to_xtensor(dG_a.value()), rtol, atol))
        << "Cache-hit run reproduced the first gate's grad_gate: stale gate address";
}

TEST_F(SDPABackwardTest, GateTest_AutogradGateGradMatchesKernel) {
    // ops::scaled_dot_product_attention must route the gate through autograd: the backward node passes it to
    // sdpa_bw and adds grad_gate to gate->get_grad(). The second case leaves only the gate requiring grad, so the
    // node must not be pruned. The op runs the same kernels on the same inputs as the direct calls below, so the
    // gradients must be bit-identical, even though the op writes grad_gate into the forward output's buffer. The
    // gated dO gets its own buffer, so dY must come back unchanged.
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();

    constexpr std::size_t B = 1U, H = 2U, S = 64U, D = 64U;
    constexpr auto mask_type = metal::AttentionMaskType::Causal;  // what the op uses when no mask is passed
    const std::array<std::size_t, 4> shape{B, H, S, D};
    auto& rng = autograd::ctx().get_generator();
    const uint32_t seed = rng();

    const auto q = core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), device);
    const auto k =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 1U), device);
    const auto v =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 2U), device);
    const auto dY =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed + 3U), device);
    const auto gate =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -4.0F, 4.0F, seed + 4U), device);
    const xt::xarray<float> dY_host = core::to_xtensor(dY);

    // Direct kernel reference.
    const auto fw = metal::sdpa_fw(q, k, v, mask_type, std::nullopt, 0.0F, true, gate);
    const auto [dQ_ref, dK_ref, dV_ref, dG_ref] =
        metal::sdpa_bw(dY, fw[0].value(), q, k, v, fw[1].value(), mask_type, std::nullopt, 0.0F, gate);
    ASSERT_TRUE(dG_ref.has_value());
    const xt::xarray<float> dQ_ref_host = core::to_xtensor(dQ_ref.value());
    const xt::xarray<float> dK_ref_host = core::to_xtensor(dK_ref.value());
    const xt::xarray<float> dV_ref_host = core::to_xtensor(dV_ref.value());
    const xt::xarray<float> dG_ref_host = core::to_xtensor(dG_ref.value());

    for (const bool qkv_requires_grad : {true, false}) {
        SCOPED_TRACE(qkv_requires_grad ? "Q, K, V and gate require grad" : "only the gate requires grad");
        auto q_t = autograd::create_tensor(q, qkv_requires_grad);
        auto k_t = autograd::create_tensor(k, qkv_requires_grad);
        auto v_t = autograd::create_tensor(v, qkv_requires_grad);
        auto gate_t = autograd::create_tensor(gate, /*requires_grad=*/true);

        auto out = ops::scaled_dot_product_attention(q_t, k_t, v_t, std::nullopt, 0.0F, gate_t);
        ASSERT_TRUE(out->get_node().has_value()) << "the gate requires grad, so the backward node must not be pruned";
        out->set_grad(dY);
        out->backward();

        ASSERT_TRUE(gate_t->is_grad_initialized()) << "backward did not populate gate->get_grad()";
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(gate_t->get_grad()), dG_ref_host)))
            << "gate->get_grad() differs from metal::sdpa_bw's grad_gate";
        EXPECT_EQ(gate_t->get_grad().mesh_buffer().address(), out->get_value().mesh_buffer().address())
            << "grad_gate should be written into the forward output's buffer";
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(out->get_grad()), dY_host)))
            << "the gated dO must not be written into the output gradient's buffer";
        if (qkv_requires_grad) {
            EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(q_t->get_grad()), dQ_ref_host)));
            EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(k_t->get_grad()), dK_ref_host)));
            EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(v_t->get_grad()), dV_ref_host)));
        } else {
            EXPECT_FALSE(q_t->is_grad_initialized());
            EXPECT_FALSE(k_t->is_grad_initialized());
            EXPECT_FALSE(v_t->is_grad_initialized());
        }
        autograd::ctx().reset_graph();
    }

    // The first gated backward overwrites Y with dG, so a second one over a retained graph must throw rather
    // than hand dG to sdpa_bw as Y.
    {
        auto q_t = autograd::create_tensor(q, /*requires_grad=*/true);
        auto k_t = autograd::create_tensor(k, /*requires_grad=*/true);
        auto v_t = autograd::create_tensor(v, /*requires_grad=*/true);
        auto gate_t = autograd::create_tensor(gate, /*requires_grad=*/true);
        auto out = ops::scaled_dot_product_attention(q_t, k_t, v_t, std::nullopt, 0.0F, gate_t);
        out->set_grad(dY);
        out->backward(/*retain_graph=*/true);
        EXPECT_THROW(out->backward(/*retain_graph=*/true), std::runtime_error);
        autograd::ctx().reset_graph();
    }

    // With a frozen gate there is no grad_gate to write, so Y stays intact and a second backward over a retained
    // graph works.
    {
        auto q_t = autograd::create_tensor(q, /*requires_grad=*/true);
        auto k_t = autograd::create_tensor(k, /*requires_grad=*/true);
        auto v_t = autograd::create_tensor(v, /*requires_grad=*/true);
        auto gate_t = autograd::create_tensor(gate, /*requires_grad=*/false);
        auto out = ops::scaled_dot_product_attention(q_t, k_t, v_t, std::nullopt, 0.0F, gate_t);
        const xt::xarray<float> Y_host = core::to_xtensor(out->get_value());
        out->set_grad(dY);
        out->backward(/*retain_graph=*/true);

        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(out->get_value()), Y_host)))
            << "a frozen gate must leave the forward output intact";
        EXPECT_FALSE(gate_t->is_grad_initialized());
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(q_t->get_grad()), dQ_ref_host)));
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(k_t->get_grad()), dK_ref_host)));
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(v_t->get_grad()), dV_ref_host)));

        // The second pass reads the same Y, so each grad doubles (exactly, in bf16) and Y still stays intact.
        ASSERT_NO_THROW(out->backward(/*retain_graph=*/true));
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(out->get_value()), Y_host)));
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(q_t->get_grad()), 2.0F * dQ_ref_host)));
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(k_t->get_grad()), 2.0F * dK_ref_host)));
        EXPECT_TRUE(xt::all(xt::equal(core::to_xtensor(v_t->get_grad()), 2.0F * dV_ref_host)));
        autograd::ctx().reset_graph();
    }
}

// ========== Skipped grads ==========
// sdpa_bw takes an SDPABackwardGrads field per grad, and each one drops kernel work:
//   * without grad_Q the Q kernel has no K/V loop (no Q / K / V / mask / intermediates reads, no balanced row
//     pairing) and only computes the per-row outputs from dY, Y and G (Y only for u and grad_gate);
//   * the Q kernel's u_scaler output is only computed for grad_K, its gated dO only for grad_K / grad_V with a gate,
//     and grad_V alone without a gate skips the Q kernel entirely;
//   * the KV kernel computes grad_K and grad_V separately, and without grad_K it gets no u_scaler.
// A requested grad must match the full backward bit for bit (the same kernels do the same arithmetic) and the rest
// must be nullopt. Each row then runs again on a second input set, alive at the same time, which must hit the program
// cache and match that set's full backward: a skipped output gets a 0 address, so override_runtime_arguments must
// only patch the requested ones. A stale address would make the second run write into the first run's outputs, so
// those are checked again afterwards; the second run's own buffers may hold an earlier row's values, which is why the
// seed also depends on the row.

namespace {

struct SDPABackwardSkipCase {
    std::string name;
    bool grad_q = true;
    bool grad_k = true;
    bool grad_v = true;
    bool grad_gate = true;
    bool use_gate = false;
    ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal;
    uint32_t batch_size = 1U;
    uint32_t num_query_heads = 2U;
    uint32_t num_kv_heads = 2U;
    uint32_t sequence_length = 64U;
    uint32_t qk_head_dim = 64U;
    uint32_t v_head_dim = 64U;
    ttml::metal::SDPABackwardProgramConfig program_config{};
};

// gtest prints a failing row's parameter through this; without it the row prints as raw bytes.
void PrintTo(const SDPABackwardSkipCase& c, std::ostream* os) {
    *os << c.name;
}

struct SdpaBwSkipInputs {
    ttnn::Tensor grad_output;
    ttnn::Tensor attn_output;
    ttnn::Tensor query;
    ttnn::Tensor key;
    ttnn::Tensor value;
    ttnn::Tensor intermediates;
    std::optional<ttnn::Tensor> attn_mask;
    std::optional<ttnn::Tensor> gate;
};

// With run_forward = false the attention output and the intermediates are random too, for checks that only need the
// shapes (no sdpa_fw launch).
SdpaBwSkipInputs make_sdpa_bw_skip_inputs(const SDPABackwardSkipCase& c, uint32_t seed, bool run_forward = true) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    const std::size_t B = c.batch_size, qNH = c.num_query_heads, kvNH = c.num_kv_heads, S = c.sequence_length;
    const auto uniform = [&](const std::array<std::size_t, 4>& shape, float lo, float hi, uint32_t s) {
        return core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, lo, hi, s), device);
    };

    const auto query = uniform({B, qNH, S, c.qk_head_dim}, -1.0F, 1.0F, seed);
    const auto key = uniform({B, kvNH, S, c.qk_head_dim}, -1.0F, 1.0F, seed + 1U);
    const auto value = uniform({B, kvNH, S, c.v_head_dim}, -1.0F, 1.0F, seed + 2U);
    std::optional<ttnn::Tensor> attn_mask;
    if (c.mask_type == metal::AttentionMaskType::Arbitrary) {
        attn_mask = core::from_xtensor(generate_attn_mask(core::to_xtensor(query)), device);
    }
    std::optional<ttnn::Tensor> gate;
    if (c.use_gate) {
        gate = uniform({B, qNH, S, c.v_head_dim}, -2.0F, 2.0F, seed + 4U);
    }
    ttnn::Tensor attn_output;
    ttnn::Tensor intermediates;
    if (run_forward) {
        const auto fw =
            metal::sdpa_fw(query, key, value, c.mask_type, attn_mask, 0.0F, /*return_intermediates=*/true, gate);
        attn_output = fw[0].value();
        intermediates = fw[1].value();
    } else {
        constexpr std::size_t kIntermediateWidth = 32U;  // one logsumexp tile per query row
        attn_output = uniform({B, qNH, S, c.v_head_dim}, -1.0F, 1.0F, seed + 5U);
        intermediates = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
            ttml::test_utils::make_uniform_xarray<float>(
                std::array<std::size_t, 4>{B, qNH, S, kIntermediateWidth}, -1.0F, 1.0F, seed + 6U),
            device);
    }
    return SdpaBwSkipInputs{
        .grad_output = uniform({B, qNH, S, c.v_head_dim}, -1.0F, 1.0F, seed + 3U),
        .attn_output = attn_output,
        .query = query,
        .key = key,
        .value = value,
        .intermediates = intermediates,
        .attn_mask = attn_mask,
        .gate = gate};
}

using SdpaBwGrads = std::array<std::optional<ttnn::Tensor>, 4>;  // grad_Q, grad_K, grad_V, grad_gate
constexpr std::array<const char*, 4> kSdpaBwGradNames{"grad_Q", "grad_K", "grad_V", "grad_gate"};

SdpaBwGrads run_sdpa_bw(
    const SDPABackwardSkipCase& c,
    const SdpaBwSkipInputs& in,
    const ttml::metal::SDPABackwardGrads& grads,
    const ttml::metal::SDPABackwardProgramConfig& program_config = {}) {
    auto [dQ, dK, dV, dG] = ttml::metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        in.intermediates,
        c.mask_type,
        in.attn_mask,
        0.0F,
        in.gate,
        /*preallocated_grad_gate=*/std::nullopt,
        grads,
        program_config);
    return {std::move(dQ), std::move(dK), std::move(dV), std::move(dG)};
}

void expect_requested_grads(const SDPABackwardSkipCase& c, const SdpaBwGrads& skipped, const SdpaBwGrads& full) {
    const std::array<bool, 4> requested{c.grad_q, c.grad_k, c.grad_v, c.use_gate && c.grad_gate};
    for (size_t i = 0; i < requested.size(); ++i) {
        if (!requested[i]) {
            EXPECT_FALSE(skipped[i].has_value()) << kSdpaBwGradNames[i] << " was not requested";
            continue;
        }
        ASSERT_TRUE(skipped[i].has_value()) << kSdpaBwGradNames[i] << " was requested";
        ASSERT_TRUE(full[i].has_value());
        EXPECT_TRUE(
            xt::all(xt::equal(ttml::core::to_xtensor(skipped[i].value()), ttml::core::to_xtensor(full[i].value()))))
            << kSdpaBwGradNames[i] << " differs from the full backward's";
    }
}

}  // namespace

class SDPABackwardSkipTest : public SDPABackwardTest, public ::testing::WithParamInterface<SDPABackwardSkipCase> {};

TEST_P(SDPABackwardSkipTest, RequestedGradsMatchFullBackward) {
    using namespace ttml;
    const SDPABackwardSkipCase& c = GetParam();
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    // Rows with the same shape would otherwise get the same inputs.
    const uint32_t seed = autograd::ctx().get_generator()() ^ static_cast<uint32_t>(std::hash<std::string>{}(c.name));

    // Both input sets stay alive, so the second one cannot reuse the first one's addresses.
    const auto in_a = make_sdpa_bw_skip_inputs(c, seed);
    const auto in_b = make_sdpa_bw_skip_inputs(c, seed + 10U);
    const auto full_a = run_sdpa_bw(c, in_a, metal::SDPABackwardGrads{});
    const auto full_b = run_sdpa_bw(c, in_b, metal::SDPABackwardGrads{});

    const metal::SDPABackwardGrads grads{.query = c.grad_q, .key = c.grad_k, .value = c.grad_v, .gate = c.grad_gate};
    const auto entries_before = device->num_program_cache_entries();
    const auto skipped_a = run_sdpa_bw(c, in_a, grads);
    const auto entries_after_first = device->num_program_cache_entries();
    // Every row changes the flags of at least one kernel, so its programs must differ from the full backward's.
    ASSERT_GT(entries_after_first, entries_before) << "the skipping run reused the full backward's programs";
    {
        SCOPED_TRACE("first input set");
        expect_requested_grads(c, skipped_a, full_a);
    }

    const auto skipped_b = run_sdpa_bw(c, in_b, grads);
    EXPECT_EQ(device->num_program_cache_entries(), entries_after_first)
        << "second skipping run at identical shapes compiled a new program instead of hitting the cache";
    {
        SCOPED_TRACE("second input set (program-cache hit)");
        expect_requested_grads(c, skipped_b, full_b);
    }
    {
        SCOPED_TRACE("first input set after the cache hit (stale output address?)");
        expect_requested_grads(c, skipped_a, full_a);
    }
}

INSTANTIATE_TEST_SUITE_P(
    SkipCases,
    SDPABackwardSkipTest,
    ::testing::Values(
        // Q kernel with its K/V loop but no u_scaler output; no KV kernel.
        SDPABackwardSkipCase{.name = "OnlyQ", .grad_k = false, .grad_v = false},
        // As OnlyQ without a mask: the K/V loop covers every K/V row and scales instead of masking.
        SDPABackwardSkipCase{
            .name = "OnlyQ_NoMask",
            .grad_k = false,
            .grad_v = false,
            .mask_type = ttml::metal::AttentionMaskType::None},
        // As OnlyQ on balanced row pairs: 2 batches x 8 heads x 16 sequence tiles = 256 Q rows, more than there are
        // cores.
        SDPABackwardSkipCase{
            .name = "OnlyQ_Balanced",
            .grad_k = false,
            .grad_v = false,
            .batch_size = 2U,
            .num_query_heads = 8U,
            .num_kv_heads = 8U,
            .sequence_length = 512U},
        // Q kernel with its K/V loop but no u_scaler; KV kernel with grad_V alone.
        SDPABackwardSkipCase{.name = "FrozenK", .grad_k = false},
        // Q kernel as in the full backward, u_scaler included; KV kernel with grad_K alone. Its Q call and KV inputs
        // match the full backward's, so the new program it needs comes from the KV flags alone.
        SDPABackwardSkipCase{.name = "FrozenV", .grad_v = false},
        // OnlyQ and FrozenK reading a DRAM mask: the Q kernel's masked K/V loop without u_scaler or a gate.
        SDPABackwardSkipCase{
            .name = "OnlyQ_Arbitrary",
            .grad_k = false,
            .grad_v = false,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary},
        SDPABackwardSkipCase{
            .name = "FrozenK_Arbitrary", .grad_k = false, .mask_type = ttml::metal::AttentionMaskType::Arbitrary},
        // Q kernel without its K/V loop, computing only u_scaler, so no mask CB or define even with a DRAM mask;
        // KV kernel with grad_K alone, which does read the mask.
        SDPABackwardSkipCase{
            .name = "OnlyK_Arbitrary",
            .grad_q = false,
            .grad_v = false,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary},
        // KV kernel with grad_K alone on balanced row pairs: 2 batches x 8 K/V heads x 16 sequence tiles = 256 K/V
        // rows, more than there are cores.
        SDPABackwardSkipCase{
            .name = "OnlyK_Balanced",
            .grad_q = false,
            .grad_v = false,
            .batch_size = 2U,
            .num_query_heads = 8U,
            .num_kv_heads = 8U,
            .sequence_length = 512U},
        // No Q kernel; KV kernel with grad_V alone and no u_scaler, on balanced row pairs (same shape as above).
        SDPABackwardSkipCase{
            .name = "OnlyV_Balanced",
            .grad_q = false,
            .grad_k = false,
            .batch_size = 2U,
            .num_query_heads = 8U,
            .num_kv_heads = 8U,
            .sequence_length = 512U},
        // KV kernel with grad_V alone reading a DRAM mask.
        SDPABackwardSkipCase{
            .name = "OnlyV_Arbitrary",
            .grad_q = false,
            .grad_k = false,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary},
        // KV kernel with grad_K alone, causal on unpaired rows (4 K/V rows).
        SDPABackwardSkipCase{.name = "OnlyK_Causal", .grad_q = false, .grad_v = false},
        // KV kernel with grad_K or grad_V alone and no mask.
        SDPABackwardSkipCase{
            .name = "OnlyK_NoMask",
            .grad_q = false,
            .grad_v = false,
            .mask_type = ttml::metal::AttentionMaskType::None},
        SDPABackwardSkipCase{
            .name = "OnlyV_NoMask",
            .grad_q = false,
            .grad_k = false,
            .mask_type = ttml::metal::AttentionMaskType::None},
        // KV kernel with grad_K or grad_V alone, four query heads per K/V head.
        SDPABackwardSkipCase{
            .name = "OnlyK_GQA", .grad_q = false, .grad_v = false, .num_query_heads = 8U, .num_kv_heads = 2U},
        SDPABackwardSkipCase{
            .name = "OnlyV_GQA", .grad_q = false, .grad_k = false, .num_query_heads = 8U, .num_kv_heads = 2U},
        // Q rows that the full backward pairs for balanced parallelism (4 x 8 x 8 = 256); without grad_Q they are
        // split evenly instead. KV kernel with both grads, four query heads per K/V head.
        SDPABackwardSkipCase{
            .name = "FrozenQ_GQA_ManyRows",
            .grad_q = false,
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 256U},
        // Q kernel with its K/V loop and the gated dO but no grad_gate (the op relies on this to keep Y intact).
        SDPABackwardSkipCase{.name = "Gate_FrozenGate", .grad_gate = false, .use_gate = true},
        // Q kernel with its K/V loop on the local gated dO, but no gate output and no u_scaler; the gate runtime
        // args follow the mask args.
        SDPABackwardSkipCase{
            .name = "Gate_OnlyQ_Arbitrary",
            .grad_k = false,
            .grad_v = false,
            .grad_gate = false,
            .use_gate = true,
            .mask_type = ttml::metal::AttentionMaskType::Arbitrary},
        // Q kernel with its K/V loop and the gated dO output but no u_scaler; KV kernel with grad_V alone on it.
        SDPABackwardSkipCase{.name = "Gate_QV_FrozenGate", .grad_k = false, .grad_gate = false, .use_gate = true},
        // As Gate_QV_FrozenGate with grad_gate.
        SDPABackwardSkipCase{.name = "Gate_FrozenK", .grad_k = false, .use_gate = true},
        // Q kernel with its K/V loop and grad_gate, but no gated dO output and no u_scaler; no KV kernel.
        SDPABackwardSkipCase{.name = "Gate_QAndGate", .grad_k = false, .grad_v = false, .use_gate = true},
        // As Gate_QAndGate on balanced row pairs (the OnlyQ_Balanced shape): the balanced Q kernel with a gate and
        // only some of its outputs.
        SDPABackwardSkipCase{
            .name = "Gate_QAndGate_Balanced",
            .grad_k = false,
            .grad_v = false,
            .use_gate = true,
            .batch_size = 2U,
            .num_query_heads = 8U,
            .num_kv_heads = 8U,
            .sequence_length = 512U},
        // Q kernel without its K/V loop computing u_scaler, grad_gate and the gated dO for the KV kernel.
        SDPABackwardSkipCase{.name = "Gate_FrozenQ", .grad_q = false, .use_gate = true},
        // As Gate_FrozenQ without grad_gate.
        SDPABackwardSkipCase{.name = "Gate_FrozenQAndGate", .grad_q = false, .grad_gate = false, .use_gate = true},
        // Q kernel without its K/V loop computing grad_gate and the gated dO, but no u_scaler; KV kernel with grad_V
        // alone on it.
        SDPABackwardSkipCase{.name = "Gate_FrozenQK", .grad_q = false, .grad_k = false, .use_gate = true},
        // Q kernel computing only the gated dO, so it reads neither Y nor anything for the K/V loop; KV kernel with
        // grad_V alone on it.
        SDPABackwardSkipCase{
            .name = "Gate_OnlyV", .grad_q = false, .grad_k = false, .grad_gate = false, .use_gate = true},
        // Q kernel computing only grad_gate, with gate rows sized by V (1 tile) rather than Q / K (2 tiles); no KV
        // kernel.
        SDPABackwardSkipCase{
            .name = "Gate_OnlyGate_SmallV",
            .grad_q = false,
            .grad_k = false,
            .grad_v = false,
            .use_gate = true,
            .v_head_dim = 32U}),
    [](const ::testing::TestParamInfo<SDPABackwardSkipCase>& info) { return info.param.name; });

// ========== GQA reuse: several query heads per dQ item, several K/V rows per dK/dV item ==========
// With causal light/heavy pairing a dQ work item can cover heads_per_item query heads of one K/V group (each K/V row
// is read once for all of them) and a dK/dV work item kv_rows_per_item consecutive K/V rows (the Q-side suffix is read
// once for all of them). Per head and per K/V row the kernels do the same arithmetic in the same order as with one, so
// each row must match the one-head, one-row backward bit for bit; that backward is the one the reference tests above
// check. The forced config must build new programs; a second input set, alive at the same time, must then hit the
// cache and match its own one-head, one-row backward (override_runtime_arguments with the grouped work split).
// Unless noted, 4 batches x 2 K/V heads x 32 sequence tiles = 256 K/V rows and 4 x 8 x 32 = 1024 Q rows, more than
// there are cores; grouped, that is 1024 / 2 / 2 = 256 dQ pairs at two heads per item (several per core) but at most
// 64 dK/dV pairs, one per core.

class SDPABackwardGroupingTest : public SDPABackwardTest, public ::testing::WithParamInterface<SDPABackwardSkipCase> {};

TEST_P(SDPABackwardGroupingTest, MatchesOneHeadOneRowBackward) {
    using namespace ttml;
    const SDPABackwardSkipCase& c = GetParam();
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    const uint32_t seed = autograd::ctx().get_generator()() ^ static_cast<uint32_t>(std::hash<std::string>{}(c.name));

    const auto in_a = make_sdpa_bw_skip_inputs(c, seed);
    const auto in_b = make_sdpa_bw_skip_inputs(c, seed + 10U);
    const metal::SDPABackwardGrads grads{.query = c.grad_q, .key = c.grad_k, .value = c.grad_v, .gate = c.grad_gate};
    const metal::SDPABackwardProgramConfig one_head_one_row{.heads_per_item = 1U, .kv_rows_per_item = 1U};
    const auto ref_a = run_sdpa_bw(c, in_a, grads, one_head_one_row);
    const auto ref_b = run_sdpa_bw(c, in_b, grads, one_head_one_row);

    const auto entries_before = device->num_program_cache_entries();
    const auto grouped_a = run_sdpa_bw(c, in_a, grads, c.program_config);
    const auto entries_after_first = device->num_program_cache_entries();
    // A picked config hashes as 0 and builds new programs whatever it resolves to, so only forced ones prove it.
    if (c.program_config.heads_per_item != 0U && c.program_config.kv_rows_per_item != 0U) {
        ASSERT_GT(entries_after_first, entries_before) << "the grouped run reused the one-head, one-row programs";
    }
    {
        SCOPED_TRACE("first input set");
        expect_requested_grads(c, grouped_a, ref_a);
    }

    const auto grouped_b = run_sdpa_bw(c, in_b, grads, c.program_config);
    EXPECT_EQ(device->num_program_cache_entries(), entries_after_first)
        << "second grouped run at identical shapes compiled a new program instead of hitting the cache";
    {
        SCOPED_TRACE("second input set (program-cache hit)");
        expect_requested_grads(c, grouped_b, ref_b);
    }
}

INSTANTIATE_TEST_SUITE_P(
    GroupingCases,
    SDPABackwardGroupingTest,
    ::testing::Values(
        // The whole group of four heads per item, four K/V rows per item: rows past the item's first see the causal
        // diagonal in later Q rows.
        SDPABackwardSkipCase{
            .name = "Heads4_Rows4",
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 4U, .kv_rows_per_item = 4U}},
        // Gated, V rows one tile wide: the per-head prologue pops dY, Y and G per head and keeps each head's gated dO
        // for the K/V loop; the KV kernel's grouped rows read the gated dO.
        SDPABackwardSkipCase{
            .name = "Gate_Heads4_Rows2_SmallV",
            .use_gate = true,
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .v_head_dim = 32U,
            .program_config = {.heads_per_item = 4U, .kv_rows_per_item = 2U}},
        // Two heads per dQ item, two K/V rows per dK/dV item, with both grads. 8 batches x 4 K/V heads x 32 sequence
        // tiles in items of two rows: 256 dK/dV pairs, several per core.
        SDPABackwardSkipCase{
            .name = "Heads2_Rows2_ManyPairsPerCore",
            .batch_size = 8U,
            .num_query_heads = 8U,
            .num_kv_heads = 4U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 2U, .kv_rows_per_item = 2U}},
        // An odd head count per item at head dim 256: the dQ and dK rows are two DST blocks each, so the heads' and
        // rows' accumulator offsets cross blocks. 3 x 2 K/V heads x 32 tiles = 192 K/V rows, more than the 130 cores
        // of a p150, so dK/dV pairs there too; 576 Q rows.
        SDPABackwardSkipCase{
            .name = "Heads3_Rows2_D256",
            .batch_size = 3U,
            .num_query_heads = 6U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .qk_head_dim = 256U,
            .v_head_dim = 256U,
            .program_config = {.heads_per_item = 3U, .kv_rows_per_item = 2U}},
        // Multi-head attention (one query head per K/V head, so one head per dQ item) on 24 sequence tiles, not a
        // power of two: 6 items of four rows per sequence. Q/K 192 wide and V 128 wide, as DeepSeek's MLA per chip:
        // the Q/K rows take DST blocks of three tiles and the V rows of four.
        SDPABackwardSkipCase{
            .name = "MHA_Rows4_St24_QK192_V128",
            .batch_size = 2U,
            .num_query_heads = 8U,
            .num_kv_heads = 8U,
            .sequence_length = 768U,
            .qk_head_dim = 192U,
            .v_head_dim = 128U,
            .program_config = {.heads_per_item = 1U, .kv_rows_per_item = 4U}},
        // Eight query heads per dQ item and eight K/V rows per dK/dV item, as GRPO Qwen3-32B picks on a p150's 130
        // cores. 4 batches x 2 K/V heads x 32 sequence tiles = 256 K/V rows, so both kernels pair on 110 and 130 cores.
        SDPABackwardSkipCase{
            .name = "Heads8_Rows8",
            .batch_size = 4U,
            .num_query_heads = 16U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 8U, .kv_rows_per_item = 8U}},
        // Without grad_Q the Q kernel only computes u_scaler, so its forced heads_per_item is ignored; the K/V rows
        // are still grouped.
        SDPABackwardSkipCase{
            .name = "FrozenQ_HeadsIgnored_Rows2",
            .grad_q = false,
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 2U, .kv_rows_per_item = 2U}},
        // grad_Q alone: the grouped Q kernel without the u_scaler output; no KV kernel.
        SDPABackwardSkipCase{
            .name = "OnlyQ_Heads2",
            .grad_k = false,
            .grad_v = false,
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 2U, .kv_rows_per_item = 1U}},
        // grad_K alone and grad_V alone on grouped K/V rows (the Q kernel without grad_Q is never paired).
        SDPABackwardSkipCase{
            .name = "OnlyK_Rows2",
            .grad_q = false,
            .grad_v = false,
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 1U, .kv_rows_per_item = 2U}},
        SDPABackwardSkipCase{
            .name = "OnlyV_Rows8",
            .grad_q = false,
            .grad_k = false,
            .batch_size = 4U,
            .num_query_heads = 8U,
            .num_kv_heads = 2U,
            .sequence_length = 1024U,
            .program_config = {.heads_per_item = 1U, .kv_rows_per_item = 8U}},
        // The per-chip Qwen3.8-27B TP4 shape (6 query heads per K/V head, head dim 256) at 8k:
        // the whole group per dQ item and the pick's K/V rows.
        SDPABackwardSkipCase{
            .name = "NIGHTLY_Qwen_PerChip_8k_Heads6",
            .batch_size = 1U,
            .num_query_heads = 6U,
            .num_kv_heads = 1U,
            .sequence_length = 8192U,
            .qk_head_dim = 256U,
            .v_head_dim = 256U,
            .program_config = {.heads_per_item = 6U, .kv_rows_per_item = 0U}},
        // The same shape with the program factory's picks.
        SDPABackwardSkipCase{
            .name = "NIGHTLY_Qwen_PerChip_8k_Picked",
            .batch_size = 1U,
            .num_query_heads = 6U,
            .num_kv_heads = 1U,
            .sequence_length = 8192U,
            .qk_head_dim = 256U,
            .v_head_dim = 256U,
            .program_config = {.heads_per_item = 0U, .kv_rows_per_item = 0U}}),
    [](const ::testing::TestParamInfo<SDPABackwardSkipCase>& info) { return info.param.name; });

// What the cost model picks at the training shapes it changes, with every candidate fitting L1: on the 110 cores of a
// p100 and the QuietBox 2, and on the 130 of a p150 (Merge Gate). The device rows above check that a pick runs
// correctly, not which one it is; these pin it, so a change to the model's constants shows up here. Arguments as the
// program factories pass them: the dQ pick takes batch * kv_heads * (St / 2) group pairs, the dK/dV pick as many row
// pairs.
TEST(SDPABackwardGroupingPickTest, PicksAtTrainingShapes) {
    using namespace ttml::metal::sdpa_bw_grouping;
    const auto fits_all = [](uint32_t) { return true; };
    struct Pick {
        uint32_t heads_per_item, kv_rows_per_item;
    };
    struct Shape {
        const char* name;
        uint32_t batch, q_heads, kv_heads, seq_len, qk_dim, v_dim;
        Pick on_110, on_130;  // expected picks on 110 cores and on a p150's 130
    };
    for (const Shape& c : std::initializer_list<Shape>{
             // Qwen3.8-27B TP4 per chip: grouped at 8k and 16k, one head and one row at 1k.
             {"qwen3_8_tp4_s1k", 1U, 6U, 1U, 1024U, 256U, 256U, {1U, 1U}, {1U, 1U}},
             {"qwen3_8_tp4_s8k", 1U, 6U, 1U, 8192U, 256U, 256U, {3U, 2U}, {6U, 2U}},
             {"qwen3_8_tp4_s16k", 1U, 6U, 1U, 16384U, 256U, 256U, {6U, 4U}, {6U, 2U}},
             // DeepSeek-V2-Lite 16B per chip: MHA (nothing to group in dQ), qk 192 / v 128.
             {"deepseek_16b_s4k", 2U, 2U, 2U, 4096U, 192U, 128U, {1U, 4U}, {1U, 2U}},
             // GRPO Qwen3-32B FSDP and the gated Qwen3.5 attention.
             {"grpo_qwen3_32b_s1k", 8U, 64U, 8U, 1024U, 128U, 128U, {8U, 2U}, {8U, 8U}},
             {"qwen3_5_gated_s1k", 1U, 16U, 4U, 1024U, 256U, 256U, {4U, 1U}, {2U, 1U}},
         }) {
        const uint32_t St = c.seq_len / 32U;
        const uint64_t pairs = uint64_t{c.batch} * c.kv_heads * (St / 2U);
        const uint32_t heads_per_group = c.q_heads / c.kv_heads;
        for (const auto& [cores, expected] : {std::pair{110U, c.on_110}, std::pair{130U, c.on_130}}) {
            SCOPED_TRACE(fmt::format("{} on {} cores", c.name, cores));
            EXPECT_EQ(
                pick_heads_per_item(heads_per_group, pairs, St, c.qk_dim / 32U, c.v_dim / 32U, cores, fits_all),
                expected.heads_per_item);
            EXPECT_EQ(
                pick_kv_rows_per_item(St, pairs, heads_per_group, c.qk_dim / 32U, c.v_dim / 32U, cores, fits_all),
                expected.kv_rows_per_item);
        }
    }
    constexpr uint32_t kCores = 110U;
    // Candidates that do not fit L1 are skipped, and one head or one row (main's layout) is always a candidate.
    EXPECT_EQ(pick_kv_rows_per_item(512U, 256U, 6U, 8U, 8U, kCores, [](uint32_t r) { return r <= 2U; }), 2U);
    EXPECT_EQ(pick_heads_per_item(6U, 256U, 512U, 8U, 8U, kCores, [](uint32_t) { return false; }), 1U);
    EXPECT_EQ(pick_kv_rows_per_item(512U, 256U, 6U, 8U, 8U, kCores, [](uint32_t) { return false; }), 1U);
}

// A forced heads_per_item / kv_rows_per_item that the shape or the work split cannot use is rejected, not ignored.
// Only the shapes matter, so the inputs skip the forward.
TEST_F(SDPABackwardTest, Validation_RejectsUnusableGrouping) {
    using namespace ttml;
    const SDPABackwardSkipCase causal{
        .name = "causal", .batch_size = 4U, .num_query_heads = 8U, .num_kv_heads = 2U, .sequence_length = 1024U};
    const auto in = make_sdpa_bw_skip_inputs(causal, 7U, /*run_forward=*/false);
    const auto run = [&](const SDPABackwardSkipCase& c, const SdpaBwSkipInputs& inputs, uint32_t heads, uint32_t rows) {
        return run_sdpa_bw(c, inputs, {}, {.heads_per_item = heads, .kv_rows_per_item = rows});
    };
    EXPECT_THAT(
        [&] { run(causal, in, 3U, 1U); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("heads_per_item 3 must divide the 4 query heads per key/value head")));
    EXPECT_THAT(
        [&] { run(causal, in, 1U, 3U); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr(
            "kv_rows_per_item 3 must divide the 32 key sequence tiles into an even number of items")));
    // 32 sequence tiles in items of 32 rows: one item per sequence, which cannot pair.
    EXPECT_THAT(
        [&] { run(causal, in, 1U, 32U); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("kv_rows_per_item 32 must divide")));

    // Causal, but 1 x 8 heads x 8 sequence tiles = 64 Q rows: no more rows than cores, so nothing is paired.
    const SDPABackwardSkipCase few_rows{
        .name = "few_rows", .batch_size = 1U, .num_query_heads = 8U, .num_kv_heads = 2U, .sequence_length = 256U};
    const auto in_few_rows = make_sdpa_bw_skip_inputs(few_rows, 7U, /*run_forward=*/false);
    EXPECT_THAT(
        [&] { run(few_rows, in_few_rows, 2U, 1U); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("heads_per_item 2 needs causal attention with light/heavy pairing")));

    // One head per item and one row per item is main's layout, which any shape takes: 3 sequence tiles cannot pair.
    const SDPABackwardSkipCase odd_tiles{
        .name = "odd_tiles", .batch_size = 1U, .num_query_heads = 8U, .num_kv_heads = 2U, .sequence_length = 96U};
    const auto in_odd_tiles = make_sdpa_bw_skip_inputs(odd_tiles, 7U, /*run_forward=*/false);
    EXPECT_NO_THROW(run(odd_tiles, in_odd_tiles, 1U, 1U));

    // Without a causal mask nothing is paired.
    SDPABackwardSkipCase no_mask = causal;
    no_mask.mask_type = metal::AttentionMaskType::None;
    const auto in_no_mask = make_sdpa_bw_skip_inputs(no_mask, 7U, /*run_forward=*/false);
    EXPECT_THAT(
        [&] { run(no_mask, in_no_mask, 2U, 1U); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("heads_per_item 2 needs causal attention with light/heavy pairing")));
    EXPECT_THAT(
        [&] { run(no_mask, in_no_mask, 1U, 2U); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("kv_rows_per_item 2 needs causal attention with light/heavy pairing")));
}

// The Q op called without `outputs` produces grad_Q and u_scaler, plus grad_gate and the gated dO when given a gate:
// a gated caller that then feeds the KV op the gated dO, as sdpa_bw does, must get it. The defaulted call has to
// build the same program as the explicit request, so the second call hits the cache and returns the same values.
TEST_F(SDPABackwardTest, QOp_UnsetOutputsFollowGate) {
    using namespace ttml;
    using QOutputs = metal::ops::sdpa_bw::device::q::SDPABackwardQOutputs;
    constexpr std::array<const char*, 4> kNames{"grad_Q", "u_scaler", "grad_gate", "gated_grad_output"};
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();

    for (const bool use_gate : {false, true}) {
        SCOPED_TRACE(use_gate ? "with a gate" : "without a gate");
        const SDPABackwardSkipCase c{.name = "QOpDefaults", .use_gate = use_gate};
        const auto in = make_sdpa_bw_skip_inputs(c, autograd::ctx().get_generator()());
        const auto run_q = [&](const std::optional<QOutputs>& outputs) {
            auto [dQ, u_scaler, dG, gated_dO] = ttnn::prim::ttml_sdpa_q_bw(
                in.grad_output,
                in.attn_output,
                in.query,
                in.key,
                in.value,
                c.mask_type,
                in.attn_mask,
                in.intermediates,
                /*dropout_probability=*/0.0F,
                outputs,
                /*preallocated_grad_query=*/std::nullopt,
                /*preallocated_u_scaler=*/std::nullopt,
                in.gate);
            return std::array<std::optional<ttnn::Tensor>, 4>{
                std::move(dQ), std::move(u_scaler), std::move(dG), std::move(gated_dO)};
        };

        const auto defaulted = run_q(std::nullopt);
        const auto entries = device->num_program_cache_entries();
        const auto requested =
            run_q(QOutputs{.grad_query = true, .u_scaler = true, .grad_gate = use_gate, .gated_grad_output = use_gate});
        EXPECT_EQ(device->num_program_cache_entries(), entries)
            << "the defaulted call built a different program from the explicit request";

        const std::array<bool, 4> expected{true, true, use_gate, use_gate};
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(defaulted[i].has_value(), expected[i]) << kNames[i];
            ASSERT_EQ(requested[i].has_value(), expected[i]) << kNames[i];
            if (expected[i]) {
                EXPECT_TRUE(
                    xt::all(xt::equal(core::to_xtensor(defaulted[i].value()), core::to_xtensor(requested[i].value()))))
                    << kNames[i] << " differs from the explicit request's";
            }
        }
    }
}

TEST_F(SDPABackwardTest, Validation_RejectsMalformedIntermediates) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    auto* device = &autograd::ctx().get_device();

    // Wrong shape: last dim must be the 32-wide logsumexp tile
    const std::array<std::size_t, 4> wide_shape{1U, 1U, 32U, 64U};
    const auto wrong_shape_intermediates = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(wide_shape, -1.0F, 1.0F, 42U), device);
    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        wrong_shape_intermediates,
        metal::AttentionMaskType::None))
        << "sdpa_bw should reject intermediates whose shape isn't (B, q_heads, S, 32)";

    // Wrong dtype: the reader streams intermediates as FP32 tiles
    const std::array<std::size_t, 4> interm_shape{1U, 1U, 32U, 32U};
    const auto bf16_intermediates =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(interm_shape, -1.0F, 1.0F, 42U), device);
    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output, in.attn_output, in.query, in.key, in.value, bf16_intermediates, metal::AttentionMaskType::None))
        << "sdpa_bw should reject non-FP32 intermediates";
}

TEST_F(SDPABackwardTest, Validation_RejectsNonzeroDropout) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();

    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        in.query,
        in.key,
        in.value,
        in.intermediates,
        metal::AttentionMaskType::None,
        std::nullopt,
        /*dropout_probability=*/0.5F))
        << "sdpa_bw should reject nonzero dropout: backward has no dropout support and would "
           "silently return gradients of the dropout-free forward";
}

TEST_F(SDPABackwardTest, Validation_RejectsPaddedQK) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    auto* device = &autograd::ctx().get_device();

    // head_dim=48 is not tile-aligned; TILE layout pads it to 64, and the softmax scaler
    // would be computed from the padded dim, silently mis-scaling attention.
    const std::array<std::size_t, 4> unaligned_shape{1U, 1U, 32U, 48U};
    const auto padded_query =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(unaligned_shape, -1.0F, 1.0F, 42U), device);
    const auto padded_key =
        core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(unaligned_shape, -1.0F, 1.0F, 43U), device);

    EXPECT_ANY_THROW(metal::sdpa_bw(
        in.grad_output,
        in.attn_output,
        padded_query,
        padded_key,
        in.value,
        in.intermediates,
        metal::AttentionMaskType::None))
        << "sdpa_bw should reject Q/K with non-tile-aligned head_dim";
}

TEST_F(SDPABackwardTest, Validation_CompositeRejectsMissingMask) {
    using namespace ttml;
    const auto in = make_minimal_sdpa_bw_inputs();
    const auto query = autograd::create_tensor(in.query);
    const auto key = autograd::create_tensor(in.key);
    const auto value = autograd::create_tensor(in.value);

    // Unlike ops::scaled_dot_product_attention, the composite has no causal default: a missing mask must throw
    // rather than silently attend to every key.
    EXPECT_THROW(ops::scaled_dot_product_attention_composite(query, key, value, std::nullopt), std::invalid_argument);
    EXPECT_THROW(
        ops::scaled_dot_product_attention_composite(query, key, value, autograd::TensorPtr{}), std::invalid_argument);
}

// Unequal query and key lengths (Sq != Sk): queries attend a key/value sequence of another length under a
// (1, 1, Sq, Sk) mask, or under no mask. Each row runs metal::sdpa_fw and metal::sdpa_bw and checks the output, the
// LSE and dQ, dK, dV against the fp32 reference. The arbitrary rows take a random mask (run_sdpa_backward_test).
TEST_F(SDPABackwardTest, UnequalSeqLen_Arbitrary_QueryShorter) {
    run_sdpa_backward_test(SDPABackwardTestConfig{
        .batch_size = 2U,
        .sequence_length = 64U,
        .key_sequence_length = 128U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 2U,
        .test_name = "UnequalSeqLen_Arbitrary_QueryShorter (B=2, Sq=64, Sk=128, D=64, qH=4, kvH=2)"});
}

TEST_F(SDPABackwardTest, UnequalSeqLen_Arbitrary_QueryLonger) {
    run_sdpa_backward_test(SDPABackwardTestConfig{
        .batch_size = 2U,
        .sequence_length = 128U,
        .key_sequence_length = 64U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 2U,
        .test_name = "UnequalSeqLen_Arbitrary_QueryLonger (B=2, Sq=128, Sk=64, D=64, qH=4, kvH=2)"});
}

// Odd tile counts on both axes (3 query tiles, 5 key tiles): the forward chunks drop to one tile each, and a K/V or
// mask tile taken modulo the wrong length would land on another row.
TEST_F(SDPABackwardTest, UnequalSeqLen_Arbitrary_OddTiles) {
    run_sdpa_backward_test(SDPABackwardTestConfig{
        .batch_size = 2U,
        .sequence_length = 96U,
        .key_sequence_length = 160U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 2U,
        .test_name = "UnequalSeqLen_Arbitrary_OddTiles (B=2, Sq=96, Sk=160, D=64, qH=4, kvH=2)"});
}

// AttentionMaskType::None with Sq != Sk: every query row attends every key, against an all-ones mask reference.
TEST_F(SDPABackwardTest, UnequalSeqLen_NoMask) {
    run_sdpa_backward_test(SDPABackwardTestConfig{
        .batch_size = 2U,
        .sequence_length = 64U,
        .key_sequence_length = 160U,
        .query_dim = 64U,
        .key_value_dim = 64U,
        .num_query_heads = 4U,
        .num_kv_heads = 2U,
        .test_name = "UnequalSeqLen_NoMask (B=2, Sq=64, Sk=160, D=64, qH=4, kvH=2)",
        .mask_type = ttml::metal::AttentionMaskType::None});
}

// A cross-context shape (a long shared context plus the queries' own rows): 288 K/V tile rows and 256 query tile rows
// give both backward ops two core groups on any grid, and the forward picks a four-tile K/V step (D=128).
TEST_F(SDPABackwardTest, NIGHTLY_UnequalSeqLen_Arbitrary_CrossContext) {
    run_sdpa_backward_test(SDPABackwardTestConfig{
        .batch_size = 2U,
        .sequence_length = 512U,
        .key_sequence_length = 4608U,
        .query_dim = 128U,
        .key_value_dim = 128U,
        .num_query_heads = 8U,
        .num_kv_heads = 1U,
        .test_name = "NIGHTLY_UnequalSeqLen_Arbitrary_CrossContext (B=2, Sq=512, Sk=4608, D=128, qH=8, kvH=1)"});
}

// A second launch at the same shapes, on fresh inputs with a new mask and with every tensor of the first launch still
// alive, must hit the program cache for sdpa_fw and sdpa_bw and match the fp32 reference of its own inputs: a hit that
// kept the first launch's K/V, mask or LSE address would read the first launch's data.
TEST_F(SDPABackwardTest, UnequalSeqLen_ProgramCacheHitOnFreshTensors) {
    using namespace ttml;
    using ttml::test_utils::CacheExpectation;
    constexpr uint32_t B = 2U, qH = 4U, kvH = 2U, D = 64U;
    constexpr auto mask_type = metal::AttentionMaskType::Arbitrary;
    constexpr float atol = 3e-2F, rtol = 3e-2F;

    struct HostInputs {
        xt::xarray<float> query, key, value, grad_output, mask;
    };
    struct DeviceInputs {
        ttnn::Tensor query, key, value, grad_output, mask;
    };

    for (const auto& lengths : {std::pair{64U, 128U}, std::pair{128U, 64U}}) {
        const uint32_t Sq = lengths.first;
        const uint32_t Sk = lengths.second;
        const std::string label = fmt::format("Sq={} Sk={}", Sq, Sk);
        SCOPED_TRACE(label);
        auto& device = ttml::test_utils::device_with_empty_program_cache();

        const auto make_host = [&](uint32_t seed) {
            const auto uniform = [&](std::size_t heads, std::size_t seq, uint32_t tensor_seed) {
                return ttml::test_utils::make_uniform_xarray<float>(
                    std::array<std::size_t, 4>{B, heads, seq, D}, -1.0F, 1.0F, tensor_seed);
            };
            return HostInputs{
                .query = uniform(qH, Sq, seed),
                .key = uniform(kvH, Sk, seed + 1U),
                .value = uniform(kvH, Sk, seed + 2U),
                .grad_output = uniform(qH, Sq, seed + 3U),
                .mask = make_random_attn_mask(Sq, Sk, seed + 4U)};
        };
        const auto upload = [&](const HostInputs& host) {
            return DeviceInputs{
                .query = core::from_xtensor(host.query, &device),
                .key = core::from_xtensor(host.key, &device),
                .value = core::from_xtensor(host.value, &device),
                .grad_output = core::from_xtensor(host.grad_output, &device),
                .mask = core::from_xtensor(host.mask, &device)};
        };
        const HostInputs first_host = make_host(11U);
        const HostInputs second_host = make_host(21U);
        ASSERT_FALSE(xt::all(xt::equal(first_host.mask, second_host.mask))) << "the second launch needs a new mask";
        const DeviceInputs first = upload(first_host);
        const DeviceInputs second = upload(second_host);

        const auto run = [&](const DeviceInputs& in, CacheExpectation expectation, const std::string& launch) {
            auto entries = device.num_program_cache_entries();
            auto fw =
                metal::sdpa_fw(in.query, in.key, in.value, mask_type, in.mask, 0.0F, /*return_intermediates=*/true);
            ttml::test_utils::expect_cache(entries, expectation, label + ": " + launch + " sdpa_fw");
            const ttnn::Tensor output = fw[0].value();
            const ttnn::Tensor lse = fw[1].value();
            entries = device.num_program_cache_entries();
            const auto [dQ, dK, dV, dG] =
                metal::sdpa_bw(in.grad_output, output, in.query, in.key, in.value, lse, mask_type, in.mask);
            ttml::test_utils::expect_cache(entries, expectation, label + ": " + launch + " sdpa_bw");
            return std::array{output, lse, dQ.value(), dK.value(), dV.value()};
        };
        const auto first_out = run(first, CacheExpectation::Miss, "first launch");
        const auto second_out = run(second, CacheExpectation::Hit, "launch on fresh tensors");
        ttml::test_utils::expect_new_buffers(
            {first.query, first.key, first.value, first.mask, first_out[0], first_out[1]},
            {second.query, second.key, second.value, second.mask, second_out[0], second_out[1]},
            label);

        // {dQ, dK, dV, LSE, output} from the reference; the kernels return {output, LSE, dQ, dK, dV}.
        const auto ref = float_sdpa_backward(
            second_host.query, second_host.key, second_host.value, second_host.grad_output, second_host.mask);
        const std::array<std::pair<const char*, const xt::xarray<float>*>, 5> expected{
            {{"output", &ref[4]}, {"LSE", &ref[3]}, {"dQ", ref.data()}, {"dK", &ref[1]}, {"dV", &ref[2]}}};
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_TRUE(xt::allclose(core::to_xtensor(second_out[i]), *expected[i].second, rtol, atol))
                << label << ": " << expected[i].first << " of the launch on fresh tensors";
        }
    }
}

TEST_F(SDPABackwardTest, Validation_UnequalSeqLenRejectsCausalAndMismatchedMask) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    constexpr std::size_t B = 1U, H = 2U, Sq = 32U, Sk = 64U, D = 64U;
    constexpr std::size_t kIntermediateWidth = 32U;  // one logsumexp tile per query row

    const auto make_bf16 = [&](const std::array<std::size_t, 4>& shape, uint32_t seed) {
        return core::from_xtensor(ttml::test_utils::make_uniform_xarray<float>(shape, -1.0F, 1.0F, seed), device);
    };
    const auto q = make_bf16({B, H, Sq, D}, 1U);
    const auto k = make_bf16({B, H, Sk, D}, 2U);
    const auto v = make_bf16({B, H, Sk, D}, 3U);
    const auto grad_output = make_bf16({B, H, Sq, D}, 4U);
    const auto attn_output = make_bf16({B, H, Sq, D}, 5U);
    const auto lse = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(
            std::array<std::size_t, 4>{B, H, Sq, kIntermediateWidth}, -1.0F, 1.0F, 6U),
        device);
    // A (1, 1, Sq, Sq) mask: the shape of an equal-length mask, which no longer matches the keys.
    const auto sq_by_sq_mask =
        core::from_xtensor(xt::xarray<float>(xt::ones<float>(std::array<std::size_t, 4>{1U, 1U, Sq, Sq})), device);

    const auto rejects_causal =
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("A causal mask needs equal query and key"));
    const auto rejects_mask_shape = ::testing::ThrowsMessage<std::runtime_error>(
        ::testing::HasSubstr("Attention mask must be (1, 1, query length, key length)"));

    EXPECT_THAT([&] { static_cast<void>(metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Causal)); }, rejects_causal)
        << "sdpa_fw should reject a causal mask with Sq != Sk";
    EXPECT_THAT(
        [&] { static_cast<void>(metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Arbitrary, sq_by_sq_mask)); },
        rejects_mask_shape)
        << "sdpa_fw should reject a mask that is not (1, 1, Sq, Sk)";
    EXPECT_THAT(
        [&] {
            static_cast<void>(metal::sdpa_bw(grad_output, attn_output, q, k, v, lse, metal::AttentionMaskType::Causal));
        },
        rejects_causal)
        << "sdpa_bw should reject a causal mask with Sq != Sk";
    EXPECT_THAT(
        [&] {
            static_cast<void>(metal::sdpa_bw(
                grad_output, attn_output, q, k, v, lse, metal::AttentionMaskType::Arbitrary, sq_by_sq_mask));
        },
        rejects_mask_shape)
        << "sdpa_bw should reject a mask that is not (1, 1, Sq, Sk)";
}

TEST_F(SDPABackwardTest, KeyTileRangesMatchFullMaskAndReassignOnCacheHit) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();

    // GQA qH=8, kvH=2 (heads_per_group=4 -> exercises kv_partial_slots=4 LPT splitting), Sq=128 (4 q tiles), Sk=256 (8
    // k tiles).
    constexpr uint32_t B = 1U;
    constexpr uint32_t qH = 8U;
    constexpr uint32_t kvH = 2U;
    constexpr uint32_t Sq = 128U;
    constexpr uint32_t Sk = 256U;
    constexpr uint32_t D = 64U;

    // Two distinct 2-span range layouts on the same tensor shapes so pass 1 exercises override_runtime_arguments() +
    // KV LPT unit reassignment on a program cache hit.
    const std::array<std::vector<uint32_t>, 2> range_sets = {{
        // q tile 0: [0,2) U [4,5), q tile 1: [0,2) U [5,6), q tile 2: [0,3) U [6,7), q tile 3: [0,4) U [7,8)
        {0U, 2U, 4U, 5U, 0U, 2U, 5U, 6U, 0U, 3U, 6U, 7U, 0U, 4U, 7U, 8U},
        // q tile 0: [1,3) U [6,8), q tile 1: [0,1) U [4,6), q tile 2: [2,4) U [5,8), q tile 3: [0,2) U [6,8)
        {1U, 3U, 6U, 8U, 0U, 1U, 4U, 6U, 2U, 4U, 5U, 8U, 0U, 2U, 6U, 8U},
    }};

    std::vector<autograd::TensorPtr> keep_alive;
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        SCOPED_TRACE(fmt::format("pass={}", pass));
        const auto& ranges = range_sets[pass];
        const auto q_data = ttml::test_utils::make_uniform_xarray<float>(
            std::array<std::size_t, 4>{B, qH, Sq, D}, -1.0F, 1.0F, 501U + pass * 10U);
        const auto k_data = ttml::test_utils::make_uniform_xarray<float>(
            std::array<std::size_t, 4>{B, kvH, Sk, D}, -1.0F, 1.0F, 502U + pass * 10U);
        const auto v_data = ttml::test_utils::make_uniform_xarray<float>(
            std::array<std::size_t, 4>{B, kvH, Sk, D}, -1.0F, 1.0F, 503U + pass * 10U);
        const auto dout_data = ttml::test_utils::make_uniform_xarray<float>(
            std::array<std::size_t, 4>{B, qH, Sq, D}, -4.0F, 4.0F, 504U + pass * 10U);

        // Mask is non-zero strictly inside the two key-tile spans of each query tile.
        xt::xarray<float> mask_data = xt::zeros<float>({1U, 1U, Sq, Sk});
        for (uint32_t qt = 0; qt < Sq / 32U; ++qt) {
            const uint32_t s0 = ranges[4U * qt], e0 = ranges[4U * qt + 1U];
            const uint32_t s1 = ranges[4U * qt + 2U], e1 = ranges[4U * qt + 3U];
            for (uint32_t r = qt * 32U; r < (qt + 1U) * 32U; ++r) {
                for (uint32_t c = s0 * 32U; c < e0 * 32U; ++c) {
                    mask_data(0, 0, r, c) = 1.0F;
                }
                for (uint32_t c = s1 * 32U; c < e1 * 32U; ++c) {
                    mask_data(0, 0, r, c) = 1.0F;
                }
            }
        }

        auto run = [&](const std::vector<uint32_t>& use_ranges) {
            auto q = autograd::create_tensor(core::from_xtensor(q_data, device), /*requires_grad=*/true);
            auto k = autograd::create_tensor(core::from_xtensor(k_data, device), /*requires_grad=*/true);
            auto v = autograd::create_tensor(core::from_xtensor(v_data, device), /*requires_grad=*/true);
            auto mask = autograd::create_tensor(core::from_xtensor(mask_data, device), /*requires_grad=*/false);
            auto out = ops::scaled_dot_product_attention(q, k, v, mask, 0.0F, std::nullopt, use_ranges);
            out->set_grad(core::from_xtensor(dout_data, device));
            out->backward();
            auto res = std::array{
                core::to_xtensor(out->get_value()),
                core::to_xtensor(q->get_grad()),
                core::to_xtensor(k->get_grad()),
                core::to_xtensor(v->get_grad())};
            if (!use_ranges.empty()) {
                keep_alive.push_back(q);
                keep_alive.push_back(k);
                keep_alive.push_back(v);
                keep_alive.push_back(out);
            }
            autograd::ctx().reset_graph();
            return res;
        };

        const auto ranged = run(ranges);
        const auto full = run({});
        EXPECT_FALSE(xt::allclose(xt::zeros<float>(full[1].shape()), full[1], 5e-2F, 5e-2F));
        EXPECT_FALSE(xt::allclose(xt::zeros<float>(full[2].shape()), full[2], 5e-2F, 5e-2F));
        EXPECT_FALSE(xt::allclose(xt::zeros<float>(full[3].shape()), full[3], 5e-2F, 5e-2F));
        EXPECT_TRUE(xt::allclose(ranged[0], full[0], 3e-2F, 3e-2F));
        EXPECT_TRUE(xt::allclose(ranged[1], full[1], 5e-2F, 5e-2F));
        EXPECT_TRUE(xt::allclose(ranged[2], full[2], 5e-2F, 5e-2F));
        EXPECT_TRUE(xt::allclose(ranged[3], full[3], 5e-2F, 5e-2F));

        // The forward with items of two query tile rows of two heads each: an item's K/V steps cover the ranges of
        // both its rows (two-tile steps).
        const auto q_t = core::from_xtensor(q_data, device);
        const auto k_t = core::from_xtensor(k_data, device);
        const auto v_t = core::from_xtensor(v_data, device);
        const auto mask_t = core::from_xtensor(mask_data, device);
        const metal::SDPAForwardProgramConfig chunked{.q_chunk_size = 64U, .k_chunk_size = 64U, .heads_per_item = 2U};
        const auto fw_chunked = metal::sdpa_fw(
            q_t, k_t, v_t, metal::AttentionMaskType::Arbitrary, mask_t, 0.0F, true, std::nullopt, chunked, ranges);
        EXPECT_TRUE(xt::allclose(core::to_xtensor(fw_chunked[0].value()), full[0], 3e-2F, 3e-2F));

        // Each grad alone, with the ranges, matches the full-mask run: the Q op only restricts grad_Q's K/V loop, and
        // the KV op writes partial sums only for the grads requested.
        const auto fw = metal::sdpa_fw(q_t, k_t, v_t, metal::AttentionMaskType::Arbitrary, mask_t, 0.0F, true);
        const auto dout_t = core::from_xtensor(dout_data, device);
        for (uint32_t which = 0U; which < 3U; ++which) {
            SCOPED_TRACE(fmt::format("grad={}", which));
            const metal::SDPABackwardGrads grads{
                .query = which == 0U, .key = which == 1U, .value = which == 2U, .gate = false};
            const auto grads_out = metal::sdpa_bw(
                dout_t,
                fw[0].value(),
                q_t,
                k_t,
                v_t,
                fw[1].value(),
                metal::AttentionMaskType::Arbitrary,
                mask_t,
                0.0F,
                std::nullopt,
                std::nullopt,
                grads,
                /*program_config=*/{},
                ranges);
            const std::array<std::optional<ttnn::Tensor>, 3> got{
                std::get<0>(grads_out), std::get<1>(grads_out), std::get<2>(grads_out)};
            for (uint32_t g = 0U; g < 3U; ++g) {
                ASSERT_EQ(got[g].has_value(), g == which);
            }
            EXPECT_TRUE(xt::allclose(core::to_xtensor(got[which].value()), full[1U + which], 5e-2F, 5e-2F));
        }
    }
}

// More key rows than the dK/dV op's cores hold as one-row units (40 per core): long keys, several KV heads and a
// batch. Each query tile visits a shared context of key tiles and its own block of them, so each key row is visited by
// one query tile (all four for the context). Consecutive key rows then share a unit, whose query tile ranges cover all
// of theirs; where a unit straddles two blocks, the extra query tile only reaches its rows through the mask.
TEST_F(SDPABackwardTest, KeyTileRangesMoreKeyRowsThanUnitSlots) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = static_cast<uint32_t>(grid.x * grid.y);

    constexpr uint32_t B = 2U;
    constexpr uint32_t qH = 8U;
    constexpr uint32_t kvH = 4U;
    constexpr uint32_t Sq = 128U;
    constexpr uint32_t D = 64U;
    constexpr uint32_t St = Sq / 32U;
    constexpr uint32_t kContextTiles = 2U;
    constexpr uint32_t kMaxUnitsPerCore = 40U;  // sdpa_bw_kv_program_factory.cpp
    const uint32_t block_tiles = (6U * num_cores + St - 1U) / St;
    const uint32_t Kt = kContextTiles + St * block_tiles;
    const uint32_t Sk = Kt * 32U;
    ASSERT_GT(B * kvH * Kt, kMaxUnitsPerCore * num_cores);

    std::vector<uint32_t> ranges;
    for (uint32_t qt = 0; qt < St; ++qt) {
        const uint32_t start = kContextTiles + qt * block_tiles;
        ranges.insert(ranges.end(), {0U, kContextTiles, start, start + block_tiles});
    }
    xt::xarray<float> mask_data = xt::zeros<float>({1U, 1U, Sq, Sk});
    for (uint32_t qt = 0; qt < St; ++qt) {
        for (uint32_t r = qt * 32U; r < (qt + 1U) * 32U; ++r) {
            for (uint32_t span = 0; span < 2U; ++span) {
                for (uint32_t c = ranges[4U * qt + 2U * span] * 32U; c < ranges[4U * qt + 2U * span + 1U] * 32U; ++c) {
                    mask_data(0, 0, r, c) = 1.0F;
                }
            }
        }
    }

    const auto q_data =
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{B, qH, Sq, D}, -1.0F, 1.0F, 601U);
    const auto k_data =
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{B, kvH, Sk, D}, -1.0F, 1.0F, 602U);
    const auto v_data =
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{B, kvH, Sk, D}, -1.0F, 1.0F, 603U);
    const auto dout_data =
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{B, qH, Sq, D}, -4.0F, 4.0F, 604U);

    auto run = [&](const std::vector<uint32_t>& use_ranges) {
        auto q = autograd::create_tensor(core::from_xtensor(q_data, device), /*requires_grad=*/true);
        auto k = autograd::create_tensor(core::from_xtensor(k_data, device), /*requires_grad=*/true);
        auto v = autograd::create_tensor(core::from_xtensor(v_data, device), /*requires_grad=*/true);
        auto mask = autograd::create_tensor(core::from_xtensor(mask_data, device), /*requires_grad=*/false);
        auto out = ops::scaled_dot_product_attention(q, k, v, mask, 0.0F, std::nullopt, use_ranges);
        out->set_grad(core::from_xtensor(dout_data, device));
        out->backward();
        auto res = std::array{
            core::to_xtensor(out->get_value()),
            core::to_xtensor(q->get_grad()),
            core::to_xtensor(k->get_grad()),
            core::to_xtensor(v->get_grad())};
        autograd::ctx().reset_graph();
        return res;
    };

    const auto ranged = run(ranges);
    const auto full = run({});
    EXPECT_FALSE(xt::allclose(xt::zeros<float>(full[2].shape()), full[2], 5e-2F, 5e-2F));
    EXPECT_FALSE(xt::allclose(xt::zeros<float>(full[3].shape()), full[3], 5e-2F, 5e-2F));
    EXPECT_TRUE(xt::allclose(ranged[0], full[0], 3e-2F, 3e-2F));
    EXPECT_TRUE(xt::allclose(ranged[1], full[1], 5e-2F, 5e-2F));
    EXPECT_TRUE(xt::allclose(ranged[2], full[2], 5e-2F, 5e-2F));
    EXPECT_TRUE(xt::allclose(ranged[3], full[3], 5e-2F, 5e-2F));
}

TEST(SDPAKeyTileRanges, TransposeKeepsEmptySecondRangeOrdered) {
    using namespace ttml::metal;
    // Query tiles 0-3 all visit key tile 0 (one contiguous run); query tiles 0 and 2 visit key tile 1 (two runs).
    const std::vector<uint32_t> q_ranges = {
        0U,
        2U,
        2U,
        2U,  // q0 -> k0, k1
        0U,
        1U,
        1U,
        1U,  // q1 -> k0
        0U,
        2U,
        2U,
        2U,  // q2 -> k0, k1
        0U,
        1U,
        1U,
        1U,  // q3 -> k0
    };
    const auto kv_ranges = transpose_tile_ranges(q_ranges, /*q_tiles=*/4U, /*k_tiles=*/2U);
    EXPECT_EQ(kv_ranges, (std::vector<uint32_t>{0U, 4U, 4U, 4U, 0U, 1U, 2U, 3U}));
    EXPECT_NO_THROW(validate_tile_ranges(kv_ranges, /*num_rows=*/2U, /*max_tiles=*/4U, "transpose_tile_ranges"));
}

TEST_F(SDPABackwardTest, Validation_KeyTileRangesRejectsMalformedSpans) {
    using namespace ttml;
    auto* device = &autograd::ctx().get_device();

    const auto q = core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 2U, 32U, 64U}, -1.0F, 1.0F, 1U),
        device);
    const auto k = core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 2U, 64U, 64U}, -1.0F, 1.0F, 2U),
        device);
    const auto v = core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 2U, 64U, 64U}, -1.0F, 1.0F, 3U),
        device);
    const auto mask = core::from_xtensor(
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 1U, 32U, 64U}, 1.0F, 1.0F, 4U),
        device);
    const auto interm = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 2U, 32U, 32U}, 0.0F, 1.0F, 5U),
        device);
    const auto u_scaler = core::from_xtensor<float, ttnn::DataType::FLOAT32>(
        ttml::test_utils::make_uniform_xarray<float>(std::array<std::size_t, 4>{1U, 1U, 64U, 32U}, 0.0F, 1.0F, 6U),
        device);

    const std::array<std::vector<uint32_t>, 3> bad_q_ranges = {{
        {0U, 3U, 3U, 3U},  // endpoint > k_tiles (2)
        {2U, 1U, 2U, 2U},  // reversed span
        {1U, 1U, 1U, 1U},  // both spans empty
    }};
    for (const auto& bad : bad_q_ranges) {
        EXPECT_ANY_THROW(
            metal::sdpa_fw(q, k, v, metal::AttentionMaskType::Arbitrary, mask, 0.0F, true, std::nullopt, {}, bad));
        EXPECT_ANY_THROW(ttnn::prim::ttml_sdpa_q_bw(
            q,
            q,
            q,
            k,
            v,
            metal::AttentionMaskType::Arbitrary,
            mask,
            interm,
            0.0F,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            /*heads_per_item=*/0U,
            bad));
    }

    const std::array<std::vector<uint32_t>, 3> bad_kv_ranges = {{
        {0U, 2U, 2U, 2U, 0U, 1U, 1U, 1U},  // endpoint > q_tiles (1)
        {1U, 0U, 1U, 1U, 0U, 1U, 1U, 1U},  // reversed span
        {0U, 0U, 0U, 0U, 0U, 1U, 1U, 1U},  // both spans empty
    }};
    // Valid ranges pass, so each malformed case below throws on its ranges alone.
    EXPECT_NO_THROW(ttnn::prim::ttml_sdpa_kv_bw(
        q,
        q,
        k,
        v,
        metal::AttentionMaskType::Arbitrary,
        mask,
        interm,
        u_scaler,
        0.0F,
        {},
        std::nullopt,
        std::nullopt,
        /*kv_rows_per_item=*/0U,
        std::vector<uint32_t>{0U, 1U, 1U, 1U, 0U, 1U, 1U, 1U}));
    for (const auto& bad : bad_kv_ranges) {
        EXPECT_ANY_THROW(ttnn::prim::ttml_sdpa_kv_bw(
            q,
            q,
            k,
            v,
            metal::AttentionMaskType::Arbitrary,
            mask,
            interm,
            u_scaler,
            0.0F,
            {},
            std::nullopt,
            std::nullopt,
            /*kv_rows_per_item=*/0U,
            bad));
    }
}
