// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw.hpp"

#include "device/sdpa_bw_kv_device_operation.hpp"
#include "device/sdpa_bw_q_device_operation.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"

namespace ttml::metal {

std::tuple<
    std::optional<ttnn::Tensor>,
    std::optional<ttnn::Tensor>,
    std::optional<ttnn::Tensor>,
    std::optional<ttnn::Tensor>>
sdpa_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& intermediates,
    AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& attn_mask,
    const float dropout_probability,
    const std::optional<ttnn::Tensor>& gate,
    const std::optional<ttnn::Tensor>& preallocated_grad_gate,
    const SDPABackwardGrads& grads,
    const std::vector<uint32_t>& kv_tile_ranges) {
    const bool compute_grad_kv = grads.key || grads.value;
    // There is no grad_gate without a gate.
    const bool compute_grad_gate = grads.gate && gate.has_value();
    TT_FATAL(
        !preallocated_grad_gate.has_value() || compute_grad_gate,
        "sdpa_bw: preallocated_grad_gate needs a gate and grads.gate");
    if (!grads.query && !compute_grad_kv && !compute_grad_gate) {
        return {std::nullopt, std::nullopt, std::nullopt, std::nullopt};
    }

    // Call Q kernel first to compute grad_Q and u_scaler = rowsum(dO * O)
    auto [grad_Q, u_scaler, grad_gate, gated_grad_output] = ttnn::prim::ttml_sdpa_q_bw(
        grad_output,
        attn_output,
        query,
        key,
        value,
        mask_type,
        attn_mask,
        intermediates,
        dropout_probability,
        /*preallocated_grad_query=*/std::nullopt,
        /*preallocated_u_scaler=*/std::nullopt,
        gate,
        preallocated_grad_gate,
        kv_tile_ranges);

    auto drop = [](bool keep, const std::optional<ttnn::Tensor>& t) { return keep ? t : std::nullopt; };
    if (!compute_grad_kv) {
        return {drop(grads.query, grad_Q), std::nullopt, std::nullopt, drop(compute_grad_gate, grad_gate)};
    }

    const auto& kv_grad_output = gated_grad_output.has_value() ? gated_grad_output.value() : grad_output;

    // The dK/dV op walks key rows, so it takes, for each key tile, the query tiles that visit it.
    const auto q_tile_ranges = kv_tile_ranges.empty() ? std::vector<uint32_t>{}
                                                      : transpose_tile_ranges(
                                                            kv_tile_ranges,
                                                            query.logical_shape()[-2] / tt::constants::TILE_HEIGHT,
                                                            key.logical_shape()[-2] / tt::constants::TILE_HEIGHT);
    auto [grad_K, grad_V] = ttnn::prim::ttml_sdpa_kv_bw(
        kv_grad_output,
        query,
        key,
        value,
        mask_type,
        attn_mask,
        intermediates,
        u_scaler,
        dropout_probability,
        /*preallocated_grad_key=*/std::nullopt,
        /*preallocated_grad_value=*/std::nullopt,
        q_tile_ranges);

    if (!q_tile_ranges.empty()) {
        // The KV op wrote fp32 partial sums in slots per KV head ([B, kNH * slots, S, D]): add each head's slots
        // pairwise in fp32 (elementwise adds of fp32 tensors run in full fp32) and round once.
        auto sum_heads = [](const ttnn::Tensor& partial, const ttnn::Tensor& like) {
            const auto& s = like.logical_shape();
            const uint32_t b = s[0] * s[1];
            auto t = ttnn::reshape(partial, ttnn::Shape({b, partial.logical_shape()[1] / s[1], s[2], s[3]}));
            for (uint32_t n = t.logical_shape()[1]; n > 1U; n /= 2U) {
                auto lo = ttnn::slice(
                    t,
                    ttsl::SmallVector<uint32_t>{0U, 0U, 0U, 0U},
                    ttsl::SmallVector<uint32_t>{b, n / 2U, s[2], s[3]},
                    ttsl::SmallVector<uint32_t>{1U, 1U, 1U, 1U});
                auto hi = ttnn::slice(
                    t,
                    ttsl::SmallVector<uint32_t>{0U, n / 2U, 0U, 0U},
                    ttsl::SmallVector<uint32_t>{b, n, s[2], s[3]},
                    ttsl::SmallVector<uint32_t>{1U, 1U, 1U, 1U});
                t = ttnn::add(lo, hi);
            }
            return ttnn::typecast(ttnn::reshape(t, s), like.dtype());
        };
        grad_K = sum_heads(grad_K, key);
        grad_V = sum_heads(grad_V, value);
    }
    return {
        drop(grads.query, grad_Q),
        drop(grads.key, grad_K),
        drop(grads.value, grad_V),
        drop(compute_grad_gate, grad_gate)};
}

}  // namespace ttml::metal
