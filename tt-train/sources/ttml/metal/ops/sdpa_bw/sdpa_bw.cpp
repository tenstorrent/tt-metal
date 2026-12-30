// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw.hpp"

#include "device/sdpa_bw_kv_device_operation.hpp"
#include "device/sdpa_bw_q_device_operation.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/sdpa_kv_units.hpp"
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
    const SDPABackwardProgramConfig& program_config,
    const DeviceTileRanges& key_tile_ranges) {
    const bool compute_grad_q = grads.query;
    const bool compute_grad_k = grads.key;
    const bool compute_grad_v = grads.value;
    const bool compute_grad_kv = compute_grad_k || compute_grad_v;
    // There is no grad_gate without a gate.
    const bool compute_grad_gate = grads.gate && gate.has_value();
    // Checked here rather than in the Q op, which is not launched for every request.
    TT_FATAL(
        !preallocated_grad_gate.has_value() || compute_grad_gate,
        "sdpa_bw: preallocated_grad_gate needs a gate and grads.gate");
    if (!compute_grad_q && !compute_grad_kv && !compute_grad_gate) {
        return {std::nullopt, std::nullopt, std::nullopt, std::nullopt};
    }
    // Also here: transposing the ranges for the KV op indexes by their endpoints, and the Q op, which checks them, is
    // not launched for grad_V alone.
    const uint32_t q_tiles = query.logical_shape()[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t k_tiles = key.logical_shape()[-2] / tt::constants::TILE_HEIGHT;
    if (!key_tile_ranges.empty()) {
        validate_device_tile_ranges(key_tile_ranges, query.device()->num_devices(), q_tiles, k_tiles, "sdpa_bw");
    }

    // The Q kernel produces grad_Q, u_scaler = rowsum(dO * O) for the KV kernel's grad_K, and with a gate grad_gate
    // and the gated dO the KV kernel consumes in place of grad_output (for grad_K and grad_V alike). grad_V needs
    // neither u_scaler nor, without a gate, anything else from the Q kernel, so the Q kernel is skipped then.
    const bool compute_gated_grad_output = gate.has_value() && compute_grad_kv;
    std::optional<ttnn::Tensor> grad_Q;
    std::optional<ttnn::Tensor> u_scaler;
    std::optional<ttnn::Tensor> grad_gate;
    std::optional<ttnn::Tensor> gated_grad_output;
    if (compute_grad_q || compute_grad_k || compute_grad_gate || compute_gated_grad_output) {
        // The key-tile ranges only restrict grad_Q's K/V loop; the Q op ignores them without grad_Q.
        std::tie(grad_Q, u_scaler, grad_gate, gated_grad_output) = ttnn::prim::ttml_sdpa_q_bw(
            grad_output,
            attn_output,
            query,
            key,
            value,
            mask_type,
            attn_mask,
            intermediates,
            dropout_probability,
            ops::sdpa_bw::device::q::SDPABackwardQOutputs{
                .grad_query = compute_grad_q,
                .u_scaler = compute_grad_k,
                .grad_gate = compute_grad_gate,
                .gated_grad_output = compute_gated_grad_output},
            /*preallocated_grad_query=*/std::nullopt,
            /*preallocated_u_scaler=*/std::nullopt,
            gate,
            preallocated_grad_gate,
            // Grouping only shares grad_Q's K/V loop; without grad_Q the Q kernel is one head per row.
            compute_grad_q ? program_config.heads_per_item : 1U,
            key_tile_ranges);
    }

    std::optional<ttnn::Tensor> grad_K;
    std::optional<ttnn::Tensor> grad_V;
    if (compute_grad_kv) {
        const auto& kv_grad_output = gated_grad_output.has_value() ? gated_grad_output.value() : grad_output;

        // The dK/dV op walks key rows, so it takes, for each key tile, the query tiles that visit it.
        DeviceTileRanges query_tile_ranges;
        uint32_t partial_slots = 1U;
        if (!key_tile_ranges.empty()) {
            query_tile_ranges.reserve(key_tile_ranges.size());
            for (const auto& ranges : key_tile_ranges) {
                query_tile_ranges.push_back(transpose_tile_ranges(ranges, q_tiles, k_tiles));
            }
            const auto grid = query.device()->compute_with_storage_grid_size();
            const uint32_t kv_heads = key.logical_shape()[1];
            partial_slots = pick_kv_partial_slots(
                query_tile_ranges,
                {.num_rows = key.logical_shape()[0] * kv_heads * k_tiles,
                 .Kt = k_tiles,
                 .St = q_tiles,
                 .heads_per_group = query.logical_shape()[1] / kv_heads,
                 .num_cores = static_cast<uint32_t>(grid.x * grid.y)});
        }
        std::tie(grad_K, grad_V) = ttnn::prim::ttml_sdpa_kv_bw(
            kv_grad_output,
            query,
            key,
            value,
            mask_type,
            attn_mask,
            intermediates,
            u_scaler,
            dropout_probability,
            {.grad_key = compute_grad_k, .grad_value = compute_grad_v},
            /*preallocated_grad_key=*/std::nullopt,
            /*preallocated_grad_value=*/std::nullopt,
            program_config.kv_rows_per_item,
            query_tile_ranges,
            partial_slots);

        if (partial_slots > 1U) {
            // The KV op wrote fp32 partial sums in partial_slots slots per KV head ([B, kNH * partial_slots, S, D]) for
            // each requested grad: add each head's slots pairwise in fp32 (elementwise adds of fp32 tensors run in full
            // fp32) and round once.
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
            if (grad_K.has_value()) {
                grad_K = sum_heads(grad_K.value(), key);
            }
            if (grad_V.has_value()) {
                grad_V = sum_heads(grad_V.value(), value);
            }
        }
    }

    // Each kernel only produces what was requested; the rest is nullopt.
    return {grad_Q, grad_K, grad_V, grad_gate};
}

}  // namespace ttml::metal
