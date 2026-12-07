// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_routing.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "device/kernels/moe_router_split.hpp"
#include "device/moe_routing_device_operation.hpp"
#include "device/moe_routed_combine_reduce_scatter_device_operation.hpp"
#include "device/moe_routing_index_all_gather_device_operation.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::per_core_routed_expert_ffn {

ttnn::Tensor moe_pack_rows(const ttnn::Tensor& x) { return ttnn::prim::moe_pack_rows(x); }

ttnn::Tensor prepare_moe_router_gate(const ttnn::Tensor& gate) {
    using namespace tt::tt_metal;
    const auto& shape = gate.logical_shape();
    TT_FATAL(gate.dtype() == DataType::FLOAT32, "gate must be FLOAT32, got {}", gate.dtype());
    TT_FATAL(shape.rank() == 2 || shape.rank() == 3, "gate must be [d, E] or [heads, d, E], got {}", shape);
    const uint32_t heads = shape.rank() == 3 ? shape[0] : 1;
    const uint32_t d = shape[-2], experts = shape[-1];
    TT_FATAL(d % moe_router::kGroup == 0, "d ({}) must be a multiple of {}", d, moe_router::kGroup);
    constexpr uint32_t NG = moe_router::kGatePieces, KG = moe_router::kGroup;

    // Per (head, group of KG k, expert): P = 2^floor(log2 max |g|); piece j is the rest rounded to the grid
    // P * 2^(2 - kGateBits (j + 1)), so it has at most kGateBits significant bits (exact in bf16).
    const std::vector<float> g = gate.to_vector<float>();
    std::vector<float> pieces(static_cast<size_t>(heads) * NG * d * experts, 0.0f);
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t k0 = 0; k0 < d; k0 += KG) {
            for (uint32_t e = 0; e < experts; ++e) {
                double rest[KG];
                double largest = 0.0;
                for (uint32_t k = 0; k < KG; ++k) {
                    rest[k] = g[(static_cast<size_t>(h) * d + k0 + k) * experts + e];
                    largest = std::max(largest, std::abs(rest[k]));
                }
                if (largest == 0.0) {
                    continue;
                }
                int exponent = 0;
                std::frexp(largest, &exponent);
                for (uint32_t j = 0; j < NG; ++j) {
                    const double grid =
                        std::ldexp(1.0, exponent - 1 + 2 - static_cast<int>(moe_router::kGateBits * (j + 1)));
                    for (uint32_t k = 0; k < KG; ++k) {
                        const double q = std::nearbyint(rest[k] / grid) * grid;
                        pieces[((static_cast<size_t>(h) * NG + j) * d + k0 + k) * experts + e] = static_cast<float>(q);
                        rest[k] -= q;
                    }
                }
            }
        }
    }
    return Tensor::from_vector(
        std::move(pieces),
        TensorSpec(
            ttnn::Shape({heads, NG * d, experts}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig{})));
}

namespace {

// The router's two programs (scores, then top-k and weights): [weights, indices] or, packed, [routing].
std::vector<ttnn::Tensor> route(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale,
    const std::string& score_func,
    bool packed) {
    TT_FATAL(
        score_func == "sigmoid" || score_func == "softmax",
        "score_func must be \"sigmoid\" or \"softmax\", got \"{}\"",
        score_func);
    const auto& xs = x.logical_shape();
    TT_FATAL(xs.rank() == 2 || xs.rank() == 3, "x must be [tokens, d] or [heads, tokens, d], got {}", xs);
    const uint32_t tokens = xs[-2];
    const uint32_t experts = gate.logical_shape()[-1];
    const ttnn::Tensor x3 = xs.rank() == 2 ? ttnn::reshape(x, ttnn::Shape({1, tokens, xs[-1]})) : x;
    const ttnn::Tensor bias3 =
        bias.logical_shape().rank() == 2 ? ttnn::reshape(bias, ttnn::Shape({1, 1, experts})) : bias;
    auto [scores, biased] = ttnn::prim::moe_router_scores(x3, gate, bias3, score_func == "sigmoid");
    auto out = ttnn::prim::moe_router_topk(
        scores, biased, n_activated_experts, tokens, route_scale, score_func == "softmax", packed);
    scores.deallocate();
    biased.deallocate();
    return out;
}

}  // namespace

std::tuple<ttnn::Tensor, ttnn::Tensor> moe_router(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale,
    const std::string& score_func) {
    auto out = route(x, gate, bias, n_activated_experts, route_scale, score_func, false);
    if (x.logical_shape().rank() == 2) {
        const ttnn::Shape rows({x.logical_shape()[-2], n_activated_experts});
        return {ttnn::reshape(out[0], rows), ttnn::reshape(out[1], rows)};
    }
    return {out[0], out[1]};
}

ttnn::Tensor moe_router_packed(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale,
    const std::string& score_func) {
    auto out = route(x, gate, bias, n_activated_experts, route_scale, score_func, true);
    if (x.logical_shape().rank() == 2) {
        return ttnn::reshape(out[0], ttnn::Shape({x.logical_shape()[-2], 2 * n_activated_experts}));
    }
    return out[0];
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size,
    uint32_t experts_per_device) {
    return ttnn::prim::moe_routing_index(indices, global_expert_idx_table, num_experts, ring_size, experts_per_device);
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index_all_gather(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    const ttnn::Tensor& x,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    uint32_t ring_size,
    uint32_t experts_per_device,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel) {
    auto out = ttnn::prim::moe_routing_index_all_gather(
        indices,
        global_expert_idx_table,
        num_experts,
        ring_size,
        experts_per_device,
        x,
        dim,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel);
    return {out[0], out[1], out[2], out[3], out[4]};
}

ttnn::Tensor moe_routed_combine(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config) {
    return ttnn::prim::moe_routed_combine(
        expert_outputs,
        combine_row_index,
        weights,
        dtype.value_or(tt::tt_metal::DataType::BFLOAT16),
        memory_config.value_or(
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM}));
}

ttnn::Tensor moe_routed_combine_reduce_scatter(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    uint32_t num_batches,
    const std::optional<tt::tt_metal::DataType>& dtype,
    std::optional<uint32_t> chunks_per_sync,
    uint32_t num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel) {
    return ttnn::prim::moe_routed_combine_reduce_scatter(
        expert_outputs,
        combine_row_index,
        weights,
        dtype.value_or(tt::tt_metal::DataType::BFLOAT16),
        num_batches,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::per_core_routed_expert_ffn
