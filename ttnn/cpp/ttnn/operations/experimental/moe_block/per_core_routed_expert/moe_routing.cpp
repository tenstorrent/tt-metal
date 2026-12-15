// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_routing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "device/kernels/moe_router_split.hpp"
#include "device/moe_routing_device_operation.hpp"
#include "device/moe_router_scores_all_gather_device_operation.hpp"
#include "device/moe_routing_index_all_gather_device_operation.hpp"
#include "device/moe_routed_combine_reduce_scatter_device_operation.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/reduction/topk/topk.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

ttnn::Tensor moe_pack_rows(const ttnn::Tensor& x, uint32_t first_heads) {
    return ttnn::prim::moe_pack_rows(x, first_heads, first_heads > 0).front();
}

std::tuple<ttnn::Tensor, ttnn::Tensor> moe_pack_rows_split(
    const ttnn::Tensor& x, uint32_t split_heads, uint32_t column_heads) {
    TT_FATAL(split_heads > 0, "moe_pack_rows_split: split_heads must be > 0 (use moe_pack_rows)");
    auto out = ttnn::prim::moe_pack_rows(x, split_heads, false, column_heads);
    return {out[0], out[1]};
}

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

// Default (MOE_ROUTER_FUSED_TOPK unset or 1): packed routing with sigmoid scores from one program (scores, top-k and
// weights; the scores stay in L1) where the shape allows it (router_topk_fused_supported); MOE_ROUTER_FUSED_TOPK=0
// keeps the separate top-k and weights ops. Read per call, the choice is an op attribute.
bool fused_topk_requested() {
    const char* v = std::getenv("MOE_ROUTER_FUSED_TOPK");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// The router: scores, ttnn.topk of the biased scores (top k + 1; the weights op puts ties in expert order and
// selects a row with a tie across the cut again), then the weights of the selected experts: [weights, indices] or,
// packed, [routing].
// scores_fn(x3, bias3, apply_sigmoid, top_k, route_scale) -> (scores, biased scores) [H, T, E], or with top_k > 0
// (the fused top-k) (routing, routing)
template <typename ScoresFn>
std::vector<ttnn::Tensor> route(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale,
    const std::string& score_func,
    bool packed,
    ScoresFn&& scores_fn,
    bool require_fused = false) {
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
    const bool sigmoid = score_func == "sigmoid";
    const bool fused_ok =
        packed && router_topk_fused_supported(
                      x3, gate, n_activated_experts, sigmoid, x3.device()->compute_with_storage_grid_size());
    TT_FATAL(
        !require_fused || fused_ok,
        "moe_router: gather_routing / pack_rest_from need the fused top-k, which this shape cannot run");
    if (fused_ok && (require_fused || fused_topk_requested())) {
        return {std::get<0>(scores_fn(x3, bias3, sigmoid, n_activated_experts, route_scale))};
    }
    auto [scores, biased] = scores_fn(x3, bias3, sigmoid, 0u, 1.0f);
    // top_k + 1 (not stable): the weights op restores the tie rule (a tie across the cut shows as equal k-th and
    // (k + 1)-th values)
    auto top = ttnn::topk(biased, n_activated_experts + 1, -1, /*largest=*/true, /*sorted=*/true);
    auto out = ttnn::prim::moe_router_topk(
        scores, top[1], top[0], biased, n_activated_experts, tokens, route_scale, score_func == "softmax", packed);
    biased.deallocate();
    top[0].deallocate();
    scores.deallocate();
    top[1].deallocate();
    return out;
}

std::vector<ttnn::Tensor> route(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale,
    const std::string& score_func,
    bool packed) {
    return route(
        x,
        gate,
        bias,
        n_activated_experts,
        route_scale,
        score_func,
        packed,
        [&](const ttnn::Tensor& x3, const ttnn::Tensor& bias3, bool apply_sigmoid, uint32_t top_k, float scale) {
            return ttnn::prim::moe_router_scores(x3, gate, bias3, apply_sigmoid, top_k, scale);
        });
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
        return ttnn::reshape(out[0], ttnn::Shape({x.logical_shape()[-2], 3 * n_activated_experts}));
    }
    return out[0];
}

std::vector<ttnn::Tensor> moe_router_packed_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    const ttnn::Tensor& rows,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    float route_scale,
    const std::string& score_func,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    bool gather_routing,
    uint32_t pack_rest_from,
    bool index_ranks) {
    std::optional<ttnn::Tensor> gathered, routing_all, counts_all, rest;
    TT_FATAL(!index_ranks || gather_routing, "moe_router_packed_all_gather: index_ranks needs gather_routing");
    const bool fused_only = gather_routing || pack_rest_from > 0;
    auto out = route(
        x,
        gate,
        bias,
        n_activated_experts,
        route_scale,
        score_func,
        true,
        [&](const ttnn::Tensor& x3, const ttnn::Tensor& bias3, bool apply_sigmoid, uint32_t top_k, float scale) {
            auto r = ttnn::prim::moe_router_scores_all_gather(
                x3,
                gate,
                bias3,
                apply_sigmoid,
                rows,
                dim,
                cluster_axis,
                multi_device_global_semaphore,
                barrier_semaphore,
                num_links,
                topology,
                chunks_per_sync,
                num_workers_per_link,
                num_buffers_per_channel,
                top_k,
                scale,
                gather_routing && top_k > 0,
                top_k > 0 ? pack_rest_from : 0u,
                index_ranks && top_k > 0);
            gathered = r[2];
            size_t next = 3;
            if (gather_routing && top_k > 0) {
                routing_all = r[next++];
                if (index_ranks) {
                    counts_all = r[next++];
                }
            }
            if (pack_rest_from > 0 && top_k > 0) {
                rest = r[next++];
            }
            return std::tuple<ttnn::Tensor, ttnn::Tensor>{r[0], r[1]};
        },
        fused_only);
    ttnn::Tensor routing = x.logical_shape().rank() == 2
                               ? ttnn::reshape(out[0], ttnn::Shape({x.logical_shape()[-2], 3 * n_activated_experts}))
                               : out[0];
    std::vector<ttnn::Tensor> result{routing, *gathered};
    if (gather_routing) {
        result.push_back(*routing_all);
    }
    if (index_ranks) {
        result.push_back(*counts_all);
    }
    if (pack_rest_from > 0) {
        result.push_back(*rest);
    }
    return result;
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
    std::optional<uint32_t> num_buffers_per_channel,
    const std::optional<ttnn::Tensor>& counts_all,
    const std::optional<ttnn::Tensor>& combine_pairs) {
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
        num_buffers_per_channel,
        counts_all,
        combine_pairs);
    return {out[0], out[1], out[2], out[3], out[4]};
}

ttnn::Tensor moe_combine_pairs_buffer(const ttnn::Tensor& indices) {
    const auto spec = combine_pairs_spec(indices);
    return ttnn::empty(
        spec.logical_shape(),
        spec.data_type(),
        spec.layout(),
        indices.device(),
        spec.memory_config());
}

ttnn::Tensor moe_routed_combine(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& combine_pairs) {
    return ttnn::prim::moe_routed_combine(
        expert_outputs,
        combine_row_index,
        weights,
        dtype.value_or(tt::tt_metal::DataType::BFLOAT16),
        memory_config.value_or(
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM}),
        combine_pairs);
}

ttnn::Tensor moe_routed_combine_reduce_scatter(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    uint32_t num_batches,
    const std::optional<tt::tt_metal::DataType>& dtype,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    const std::optional<ttnn::Tensor>& combine_pairs) {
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
        num_buffers_per_channel,
        std::nullopt,
        combine_pairs);
}

ttnn::Tensor moe_experts_combine_reduce_scatter(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    uint32_t max_dispatched_tokens_per_expert,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<ttnn::Tensor>& x_row_index,
    const std::optional<ttnn::Tensor>& dispatched_buffer_tail,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    uint32_t num_batches,
    const std::optional<tt::tt_metal::DataType>& dtype,
    std::optional<uint32_t> num_workers_per_link,
    uint32_t expert_rows,
    uint32_t expert_wait,
    const std::optional<ttnn::Tensor>& combine_pairs) {
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    if (compute_kernel_config.has_value()) {
        TT_FATAL(
            compute_kernel_config->fp32_dest_acc_en,
            "moe_experts_combine_reduce_scatter: the experts accumulate in an fp32 dest: fp32_dest_acc_en must be True");
        math_fidelity = compute_kernel_config->math_fidelity;
    }
    const uint32_t d = down_proj.logical_shape()[-1];
    const uint32_t out_rows =
        x_row_index.has_value()
            ? x_row_index->logical_shape()[-1]
            : static_cast<uint32_t>(
                  (dispatched_buffer.logical_shape().volume() +
                   (dispatched_buffer_tail.has_value() ? dispatched_buffer_tail->logical_shape().volume() : 0)) /
                  d);
    const ttnn::Tensor y = ttnn::empty(
        ttnn::Shape({out_rows, d}),
        tt::tt_metal::DataType::BFLOAT16,
        tt::tt_metal::Layout::ROW_MAJOR,
        dispatched_buffer.device(),
        tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    const auto grid = dispatched_buffer.device()->compute_with_storage_grid_size();
    ExpertsBeside experts{
        .params =
            {.max_rows_per_expert = max_dispatched_tokens_per_expert,
             .activation = activation,
             .x_indexed = x_row_index.has_value(),
             .math_fidelity = math_fidelity,
             .hidden_offset = 0,
             .hidden_size = static_cast<uint32_t>(down_proj.logical_shape()[-2])},
        .inputs =
            {.x = dispatched_buffer,
             .gate_proj = gate_proj,
             .up_proj = up_proj,
             .down_proj = down_proj,
             .counts = expert_token_counts,
             .global_expert_idx_table = global_expert_idx_table,
             .expert_region_offsets = expert_region_offsets,
             .output = y,
             .x_row_index = x_row_index,
             .x_tail = dispatched_buffer_tail},
        .expert_rows = expert_rows != 0 ? expert_rows : static_cast<uint32_t>(grid.y) - 2,
        .expert_wait = expert_wait};
    return ttnn::prim::moe_routed_combine_reduce_scatter(
        {y},
        combine_row_index,
        weights,
        dtype.value_or(tt::tt_metal::DataType::BFLOAT16),
        num_batches,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        std::nullopt,
        num_workers_per_link.value_or(2),
        std::nullopt,
        experts,
        combine_pairs);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
