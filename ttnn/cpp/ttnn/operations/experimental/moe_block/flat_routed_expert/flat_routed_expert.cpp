// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert.hpp"

#include <algorithm>
#include <tt-logger/tt-logger.hpp>
#include <map>
#include <mutex>
#include <utility>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "device/flat_routed_expert_device_operation.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace host_detail {
using tt::tt_metal::CoreCoord;

// [cores x rows, 32] bf16 TILE, height-sharded `rows` a core over the cores' rectangles
tt::tt_metal::TensorSpec l1_sharded_spec(const std::vector<CoreCoord>& cores, uint32_t rows) {
    using namespace tt::tt_metal;
    const MemoryConfig mc(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(rect_ranges(cores), {rows, 32}, ShardOrientation::ROW_MAJOR));
    return TensorSpec(
        ttnn::Shape({static_cast<uint32_t>(cores.size()) * rows, 32}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc));
}

// The per-launch scratch specs (arena, relay words) of a plan, built once: rect_ranges + the sharded spec cost tens
// of us per call otherwise. Plans live in the never-freed plan cache, so their address is a stable key.
const std::pair<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>& scratch_specs(const FlatRoutedExpertPlan& plan) {
    static std::mutex mu;
    static std::map<const FlatRoutedExpertPlan*, std::pair<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(&plan);
    if (it == cache.end()) {
        it = cache
                 .emplace(
                     &plan,
                     std::make_pair(
                         l1_sharded_spec(plan.arena_cores(), plan.arena_tiles * 32),
                         l1_sharded_spec(plan.relay_cores, 32)))
                 .first;
    }
    return it->second;
}

// words a down coordinator's done-word shard holds: one a down core, 16 at least
uint32_t done_words_per_core(const FlatRoutedExpertPlan& plan) {
    return std::max<uint32_t>(16, (static_cast<uint32_t>(plan.down_cores.size()) + 15) / 16 * 16);
}
}  // namespace host_detail

FlatRoutedExpertConfig make_flat_routed_expert_config(
    uint32_t hidden,
    uint32_t intermediate,
    uint32_t experts_per_chip,
    uint32_t num_global_experts,
    uint32_t max_tokens_per_expert,
    bool weights_bf8,
    uint32_t pin,
    const FlatLayoutOptions& layout) {
    return FlatRoutedExpertConfig{
        .hidden = hidden,
        .intermediate = intermediate,
        .experts_per_chip = experts_per_chip,
        .num_global_experts = num_global_experts,
        .max_tokens = (max_tokens_per_expert + 31) / 32 * 32,
        .weights_bf8 = weights_bf8,
        .pin = pin,
        .layout = layout};
}

ttnn::Tensor create_flat_routed_expert_done_words(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertPlan& plan,
    tt::tt_metal::BufferType buffer_type) {
    using namespace tt::tt_metal;
    const uint32_t nw = host_detail::done_words_per_core(plan);
    const MemoryConfig mc(
        TensorMemoryLayout::HEIGHT_SHARDED,
        buffer_type,
        ShardSpec(rect_ranges(plan.coordinator_cores), {1, nw}, ShardOrientation::ROW_MAJOR));
    return ttnn::zeros(
        ttnn::Shape({static_cast<uint32_t>(plan.coordinator_cores.size()), nw}),
        DataType::UINT32,
        Layout::ROW_MAJOR,
        std::ref(mesh_device),
        mc);
}

ttnn::Tensor flat_routed_expert(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& global_expert_ids,
    const ttnn::Tensor& gate_up_weights,
    const ttnn::Tensor& down_weights,
    const ttnn::Tensor& done_words,
    uint32_t intermediate,
    uint32_t max_tokens_per_expert,
    uint32_t activation,
    uint32_t pin,
    const std::optional<ttnn::Tensor>& token_index,
    uint32_t x_pages_per_row,
    bool y_row_major,
    bool down_fp32,
    uint32_t math_fidelity,
    const FlatLayoutOptions& layout,
    const std::optional<ttnn::Tensor>& output) {
    using namespace tt::tt_metal;
    TT_FATAL(
        activation <= 3, "flat_routed_expert: activation {}: 0 SiLU, 1 SwiGLU-OAI, 2 SiTU, 3 clamped SiLU", activation);
    auto* device = dispatched_buffer.device();
    FlatRoutedExpertConfig cfg = make_flat_routed_expert_config(
        dispatched_buffer.logical_shape()[-1] * x_pages_per_row,
        intermediate,
        static_cast<uint32_t>(global_expert_ids.logical_volume()),
        expert_token_counts.logical_shape()[-1],
        max_tokens_per_expert,
        gate_up_weights.dtype() == DataType::BFLOAT8_B,
        pin,
        layout);
    cfg.activation = activation;
    cfg.y_row_major = y_row_major;
    cfg.down_fp32 = down_fp32;
    cfg.math_fidelity = math_fidelity;
    const auto plan = flat_routed_expert_plan(*device, cfg);
    // (the output: a caller's tensor, e.g. a persistent buffer another program reads at a fixed address; validated)
    const uint32_t y_rows =
        token_index ? token_index->logical_shape()[-1] : dispatched_buffer.logical_shape()[-2] / x_pages_per_row;
    const ttnn::Tensor y_output = output ? *output
                                         : ttnn::empty(
                                               ttnn::Shape({y_rows, cfg.hidden}),
                                               y_row_major ? DataType::BFLOAT16 : DataType::BFLOAT8_B,
                                               y_row_major ? Layout::ROW_MAJOR : Layout::TILE,
                                               device,
                                               MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    // per-launch scratch: the arena (every role's buffers) and the relays' freed words; freed right after the launch
    // (the device reads them in order), so they never pin L1 against the next op's circular buffers
    const auto& [arena_spec, words_spec] = host_detail::scratch_specs(*plan);
    ttnn::Tensor arena = create_device_tensor(arena_spec, device);
    ttnn::Tensor words = create_device_tensor(words_spec, device);
    auto y = ttnn::prim::moe_block_flat_routed_expert(
        cfg,
        FlatRoutedExpertInputs{
            .x = dispatched_buffer,
            .counts = expert_token_counts,
            .regions = expert_region_offsets,
            .global_expert_ids = global_expert_ids,
            .gate_up_weights = gate_up_weights,
            .down_weights = down_weights,
            .done_words = done_words,
            .arena = arena,
            .words = words,
            .output = y_output,
            .token_index = token_index});
    arena.deallocate(true);
    words.deallocate(true);
    return y;
}

ttnn::Tensor flat_routed_expert_streams(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& global_expert_ids,
    const ttnn::Tensor& gate_up_weights,
    const ttnn::Tensor& down_weights,
    const ttnn::Tensor& done_words,
    const ttnn::Tensor& global_expert_ids_b,
    const ttnn::Tensor& gate_up_weights_b,
    const ttnn::Tensor& down_weights_b,
    const ttnn::Tensor& done_words_b,
    uint32_t intermediate,
    uint32_t max_tokens_per_expert,
    uint32_t activation,
    uint32_t pin,
    bool y_row_major,
    uint32_t math_fidelity,
    const FlatLayoutOptions& layout,
    const FlatLayoutOptions& layout_b) {
    using namespace tt::tt_metal;
    auto* device = dispatched_buffer.device();
    FlatRoutedExpertConfig cfg = make_flat_routed_expert_config(
        dispatched_buffer.logical_shape()[-1],
        intermediate,
        static_cast<uint32_t>(global_expert_ids.logical_volume()),
        expert_token_counts.logical_shape()[-1],
        max_tokens_per_expert,
        gate_up_weights.dtype() == DataType::BFLOAT8_B,
        pin,
        layout);
    cfg.activation = activation;
    cfg.y_row_major = y_row_major;
    cfg.math_fidelity = math_fidelity;
    cfg.experts_b = static_cast<uint32_t>(global_expert_ids_b.logical_volume());
    cfg.layout_b = layout_b;
    FlatRoutedExpertConfig cfg_b = cfg;
    cfg_b.experts_per_chip = cfg.experts_b;
    cfg_b.layout = layout_b;
    cfg_b.experts_b = 0;
    const auto plan_a = flat_routed_expert_plan(*device, cfg);
    const auto plan_b = flat_routed_expert_plan(*device, cfg_b);
    // one arena over both streams' cores (disjoint rows), as deep as the deeper plan's
    auto cores = plan_a->arena_cores();
    const auto cores_b = plan_b->arena_cores();
    cores.insert(cores.end(), cores_b.begin(), cores_b.end());
    const uint32_t tiles = std::max(plan_a->arena_tiles, plan_b->arena_tiles);
    ttnn::Tensor arena = create_device_tensor(host_detail::l1_sharded_spec(cores, tiles * 32), device);
    ttnn::Tensor words = create_device_tensor(host_detail::scratch_specs(*plan_a).second, device);
    ttnn::Tensor words_b = create_device_tensor(host_detail::scratch_specs(*plan_b).second, device);
    const ttnn::Tensor y_output = ttnn::empty(
        ttnn::Shape({dispatched_buffer.logical_shape()[-2], cfg.hidden}),
        y_row_major ? DataType::BFLOAT16 : DataType::BFLOAT8_B,
        y_row_major ? Layout::ROW_MAJOR : Layout::TILE,
        device,
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    auto y = ttnn::prim::moe_block_flat_routed_expert(
        cfg,
        FlatRoutedExpertInputs{
            .x = dispatched_buffer,
            .counts = expert_token_counts,
            .regions = expert_region_offsets,
            .global_expert_ids = global_expert_ids,
            .gate_up_weights = gate_up_weights,
            .down_weights = down_weights,
            .done_words = done_words,
            .arena = arena,
            .words = words,
            .output = y_output,
            .token_index = std::nullopt,
            .global_expert_ids_b = global_expert_ids_b,
            .gate_up_weights_b = gate_up_weights_b,
            .down_weights_b = down_weights_b,
            .done_words_b = done_words_b,
            .words_b = words_b});
    arena.deallocate(true);
    words.deallocate(true);
    words_b.deallocate(true);
    return y;
}

FlatRoutedExpertResources ensure_flat_routed_expert_resources(
    MoEBlockResources& resources, const FlatRoutedExpertConfig& config) {
    auto& mesh_device = resources.mesh_device();
    FlatRoutedExpertResources r;
    r.plan = flat_routed_expert_plan(mesh_device, config);
    r.done_words = resources.persistent_words(
        "flat_routed_expert/done", rect_ranges(r.plan->coordinator_cores), host_detail::done_words_per_core(*r.plan));
    // (a relay's words: its snake's freed word)
    r.relay_words = resources.persistent_words(
        "flat_routed_expert/relay_words", rect_ranges(r.plan->relay_cores), kRelayWordsBytes / 4);
    return r;
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
