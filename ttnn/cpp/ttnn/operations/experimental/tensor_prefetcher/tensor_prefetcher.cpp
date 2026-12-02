// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor_prefetcher.hpp"

#include "device/signal_tensor_prefetcher_device_operation.hpp"

#include "ttnn/core.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/prefetcher_pipe.hpp"
#include <tt_stl/assert.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace ttnn::operations::experimental {

namespace metal_exp = tt::tt_metal::experimental;

bool is_tensor_prefetcher_supported(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    return tt::tt_metal::experimental::IsTensorPrefetcherSupported(*mesh_device);
}

void start_tensor_prefetcher(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<uint32_t> free_sender_mpfe_weight,
    std::optional<uint32_t> noc1_sender_mpfe_weight,
    std::optional<uint32_t> ordinary_mpfe_weight,
    std::optional<bool> dynamic_mpfe_weighting) {
    tt::tt_metal::experimental::TensorPrefetcherConfig config;
    if (free_sender_mpfe_weight.has_value() || noc1_sender_mpfe_weight.has_value() ||
        ordinary_mpfe_weight.has_value() || dynamic_mpfe_weighting.has_value()) {
        tt::tt_metal::experimental::BlackholeTensorPrefetcherConfig blackhole_config;
        blackhole_config.free_sender_mpfe_weight =
            free_sender_mpfe_weight.value_or(blackhole_config.free_sender_mpfe_weight);
        blackhole_config.noc1_sender_mpfe_weight =
            noc1_sender_mpfe_weight.value_or(blackhole_config.noc1_sender_mpfe_weight);
        blackhole_config.ordinary_mpfe_weight = ordinary_mpfe_weight.value_or(blackhole_config.ordinary_mpfe_weight);
        blackhole_config.dynamic_mpfe_weighting =
            dynamic_mpfe_weighting.value_or(blackhole_config.dynamic_mpfe_weighting);
        config.blackhole = blackhole_config;
    }
    tt::tt_metal::experimental::StartTensorPrefetcher(*mesh_device, config);
}

void queue_tensor_prefetcher_request(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const std::vector<TensorPrefetcherQueueTensor>& tensors,
    const std::vector<std::shared_ptr<metal_exp::PrefetcherPipe>>& prefetcher_pipes,
    const std::optional<tt::tt_metal::distributed::MeshCoordinateRangeSet>& device_subset,
    bool capture_into_trace) {
    ttnn::device_operation::detail::throw_if_recording_command_list("queue_tensor_prefetcher_request");
    TT_FATAL(!prefetcher_pipes.empty(), "queue_tensor_prefetcher_request needs at least one PrefetcherPipe");

    std::vector<tt::tt_metal::experimental::TensorPrefetcherInput> inputs;
    inputs.reserve(tensors.size());
    for (const auto& item : tensors) {
        // (tensor, block_count) defaults to batched (empty rotation); (tensor, block_count,
        // rotation) supplies the per-receiver streaming rotation table for that tensor, a fourth
        // element the selector picking which of a grouped weight's groups to stream, and a fifth its
        // mode (a non-zero mask by default, or a list of group ids).
        if (const auto* pair = std::get_if<std::pair<ttnn::Tensor, uint32_t>>(&item)) {
            inputs.push_back({pair->first.mesh_tensor(), pair->second, /*rotation=*/{}});
        } else if (const auto* triple = std::get_if<std::tuple<ttnn::Tensor, uint32_t, std::vector<uint32_t>>>(&item)) {
            const auto& [tensor, block_count, rotation] = *triple;
            inputs.push_back({tensor.mesh_tensor(), block_count, rotation});
        } else if (
            const auto* quad =
                std::get_if<std::tuple<ttnn::Tensor, uint32_t, std::vector<uint32_t>, ttnn::Tensor>>(&item)) {
            const auto& [tensor, block_count, rotation, selector] = *quad;
            inputs.push_back(
                {tensor.mesh_tensor(),
                 block_count,
                 rotation,
                 tt::tt_metal::experimental::TensorPrefetcherGroupSelector{selector.mesh_tensor()}});
        } else {
            const auto& [tensor, block_count, rotation, selector, mode] = std::get<std::tuple<
                ttnn::Tensor,
                uint32_t,
                std::vector<uint32_t>,
                ttnn::Tensor,
                tt::tt_metal::experimental::TensorPrefetcherGroupSelectorMode>>(item);
            inputs.push_back(
                {tensor.mesh_tensor(),
                 block_count,
                 rotation,
                 tt::tt_metal::experimental::TensorPrefetcherGroupSelector{selector.mesh_tensor(), mode}});
        }
    }
    // There is no cq_id parameter to consult: a `cq_id`/`queue_id` keyword is consumed by
    // ttnn's operation wrapper before this function runs, and applied by making that queue
    // the thread's current one (ttnn::core::current_mesh_command_queue resolves it). So the
    // knob left here is whether to consider a queue at all — with capture_into_trace false we
    // hand metal no queue, and the request is sent immediately even mid trace-capture.
    auto* trace_cq = capture_into_trace ? &ttnn::core::current_mesh_command_queue(*mesh_device) : nullptr;
    tt::tt_metal::experimental::QueueTensorPrefetcherRequest(
        *mesh_device, ttnn::prefetcher_pipe_refs(prefetcher_pipes), device_subset, inputs, trace_cq);
}

std::vector<std::shared_ptr<metal_exp::PrefetcherPipe>> create_prefetcher_pipes_for_tensor_prefetcher(
    metal_exp::PrefetcherPipeSpace& space,
    const std::vector<std::pair<uint32_t, tt::tt_metal::CoreRangeSet>>& bank_to_receivers,
    bool support_multi_receiver_shards) {
    std::vector<metal_exp::PrefetcherPipe> pipes =
        metal_exp::CreatePrefetcherPipesForTensorPrefetcher(space, bank_to_receivers, support_multi_receiver_shards);
    std::vector<std::shared_ptr<metal_exp::PrefetcherPipe>> shared;
    shared.reserve(pipes.size());
    for (auto& pipe : pipes) {
        shared.push_back(std::make_shared<metal_exp::PrefetcherPipe>(std::move(pipe)));
    }
    return shared;
}

void wait_for_cq_on_tensor_prefetcher(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<uint8_t> cq_id,
    const std::optional<tt::tt_metal::distributed::MeshCoordinateRangeSet>& device_subset) {
    // cq_id must stay optional, not `uint8_t = 0`: only the positional form reaches here as a
    // value, since a keyword cq_id= is consumed by the wrapper and applied by making that
    // queue current. Resolving nullopt to the thread's current queue is what makes the two
    // forms agree; defaulting to 0 would silently fence queue 0 for the keyword form.
    const std::optional<QueueId> queue_id = cq_id.has_value() ? std::optional<QueueId>(QueueId(*cq_id)) : std::nullopt;
    tt::tt_metal::experimental::WaitForCqOnTensorPrefetcher(
        ttnn::core::current_mesh_command_queue(*mesh_device, queue_id), device_subset);
}

uint32_t get_tensor_prefetcher_signal_address(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t signal_id) {
    return tt::tt_metal::experimental::GetTensorPrefetcherSignalAddress(*mesh_device, signal_id);
}

void queue_tensor_prefetcher_wait_for_signal(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t signal_id, bool capture_into_trace) {
    ttnn::device_operation::detail::throw_if_recording_command_list("queue_tensor_prefetcher_wait_for_signal");
    // A NO_DISPATCH graph capture launches no program, so no op raises the signal that would release
    // the wait, and every later wait and request would sit behind it.
    if (ttnn::device_operation::detail::graph_capture_blocks_dispatch()) {
        return;
    }
    // Same queue rule as queue_tensor_prefetcher_request: a cq_id keyword has already been made the
    // thread's current queue, so the only choice left is whether to offer it for capture.
    auto* trace_cq = capture_into_trace ? &ttnn::core::current_mesh_command_queue(*mesh_device) : nullptr;
    tt::tt_metal::experimental::QueueTensorPrefetcherWaitForSignal(*mesh_device, signal_id, trace_cq);
}

void signal_tensor_prefetcher(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t signal_id, const tt::tt_metal::CoreCoord& core) {
    ttnn::prim::signal_tensor_prefetcher(
        mesh_device, tt::tt_metal::experimental::GetTensorPrefetcherSignalAddress(*mesh_device, signal_id), core);
}

void stop_tensor_prefetcher(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    tt::tt_metal::experimental::StopTensorPrefetcher(*mesh_device);
}

}  // namespace ttnn::operations::experimental
