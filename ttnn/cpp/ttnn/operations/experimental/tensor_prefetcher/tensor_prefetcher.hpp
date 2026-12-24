// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental {

// One tensor to prefetch: (tensor, block_count), (tensor, block_count, rotation) or
// (tensor, block_count, rotation, selector). block_count is the number of K-blocks to divide the
// tensor's K dimension into. rotation (receiver-contiguous layout only; empty == batched) is the
// per-receiver streaming ring-rotation table, indexed by global ring position: it delivers that
// tensor's K-blocks in host-specified ring-rotated FIFO order for a matching stream_in1 matmul. See
// TensorPrefetcherInput for the rotation contract. selector is the mask of a grouped weight's
// TensorPrefetcherGroupSelector: only the groups whose mask entry is non-zero are streamed. A fifth
// element picks the selector's mode: IndexList makes selector the list of group ids to stream, in order.
using TensorPrefetcherQueueTensor = std::variant<
    std::pair<ttnn::Tensor, uint32_t>,
    std::tuple<ttnn::Tensor, uint32_t, std::vector<uint32_t>>,
    std::tuple<ttnn::Tensor, uint32_t, std::vector<uint32_t>, ttnn::Tensor>,
    std::tuple<
        ttnn::Tensor,
        uint32_t,
        std::vector<uint32_t>,
        ttnn::Tensor,
        tt::tt_metal::experimental::TensorPrefetcherGroupSelectorMode>>;

// Thin ttnn-side wrappers around the queueable
// tt::tt_metal::experimental::Start/Queue/Stop TensorPrefetcher API.
//
// Lifecycle:
//   1. start_tensor_prefetcher(device)
//      - Builds the long-running DRISC kernel on every DRAM sender core and
//        spawns the host worker thread. Returns immediately. Receiver count
//        is per pipe (read from each pipe's sender config page on every
//        request), so a single prefetcher can serve pipe sets with different
//        receiver counts.
//   2. queue_tensor_prefetcher_request(device, tensors, prefetcher_pipes=pipes,
//                                      device_subset=None, capture_into_trace=False)
//      - Push one request. `tensors` is the full, flattened list of weights (at
//        least one), streamed in list order; each item is (weight, block_count)
//        or (weight, block_count, rotation) (see TensorPrefetcherQueueTensor).
//        block_count is the number of K-blocks to divide that tensor's K
//        dimension into. Pass distinct tensors for distinct layers, or repeat a
//        tensor to replay it. device_subset defaults to the full mesh. Set
//        capture_into_trace=True to let the request be captured into a trace being
//        recorded on the current command queue; by default it is always sent
//        immediately and never captured.
//   3. stop_tensor_prefetcher(device)
//      - Sends the stop sentinel, joins the worker, waits for the kernels
//        to exit. Caller must call this before destroying the device.
// Returns true if the Tensor prefetcher is supported on `mesh_device`
// (programmable DRAM cores are available). Use this to skip rather than fail
// when start_tensor_prefetcher would otherwise raise.
bool is_tensor_prefetcher_supported(tt::tt_metal::distributed::MeshDevice* mesh_device);

void start_tensor_prefetcher(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<uint32_t> free_sender_mpfe_weight = std::nullopt,
    std::optional<uint32_t> noc1_sender_mpfe_weight = std::nullopt,
    std::optional<uint32_t> ordinary_mpfe_weight = std::nullopt,
    std::optional<bool> dynamic_mpfe_weighting = std::nullopt);

// `capture_into_trace` selects whether this request may be captured into a trace: when true
// and the calling thread's current command queue is mid trace-capture, the request is captured
// and re-sent on every execute_trace of that trace; when false the request is always sent
// immediately. See the metal-level QueueTensorPrefetcherRequest for the preconditions on the pipes
// and tensors.
//
// `prefetcher_pipes` is one PrefetcherPipe per DRAM sender core, from one
// create_prefetcher_pipes_for_tensor_prefetcher call. Each pipe already knows the bank-local slabs
// its sender owns, so the call's pipes are accepted in any order; a subset, or pipes from two
// different calls, are not. Keep the pipes alive for as long as any program has bound them or the
// prefetcher may still deliver into them -- dropping the last owner of one frees its ring and config
// pages.
void queue_tensor_prefetcher_request(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const std::vector<TensorPrefetcherQueueTensor>& tensors,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    const std::optional<tt::tt_metal::distributed::MeshCoordinateRangeSet>& device_subset = std::nullopt,
    bool capture_into_trace = false);

// Create the PrefetcherPipes whose senders are programmable DRAM cores, as the delivery target of
// the Tensor prefetcher. One pipe per DRAM sender core, bank-major -- the order every layer that
// walks them must agree on.
// ttnn shares each pipe between Python and the operation attributes that name it, so it hands them
// out as shared_ptrs.
std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>> create_prefetcher_pipes_for_tensor_prefetcher(
    tt::tt_metal::experimental::PrefetcherPipeSpace& space,
    const std::vector<std::pair<uint32_t, tt::tt_metal::CoreRangeSet>>& bank_to_receivers,
    bool support_multi_receiver_shards = false);

// Fence the prefetcher against a command queue: every prefetch request queued after this
// call waits until all work previously enqueued on that queue has completed on device before
// the prefetcher reads DRAM. Call after the data writes and before the dependent
// queue_tensor_prefetcher_request. `cq_id` defaults to the calling thread's current queue.
void wait_for_cq_on_tensor_prefetcher(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    std::optional<uint8_t> cq_id = std::nullopt,
    const std::optional<tt::tt_metal::distributed::MeshCoordinateRangeSet>& device_subset = std::nullopt);

// L1 address of op signal `signal_id` (0 <= signal_id < kTensorPrefetcherNumSignals), the same on every
// device: a device kernel raises the signal by passing it to experimental::tensor_prefetcher_signal.
// signal_tensor_prefetcher is an op that does only that.
uint32_t get_tensor_prefetcher_signal_address(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t signal_id);

// Queue a wait on op signal `signal_id`: every prefetch request queued after it waits until each device has
// received the signal that pairs with it (waits and signals on one id pair up in order). With
// `capture_into_trace` the wait follows the same capture rule as queue_tensor_prefetcher_request, and each
// replay waits for one further signal. A NO_DISPATCH graph capture queues nothing, since no op it runs
// raises a signal.
void queue_tensor_prefetcher_wait_for_signal(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t signal_id, bool capture_into_trace = false);

// Raise op signal `signal_id` on every device of the mesh, once, from a single worker core. It runs on the
// current command queue after the work already enqueued there, so whatever that work wrote is in place
// before the prefetcher passes the wait this signal releases. Traceable: a captured signal is raised on
// every replay. `core` is the logical worker core that issues the increments.
void signal_tensor_prefetcher(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    uint32_t signal_id,
    const tt::tt_metal::CoreCoord& core = tt::tt_metal::CoreCoord{0, 0});

void stop_tensor_prefetcher(tt::tt_metal::distributed::MeshDevice* mesh_device);

}  // namespace ttnn::operations::experimental
