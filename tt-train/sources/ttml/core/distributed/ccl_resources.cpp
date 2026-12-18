// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ccl_resources.hpp"

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"

namespace ttml::core::distributed {

namespace {

const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores_for(
    std::map<uint32_t, std::vector<tt::tt_metal::GlobalSemaphore>>& sets, uint32_t cluster_axis, uint32_t count) {
    auto it = sets.find(cluster_axis);
    if (it == sets.end()) {
        auto& device = ttml::autograd::ctx().get_device();
        const auto grid = device.compute_with_storage_grid_size();
        const tt::tt_metal::CoreRangeSet cores(
            tt::tt_metal::CoreRange{tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{grid.x - 1U, grid.y - 1U}});
        std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
        semaphores.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            semaphores.push_back(tt::tt_metal::GlobalSemaphore(device, cores, /* initial_value */ 0));
        }
        it = sets.emplace(cluster_axis, std::move(semaphores)).first;
    }
    return it->second;
}

}  // namespace

CCLResources::CCLResources() {
    auto& device = ttml::autograd::ctx().get_device();

    auto compute_with_storage_grid_size = device.compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    auto core_range_set = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange{
        tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{num_cores_x - 1U, num_cores_y - 1U}});

    barrier_semaphores.reserve(kNumSemaphoresPairs);
    all_gather_semaphores.reserve(kNumSemaphoresPairs * kNumSemaphoresPerAllGather);
    reduce_scatter_semaphores.reserve(kNumSemaphoresPairs * kNumSemaphoresPerReduceScatterCall);
    for (uint32_t idx = 0; idx < kNumSemaphoresPairs; ++idx) {
        barrier_semaphores.push_back(tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
        for (uint32_t adx = 0; adx < kNumSemaphoresPerAllGather; ++adx) {
            all_gather_semaphores.push_back(
                tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
        }
        for (uint32_t rdx = 0; rdx < kNumSemaphoresPerReduceScatterCall; ++rdx) {
            reduce_scatter_semaphores.push_back(
                tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
        }
        for (uint32_t rdx = 0; rdx < kNumSemaphoresPerAllReduceBarrierCall; ++rdx) {
            all_reduce_barrier_semaphores.push_back(
                tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
        }
    }
}

tt::tt_metal::GlobalSemaphore CCLResources::get_barrier_semaphore() {
    auto barrier_semaphore = barrier_semaphores[barrier_semaphore_index];
    barrier_semaphore_index = (barrier_semaphore_index + 1U) % kNumSemaphoresPairs;
    return barrier_semaphore;
}

std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_all_gather_semaphore() {
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
    semaphores.reserve(kNumSemaphoresPerAllGather);
    std::copy(
        all_gather_semaphores.begin() + all_gather_semaphore_index,
        all_gather_semaphores.begin() + all_gather_semaphore_index + kNumSemaphoresPerAllGather,
        std::back_inserter(semaphores));
    all_gather_semaphore_index =
        (all_gather_semaphore_index + kNumSemaphoresPerAllGather) % (kNumSemaphoresPairs * kNumSemaphoresPerAllGather);
    return semaphores;
}
std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_reduce_scatter_semaphores() {
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
    semaphores.reserve(kNumSemaphoresPerReduceScatterCall);
    std::copy(
        reduce_scatter_semaphores.begin() + reduce_scatter_semaphore_index,
        reduce_scatter_semaphores.begin() + reduce_scatter_semaphore_index + kNumSemaphoresPerReduceScatterCall,
        std::back_inserter(semaphores));
    reduce_scatter_semaphore_index = (reduce_scatter_semaphore_index + kNumSemaphoresPerReduceScatterCall) %
                                     (kNumSemaphoresPairs * kNumSemaphoresPerReduceScatterCall);
    return semaphores;
}

std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_all_reduce_barrier_semaphores() {
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
    semaphores.reserve(kNumSemaphoresPerAllReduceBarrierCall);
    std::copy(
        all_reduce_barrier_semaphores.begin() + all_reduce_barrier_semaphore_index,
        all_reduce_barrier_semaphores.begin() + all_reduce_barrier_semaphore_index +
            kNumSemaphoresPerAllReduceBarrierCall,
        std::back_inserter(semaphores));
    all_reduce_barrier_semaphore_index = (all_reduce_barrier_semaphore_index + kNumSemaphoresPerAllReduceBarrierCall) %
                                         (kNumSemaphoresPairs * kNumSemaphoresPerAllReduceBarrierCall);
    return semaphores;
}

const std::vector<tt::tt_metal::GlobalSemaphore>& CCLResources::get_all_gather_matmul_semaphores(
    uint32_t cluster_axis) {
    const uint32_t ring_size = ttml::autograd::ctx().get_device().shape()[cluster_axis];
    return semaphores_for(all_gather_matmul_semaphores, cluster_axis, ring_size);
}

// The buffer of `shape` for the next fused matmul on cluster_axis. A neighbour on the ring can be one call ahead and
// writes into the buffer from the start of its call, so two consecutive calls on an axis must not share a buffer.
// Calls of different shapes never do. A shape asked for twice in a row gets a second buffer, allocated then.
ttnn::Tensor CCLResources::next_fused_matmul_buffer(const ttnn::Shape& shape, uint32_t cluster_axis) {
    std::vector<uint32_t> dims(shape.cbegin(), shape.cend());
    auto& buffers = fused_matmul_buffers[{cluster_axis, dims}];
    auto& previous = last_fused_matmul_buffer[cluster_axis];
    const uint32_t index = previous.shape == dims ? 1U - previous.index : 0U;
    while (buffers.size() <= index) {
        // Not filled: the ops read only what a call has written, and a neighbour may already be writing into it.
        buffers.push_back(core::empty(shape, &ttml::autograd::ctx().get_device(), ttnn::DRAM_MEMORY_CONFIG));
    }
    previous = LastBuffer{std::move(dims), index};
    return buffers[index];
}

ttnn::Tensor CCLResources::get_all_gather_matmul_buffer(const ttnn::Shape& gathered_shape, uint32_t cluster_axis) {
    return next_fused_matmul_buffer(gathered_shape, cluster_axis);
}

std::shared_ptr<const ttnn::Tensor> CCLResources::lend_all_gather_rows_buffer(
    const ttnn::Shape& gathered_shape, uint32_t cluster_axis) {
    const std::pair<uint32_t, std::vector<uint32_t>> key{
        cluster_axis, std::vector<uint32_t>(gathered_shape.cbegin(), gathered_shape.cend())};
    const uint64_t call = ++all_gather_rows_buffers->calls[cluster_axis];
    // A buffer nobody took for kStaleReturnedCalls calls on its axis belongs to a shape that is no longer in use
    // (another batch or sequence length): it is freed, so the pool does not keep a set for every shape it has seen.
    for (auto& [other, buffers] : all_gather_rows_buffers->returned) {
        while (other.first == cluster_axis && !buffers.empty() && buffers.front().call + kStaleReturnedCalls <= call) {
            buffers.pop_front();
        }
    }
    auto& returned = all_gather_rows_buffers->returned[key];
    ttnn::Tensor buffer;
    // A neighbour writes into a call's buffer from the start of that call and can be one call ahead of a device that
    // is still reading the buffer it had before. So a buffer that came back during the previous call has to wait.
    if (!returned.empty() && returned.front().call + 2U <= call) {
        buffer = std::move(returned.front().buffer);
        returned.pop_front();
    } else {
        // Not filled: the op reads only what a call has written, and a neighbour may already be writing into it.
        buffer = core::empty(gathered_shape, &ttml::autograd::ctx().get_device(), ttnn::DRAM_MEMORY_CONFIG);
    }
    const std::weak_ptr<LentBuffers> pool = all_gather_rows_buffers;
    return std::shared_ptr<const ttnn::Tensor>(
        new ttnn::Tensor(std::move(buffer)), [pool, key](const ttnn::Tensor* lent) {
            if (const auto alive = pool.lock()) {
                alive->returned[key].push_back({*lent, alive->calls[key.first]});
            }
            delete lent;
        });
}

const std::vector<tt::tt_metal::GlobalSemaphore>& CCLResources::get_matmul_reduce_scatter_semaphores(
    uint32_t cluster_axis) {
    return semaphores_for(matmul_reduce_scatter_semaphores, cluster_axis, /* one per ring direction */ 2U);
}

ttnn::Tensor CCLResources::get_matmul_reduce_scatter_buffer(const ttnn::Shape& product_shape, uint32_t cluster_axis) {
    return next_fused_matmul_buffer(product_shape, cluster_axis);
}

}  // namespace ttml::core::distributed
