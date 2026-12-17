// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ccl_resources.hpp"

#include "autograd/auto_context.hpp"

namespace ttml::core::distributed {

namespace {

tt::tt_metal::CoreRangeSet all_compute_cores(const ttnn::distributed::MeshDevice& device) {
    const auto grid = device.compute_with_storage_grid_size();
    return tt::tt_metal::CoreRangeSet(
        tt::tt_metal::CoreRange{tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{grid.x - 1U, grid.y - 1U}});
}

const std::vector<tt::tt_metal::GlobalSemaphore>& ensure_semaphores(
    std::vector<tt::tt_metal::GlobalSemaphore>& semaphores, uint32_t count) {
    if (semaphores.empty()) {
        auto& device = ttml::autograd::ctx().get_device();
        const auto cores = all_compute_cores(device);
        semaphores.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            semaphores.push_back(tt::tt_metal::GlobalSemaphore(device, cores, /* initial_value */ 0));
        }
    }
    return semaphores;
}

const tt::tt_metal::GlobalSemaphore& ensure_semaphore(std::optional<tt::tt_metal::GlobalSemaphore>& semaphore) {
    if (!semaphore.has_value()) {
        auto& device = ttml::autograd::ctx().get_device();
        semaphore.emplace(device, all_compute_cores(device), /* initial_value */ 0);
    }
    return *semaphore;
}

}  // namespace

CCLResources::CCLResources() {
    auto& device = ttml::autograd::ctx().get_device();
    auto core_range_set = all_compute_cores(device);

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
    return ensure_semaphores(all_gather_matmul_semaphores, ring_size);
}

const tt::tt_metal::GlobalSemaphore& CCLResources::get_all_gather_matmul_barrier_semaphore() {
    return ensure_semaphore(all_gather_matmul_barrier_semaphore);
}

const std::vector<tt::tt_metal::GlobalSemaphore>& CCLResources::get_matmul_reduce_scatter_semaphores() {
    return ensure_semaphores(matmul_reduce_scatter_semaphores, /* one per ring direction */ 2U);
}

const tt::tt_metal::GlobalSemaphore& CCLResources::get_matmul_reduce_scatter_barrier_semaphore() {
    return ensure_semaphore(matmul_reduce_scatter_barrier_semaphore);
}

}  // namespace ttml::core::distributed
