// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ccl_resources.hpp"

#include "autograd/auto_context.hpp"

namespace ttml::core::distributed {

namespace {
uint32_t pool_key(std::optional<uint32_t> cluster_axis) {
    return cluster_axis.has_value() ? *cluster_axis + 1U : 0U;
}
}  // namespace

CCLResources::CCLResources() {
    auto& device = ttml::autograd::ctx().get_device();

    auto compute_with_storage_grid_size = device.compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    auto core_range_set = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange{
        tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{num_cores_x - 1U, num_cores_y - 1U}});

    // One set of pools for axis-less collectives and one per mesh axis, all allocated up front.
    const uint32_t num_axes = static_cast<uint32_t>(device.shape().dims());
    for (uint32_t key = 0; key <= num_axes; ++key) {
        Pools& p = m_pools[key];
        p.barrier_semaphores.reserve(kNumSemaphoresPairs);
        p.all_gather_semaphores.reserve(kNumSemaphoresPairs * kNumSemaphoresPerAllGather);
        p.reduce_scatter_semaphores.reserve(kNumSemaphoresPairs * kNumSemaphoresPerReduceScatterCall);
        p.all_reduce_barrier_semaphores.reserve(kNumSemaphoresPairs * kNumSemaphoresPerAllReduceBarrierCall);
        for (uint32_t idx = 0; idx < kNumSemaphoresPairs; ++idx) {
            p.barrier_semaphores.push_back(
                tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
            for (uint32_t adx = 0; adx < kNumSemaphoresPerAllGather; ++adx) {
                p.all_gather_semaphores.push_back(
                    tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
            }
            for (uint32_t rdx = 0; rdx < kNumSemaphoresPerReduceScatterCall; ++rdx) {
                p.reduce_scatter_semaphores.push_back(
                    tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
            }
            for (uint32_t rdx = 0; rdx < kNumSemaphoresPerAllReduceBarrierCall; ++rdx) {
                p.all_reduce_barrier_semaphores.push_back(
                    tt::tt_metal::GlobalSemaphore(device, core_range_set, /* initial_value */ 0));
            }
        }
    }
}

CCLResources::Pools& CCLResources::pools(std::optional<uint32_t> cluster_axis) {
    auto it = m_pools.find(pool_key(cluster_axis));
    if (it == m_pools.end()) {
        throw std::out_of_range(fmt::format("CCLResources: no semaphore pools for cluster axis {}", *cluster_axis));
    }
    return it->second;
}

tt::tt_metal::GlobalSemaphore CCLResources::get_barrier_semaphore(std::optional<uint32_t> cluster_axis) {
    Pools& p = pools(cluster_axis);
    auto barrier_semaphore = p.barrier_semaphores[p.barrier_semaphore_index];
    p.barrier_semaphore_index = (p.barrier_semaphore_index + 1U) % kNumSemaphoresPairs;
    return barrier_semaphore;
}

std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_all_gather_semaphore(
    std::optional<uint32_t> cluster_axis) {
    Pools& p = pools(cluster_axis);
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
    semaphores.reserve(kNumSemaphoresPerAllGather);
    std::copy(
        p.all_gather_semaphores.begin() + p.all_gather_semaphore_index,
        p.all_gather_semaphores.begin() + p.all_gather_semaphore_index + kNumSemaphoresPerAllGather,
        std::back_inserter(semaphores));
    p.all_gather_semaphore_index = (p.all_gather_semaphore_index + kNumSemaphoresPerAllGather) %
                                   (kNumSemaphoresPairs * kNumSemaphoresPerAllGather);
    return semaphores;
}

std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_reduce_scatter_semaphores(
    std::optional<uint32_t> cluster_axis) {
    Pools& p = pools(cluster_axis);
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
    semaphores.reserve(kNumSemaphoresPerReduceScatterCall);
    std::copy(
        p.reduce_scatter_semaphores.begin() + p.reduce_scatter_semaphore_index,
        p.reduce_scatter_semaphores.begin() + p.reduce_scatter_semaphore_index + kNumSemaphoresPerReduceScatterCall,
        std::back_inserter(semaphores));
    p.reduce_scatter_semaphore_index = (p.reduce_scatter_semaphore_index + kNumSemaphoresPerReduceScatterCall) %
                                       (kNumSemaphoresPairs * kNumSemaphoresPerReduceScatterCall);
    return semaphores;
}

std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_all_reduce_barrier_semaphores(
    std::optional<uint32_t> cluster_axis) {
    Pools& p = pools(cluster_axis);
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;
    semaphores.reserve(kNumSemaphoresPerAllReduceBarrierCall);
    std::copy(
        p.all_reduce_barrier_semaphores.begin() + p.all_reduce_barrier_semaphore_index,
        p.all_reduce_barrier_semaphores.begin() + p.all_reduce_barrier_semaphore_index +
            kNumSemaphoresPerAllReduceBarrierCall,
        std::back_inserter(semaphores));
    p.all_reduce_barrier_semaphore_index =
        (p.all_reduce_barrier_semaphore_index + kNumSemaphoresPerAllReduceBarrierCall) %
        (kNumSemaphoresPairs * kNumSemaphoresPerAllReduceBarrierCall);
    return semaphores;
}

}  // namespace ttml::core::distributed
