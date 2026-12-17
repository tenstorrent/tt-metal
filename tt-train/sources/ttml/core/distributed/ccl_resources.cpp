// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ccl_resources.hpp"

#include <fmt/format.h>

#include <stdexcept>

#include "autograd/auto_context.hpp"

namespace ttml::core::distributed {

CCLResources::CCLResources() {
    auto& device = ttml::autograd::ctx().get_device();

    auto compute_with_storage_grid_size = device.compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    auto core_range_set = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange{
        tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{num_cores_x - 1U, num_cores_y - 1U}});

    const auto& mesh_shape = device.shape();
    m_num_axes = mesh_shape.dims();
    m_pools.resize(m_num_axes + (mesh_shape.is_line_topology() ? 1U : 0U));
    for (auto& p : m_pools) {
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
    if (!cluster_axis.has_value()) {
        if (m_pools.size() == m_num_axes) {
            throw std::invalid_argument("CCLResources: cluster axis is required for non-line meshes");
        }
        return m_pools.back();
    }
    if (*cluster_axis >= m_num_axes) {
        throw std::out_of_range(fmt::format(
            "CCLResources: cluster axis {} is out of range for a mesh with {} axes", *cluster_axis, m_num_axes));
    }
    return m_pools[*cluster_axis];
}

tt::tt_metal::GlobalSemaphore CCLResources::get_barrier_semaphore(std::optional<uint32_t> cluster_axis) {
    auto& p = pools(cluster_axis);
    auto barrier_semaphore = p.barrier_semaphores[p.barrier_semaphore_index];
    p.barrier_semaphore_index = (p.barrier_semaphore_index + 1U) % kNumSemaphoresPairs;
    return barrier_semaphore;
}

std::vector<tt::tt_metal::GlobalSemaphore> CCLResources::get_all_gather_semaphore(
    std::optional<uint32_t> cluster_axis) {
    auto& p = pools(cluster_axis);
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
    auto& p = pools(cluster_axis);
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
    auto& p = pools(cluster_axis);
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
