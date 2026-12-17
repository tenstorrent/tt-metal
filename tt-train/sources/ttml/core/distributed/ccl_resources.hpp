// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <core/ttnn_all_includes.hpp>
#include <optional>
#include <vector>

namespace ttml::core::distributed {

// Global semaphores for the async collectives, rotated per call. Collectives on each cluster axis, and those without
// one, get their own pools, so a semaphore only ever receives increments from collectives over one set of devices.
// With shared pools, a collective on one axis can increment a semaphore that a lagging device's collective on another
// axis still waits on; that collective's wait-then-reset erases the increment and the first collective deadlocks.
class CCLResources {
public:
    CCLResources();

    tt::tt_metal::GlobalSemaphore get_barrier_semaphore(std::optional<uint32_t> cluster_axis = std::nullopt);

    std::vector<tt::tt_metal::GlobalSemaphore> get_all_gather_semaphore(
        std::optional<uint32_t> cluster_axis = std::nullopt);

    std::vector<tt::tt_metal::GlobalSemaphore> get_reduce_scatter_semaphores(
        std::optional<uint32_t> cluster_axis = std::nullopt);

    std::vector<tt::tt_metal::GlobalSemaphore> get_all_reduce_barrier_semaphores(
        std::optional<uint32_t> cluster_axis = std::nullopt);

private:
    static constexpr uint32_t kNumSemaphoresPairs = 2U;
    static constexpr uint32_t kNumSemaphoresPerAllGather = 2U;
    static constexpr uint32_t kNumSemaphoresPerReduceScatterCall = 3U;
    static constexpr uint32_t kNumSemaphoresPerAllReduceBarrierCall = 2U;

    struct Pools {
        uint32_t barrier_semaphore_index = 0U;
        uint32_t all_gather_semaphore_index = 0U;
        uint32_t reduce_scatter_semaphore_index = 0U;
        uint32_t all_reduce_barrier_semaphore_index = 0U;

        std::vector<tt::tt_metal::GlobalSemaphore> barrier_semaphores;
        std::vector<tt::tt_metal::GlobalSemaphore> all_gather_semaphores;
        std::vector<tt::tt_metal::GlobalSemaphore> reduce_scatter_semaphores;
        std::vector<tt::tt_metal::GlobalSemaphore> all_reduce_barrier_semaphores;
    };

    Pools& pools(std::optional<uint32_t> cluster_axis);

    // Index 0 holds the pools for collectives without a cluster axis, index axis + 1 those for that axis.
    std::vector<Pools> m_pools;
};

}  // namespace ttml::core::distributed
