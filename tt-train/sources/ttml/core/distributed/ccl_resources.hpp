// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <core/ttnn_all_includes.hpp>
#include <cstddef>
#include <optional>
#include <vector>

namespace ttml::core::distributed {

// Global semaphores for the async collectives, allocated up front and rotated per call. Each cluster axis has its own
// pools. Line meshes also have pools for collectives without an axis. With shared pools, a collective on one axis
// can increment a semaphore that a lagging device's collective on another axis still waits on. That collective's
// wait-then-reset erases the increment and the first collective deadlocks.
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

    std::size_t m_num_axes = 0;
    // Indexed by cluster axis, with an extra entry for axis-less collectives on line meshes.
    std::vector<Pools> m_pools;
};

}  // namespace ttml::core::distributed
