// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <core/ttnn_all_includes.hpp>
#include <map>
#include <optional>

namespace ttml::core::distributed {

// Global semaphores for the async collectives, rotated per call. Each cluster axis (and the axis-less 1D case) has
// its own pools: a semaphore then only ever receives increments from collectives on one ring, whose neighbour
// handshake makes reuse safe. Shared pools let a collective on one axis increment a semaphore that a lagging
// device's collective on another axis is still waiting on; its wait-then-reset erases the increment and the ring
// deadlocks (seen as a dp gradient all-reduce hang after the tp collectives of the backward pass).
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

    // Key: cluster axis + 1, or 0 for collectives without one. Every key is created in the constructor.
    std::map<uint32_t, Pools> m_pools;
};

}  // namespace ttml::core::distributed
