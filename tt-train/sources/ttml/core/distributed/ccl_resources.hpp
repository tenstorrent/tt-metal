// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <core/ttnn_all_includes.hpp>
#include <cstdint>
#include <optional>
#include <vector>

namespace ttml::core::distributed {

// Global semaphores for async collectives, rotated per call. Each cluster axis (and the axis-less 1D case) owns its
// own pools so a semaphore only ever receives increments from collectives on one ring, where the neighbour handshake
// makes reuse safe. Sharing pools across axes lets a collective on one axis increment a semaphore that a lagging
// device's collective on another axis is still waiting on; its wait-then-reset erases the increment and the ring
// deadlocks (seen as a DP gradient all-reduce hang after the TP collectives of a backward pass).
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

    // Index 0 holds the axis-less pool; index `axis + 1` holds the pool for `cluster_axis == axis`.
    std::vector<Pools> m_pools;
};

}  // namespace ttml::core::distributed
