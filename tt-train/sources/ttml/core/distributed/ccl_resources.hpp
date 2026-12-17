// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <core/ttnn_all_includes.hpp>
#include <map>
#include <utility>
#include <vector>

namespace ttml::core::distributed {

// Semaphores are handed out round-robin from small pools, so a collective reuses the semaphores of an
// earlier one. That is only safe between collectives over the same device groups, so each instance must
// serve a single cluster axis (see AutoContext::get_ccl_resources). Groups along different axes are not
// kept in lockstep: a device that is ahead on one axis would signal a lagging peer on a semaphore that
// the peer is still using for a collective on the other axis.
class CCLResources {
public:
    CCLResources();

    tt::tt_metal::GlobalSemaphore get_barrier_semaphore();

    std::vector<tt::tt_metal::GlobalSemaphore> get_all_gather_semaphore();

    std::vector<tt::tt_metal::GlobalSemaphore> get_reduce_scatter_semaphores();

    std::vector<tt::tt_metal::GlobalSemaphore> get_all_reduce_barrier_semaphores();

    const std::vector<tt::tt_metal::GlobalSemaphore>& get_all_gather_matmul_semaphores(uint32_t cluster_axis);

    ttnn::Tensor get_all_gather_matmul_buffer(const ttnn::Shape& gathered_shape, uint32_t cluster_axis);

    const std::vector<tt::tt_metal::GlobalSemaphore>& get_matmul_reduce_scatter_semaphores(uint32_t cluster_axis);

    ttnn::Tensor get_matmul_reduce_scatter_buffer(const ttnn::Shape& product_shape, uint32_t cluster_axis);

private:
    static constexpr uint32_t kNumSemaphoresPairs = 2U;
    static constexpr uint32_t kNumSemaphoresPerAllGather = 2U;
    static constexpr uint32_t kNumSemaphoresPerReduceScatterCall = 3U;
    static constexpr uint32_t kNumSemaphoresPerAllReduceBarrierCall = 2U;

    uint32_t barrier_semaphore_index = 0U;
    uint32_t all_gather_semaphore_index = 0U;
    uint32_t reduce_scatter_semaphore_index = 0U;
    uint32_t all_reduce_barrier_semaphore_index = 0U;

    std::vector<tt::tt_metal::GlobalSemaphore> barrier_semaphores;
    std::vector<tt::tt_metal::GlobalSemaphore> all_gather_semaphores;
    std::vector<tt::tt_metal::GlobalSemaphore> reduce_scatter_semaphores;
    std::vector<tt::tt_metal::GlobalSemaphore> all_reduce_barrier_semaphores;

    struct LastBuffer {
        std::vector<uint32_t> shape;
        uint32_t index = 0U;
    };

    ttnn::Tensor next_fused_matmul_buffer(const ttnn::Shape& shape, uint32_t cluster_axis);

    std::map<uint32_t, std::vector<tt::tt_metal::GlobalSemaphore>> all_gather_matmul_semaphores;

    // Workspace of the fused matmuls, per (cluster axis, shape). The ops need consecutive calls on a ring to use
    // different buffers: a shape gets its second buffer only once it is asked for twice in a row on its axis.
    std::map<std::pair<uint32_t, std::vector<uint32_t>>, std::vector<ttnn::Tensor>> fused_matmul_buffers;

    std::map<uint32_t, LastBuffer> last_fused_matmul_buffer;

    std::map<uint32_t, std::vector<tt::tt_metal::GlobalSemaphore>> matmul_reduce_scatter_semaphores;
};

}  // namespace ttml::core::distributed
