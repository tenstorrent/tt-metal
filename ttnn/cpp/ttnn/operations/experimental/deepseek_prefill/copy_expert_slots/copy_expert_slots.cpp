// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy_expert_slots.hpp"
#include "device/copy_expert_slots_device_operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots {

ttnn::Tensor copy_expert_slots(
    const ttnn::Tensor& copies,
    const std::vector<ttnn::Tensor>& slots,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology) {
    return ttnn::prim::copy_expert_slots(copies, slots, ready_semaphore, done_semaphore, num_links, topology);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots
