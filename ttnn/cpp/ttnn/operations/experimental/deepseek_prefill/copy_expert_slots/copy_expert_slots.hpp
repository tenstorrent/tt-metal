// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots {

// Runs every copy listed in `copies` between the chips of each mesh column, raw per DRAM bank; returns `copies`.
ttnn::Tensor copy_expert_slots(
    const ttnn::Tensor& copies,
    const std::vector<ttnn::Tensor>& slots,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology);

}  // namespace ttnn::operations::experimental::deepseek_prefill::copy_expert_slots

namespace ttnn {
using operations::experimental::deepseek_prefill::copy_expert_slots::copy_expert_slots;
}  // namespace ttnn
