// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_expert_slot.hpp"
#include "device/move_expert_slot_device_operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot {

ttnn::Tensor move_expert_slot(
    const ttnn::Tensor& src,
    const ttnn::Tensor& dst,
    const ttnn::MeshCoordinate& src_coord,
    const ttnn::MeshCoordinate& dst_coord,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links) {
    return ttnn::prim::move_expert_slot(src, dst, src_coord, dst_coord, ready_semaphore, done_semaphore, num_links);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot
