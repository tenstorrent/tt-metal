// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot {

// Copies src's shard on src_coord into dst's shard on dst_coord, raw per DRAM bank; returns dst.
ttnn::Tensor move_expert_slot(
    const ttnn::Tensor& src,
    const ttnn::Tensor& dst,
    const ttnn::MeshCoordinate& src_coord,
    const ttnn::MeshCoordinate& dst_coord,
    const GlobalSemaphore& ready_semaphore,
    const GlobalSemaphore& done_semaphore,
    uint32_t num_links);

}  // namespace ttnn::operations::experimental::deepseek_prefill::move_expert_slot

namespace ttnn {
using operations::experimental::deepseek_prefill::move_expert_slot::move_expert_slot;
}  // namespace ttnn
