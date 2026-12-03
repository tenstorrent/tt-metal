// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "l1_budget.hpp"

#include <algorithm>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "moe_block_resources.hpp"

namespace ttnn::operations::bringup::ds41::moe_block {

std::optional<BlockL1Plan> block_l1_plan(const MoEBlockResources& resources) {
    const BlockL1Plan* plan = resources.find_plan<BlockL1Plan>(kBlockL1Plan);
    return plan != nullptr ? std::optional<BlockL1Plan>(*plan) : std::nullopt;
}

uint64_t free_l1_span_bytes(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto& alloc = *mesh_device.allocator();
    const uint64_t base = alloc.get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint64_t bank_top = base + alloc.get_bank_size(tt::tt_metal::BufferType::L1);
    const uint64_t top =
        std::min<uint64_t>(bank_top, mesh_device.lowest_occupied_compute_l1_address().value_or(bank_top));
    return top > base ? top - base : 0;
}

uint32_t free_cb_l1_bytes(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t margin_bytes, uint32_t cap_bytes) {
    const uint64_t free = free_l1_span_bytes(mesh_device);
    const uint64_t usable = free > margin_bytes ? (free - margin_bytes) / 64 * 64 : 0;
    return static_cast<uint32_t>(std::min<uint64_t>(cap_bytes, usable));
}

}  // namespace ttnn::operations::bringup::ds41::moe_block
