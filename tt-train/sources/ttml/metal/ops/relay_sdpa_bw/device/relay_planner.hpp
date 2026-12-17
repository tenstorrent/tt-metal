// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "relay_layout.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

// Modeled time (in nanoseconds) of one launch via the L3 smooth compute/DRAM roofline.
uint64_t relay_modeled_time(
    const RelayPlan& plan,
    uint32_t heads,
    uint32_t seq_tiles,
    uint32_t total_key_heads = 0U,
    bool dual_column = false);

// Over block_tiles 1 to 5 and group widths C >= 2, the plan with the least modeled time, the smallest Bt on a tie;
// nullopt when none fits.
std::optional<RelayPlan> find_relay_plan(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    uint32_t heads,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt,
    uint32_t total_key_heads = 0U);

RelayPlan plan_relay_layout(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    std::optional<uint32_t> block_tiles,
    uint32_t heads,
    AttentionMaskType mask_type = AttentionMaskType::Causal,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt,
    uint32_t total_key_heads = 0U);

// The copy count with the fewest heads on the busiest group, the smallest on a tie; units go largest first to the
// least loaded group.
struct RelayAssignment {
    uint32_t copies{};
    std::vector<std::vector<RelayHeadSlot>> groups;
};

struct RelayLoadSummary {
    uint32_t copies{};
    uint32_t max_heads_per_group{};
};

RelayLoadSummary relay_summarize_head_load(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads);

RelayAssignment relay_assign_heads(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads);

uint32_t relay_grad_copies(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads);

}  // namespace ttml::metal::ops::relay_sdpa_bw::device
