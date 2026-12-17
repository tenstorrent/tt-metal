// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <vector>

#include "hostdevcommon/kernel_structs.h"
#include "metal/common/const_utils.hpp"
#include "metal/ttnn_all_includes.hpp"
#include "relay_schedule.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

// Writer takes 6 fixed runtime args (core id, 4 multicast coords, head count) plus 3 per assigned head.
constexpr uint32_t kWriterFixedRuntimeArgs = 6U;
constexpr uint32_t kWriterArgsPerHead = 3U;
constexpr uint32_t kMaxHeadsPerGroup =
    (tt::tt_metal::max_runtime_args - kWriterFixedRuntimeArgs) / kWriterArgsPerHead;
constexpr uint32_t kNoAlias = NUM_CIRCULAR_BUFFERS;

constexpr RelayScheduleMode relay_schedule_mode(AttentionMaskType mask_type) {
    return mask_type == AttentionMaskType::None ? RelayScheduleMode::Full : RelayScheduleMode::Causal;
}

constexpr bool is_supported_relay_mask_type(AttentionMaskType mask_type) {
    return mask_type == AttentionMaskType::Causal || mask_type == AttentionMaskType::None;
}

struct RelayCbSpec {
    uint32_t index, alias_index;
    tt::DataFormat format;
    uint32_t page_bytes, pages;
};

// Every core uses this exact CB layout so peer L1 addresses match across the group.
template <typename Fn>
void for_each_relay_cb(uint32_t Bt, uint32_t Wt, Fn&& fn) {
    constexpr auto kBf16 = tt::DataFormat::Float16_b, kFp32 = tt::DataFormat::Float32;
    const uint32_t bf = tt::tile_size(kBf16), f32 = tt::tile_size(kFp32);
    const uint32_t tok = static_cast<uint32_t>(tt::tt_metal::hal::get_dram_alignment());
    const uint32_t rowT = Bt * Wt;
    const std::array<RelayCbSpec, 22> specs = {{
        {cb::kQuery, kNoAlias, kBf16, bf, 2U * rowT},
        {cb::kKey, kNoAlias, kBf16, bf, rowT},
        {cb::kValue, kNoAlias, kBf16, bf, rowT},
        {cb::kGradOutput, kNoAlias, kBf16, bf, 2U * rowT},
        {cb::kStatBlock, kNoAlias, kFp32, kStatBlockBytes, 2U * Bt},
        {cb::kStatsDram, kNoAlias, kFp32, f32, 4U * Bt},
        {cb::kAttnMask, kNoAlias, kBf16, bf, 1U},
        {cb::kSlotRelease, kNoAlias, kFp32, tok, 2U},
        {cb::kFence, kNoAlias, kBf16, bf, 1U},
        {cb::kNegLseLo, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kAttnWeights, kNoAlias, kFp32, f32, Bt * Bt},
        {cb::kGradScores, kNoAlias, kFp32, f32, Bt * Bt},
        {cb::kNegLseHi, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kNegDHi, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kGradQuerySeed, cb::kGradQueryOut, kFp32, f32, 2U * rowT},
        {cb::kKeyT, kNoAlias, kBf16, bf, rowT},
        {cb::kGradKeySeed, cb::kGradKeyOut, kFp32, f32, rowT},
        {cb::kGradKeyAccum, kNoAlias, kFp32, f32, rowT},
        {cb::kGradValueSeed, cb::kGradValueOut, kFp32, f32, rowT},
        {cb::kGradValueAccum, kNoAlias, kFp32, f32, rowT},
        {cb::kNegDLo, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kStatsReady, kNoAlias, kBf16, tok, 2U},
    }};
    for (const auto& spec : specs) {
        fn(spec);
    }
}

uint64_t relay_cb_bytes(uint32_t Bt, uint32_t Wt);

// One (batch, head) runs on a w x h rectangle of C cores laid along a serpentine path (1-hop causal snake, <=2-hop
// folded full ring). Groups tile the grid side by side, row-major.
struct RelayPlan {
    uint32_t block_tiles{};     // Bt
    uint32_t cores{};           // C
    uint32_t head_dim_tiles{};  // Wt = d / 32
    uint32_t group_width{};
    uint32_t group_height{};
    uint32_t groups_across{};
    uint32_t capacity{};  // groups that fit the grid in one launch
    AttentionMaskType mask_type{AttentionMaskType::Causal};

    [[nodiscard]] constexpr bool is_full() const {
        return mask_type == AttentionMaskType::None;
    }
};

// Largest block_tiles in {4, 2, 1} whose core layout fits L1 and the device grid; nullopt when none fits.
std::optional<RelayPlan> find_relay_plan(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    AttentionMaskType mask_type = AttentionMaskType::Causal);

RelayPlan plan_relay_layout(
    const ttnn::distributed::MeshDevice& device,
    uint32_t sequence_length,
    uint32_t head_dim,
    std::optional<uint32_t> block_tiles,
    AttentionMaskType mask_type = AttentionMaskType::Causal);

tt::tt_metal::CoreRange relay_group_range(const RelayPlan& plan, uint32_t g);
tt::tt_metal::CoreCoord relay_core_of(const RelayPlan& plan, uint32_t g, uint32_t c);
tt::tt_metal::CoreRangeSet relay_plan_region(const RelayPlan& plan, uint32_t groups);

// All query heads sharing a KV head run back to back on one core group and accumulate into its dK, dV slice.
struct RelayHeadSlot {
    uint32_t query_head;  // b * H + h
    uint32_t key_head;    // b * Hk + kv
    uint32_t grad_head;   // dK, dV head index (= key_head)
    bool seeded;          // not the KV head's first query head
};

void check_relay_runtime_args(size_t count);
void check_relay_head_load(uint32_t max_heads_per_group);
uint32_t relay_max_group_heads(uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads);
std::vector<std::vector<RelayHeadSlot>> relay_assign_heads(
    uint32_t capacity, uint32_t batch, uint32_t heads, uint32_t key_heads);

}  // namespace ttml::metal::ops::relay_sdpa_bw::device
