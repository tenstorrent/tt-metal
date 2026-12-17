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

// Single-pass writer takes core id, kGroupRects (packed NoC rectangle, remote count) pairs and head count; multi-pass
// adds strip0/root and sub0 packed coordinates (2 extra args). Both add 3 args per assigned head.
constexpr uint32_t kSinglePassWriterFixedRuntimeArgs = 2U + 2U * kGroupRects;
constexpr uint32_t kMultiPassWriterFixedRuntimeArgs = kSinglePassWriterFixedRuntimeArgs + 2U;
constexpr uint32_t kWriterArgsPerHead = 3U;
constexpr uint32_t kMaxSinglePassHeadsPerGroup =
    (tt::tt_metal::max_runtime_args - kSinglePassWriterFixedRuntimeArgs) / kWriterArgsPerHead;
constexpr uint32_t kMaxMultiPassHeadsPerGroup =
    (tt::tt_metal::max_runtime_args - kMultiPassWriterFixedRuntimeArgs) / kWriterArgsPerHead;
constexpr uint32_t kNoAlias = NUM_CIRCULAR_BUFFERS;

constexpr uint32_t relay_max_heads_per_group(bool multi_pass) {
    return multi_pass ? kMaxMultiPassHeadsPerGroup : kMaxSinglePassHeadsPerGroup;
}

constexpr RelayScheduleMode relay_schedule_mode(AttentionMaskType mask_type) {
    return mask_type == AttentionMaskType::None ? RelayScheduleMode::Full : RelayScheduleMode::Causal;
}

constexpr bool is_supported_relay_mask_type(AttentionMaskType mask_type) {
    return mask_type == AttentionMaskType::Causal || mask_type == AttentionMaskType::None;
}

struct RelayCbSpec {
    uint32_t index;
    uint32_t alias_index;
    tt::DataFormat format;
    uint32_t page_bytes;
    uint32_t pages;
};

// The relay addresses a peer's slots from its own CB bases, so every core must have this exact layout: all CBs go on
// the same CoreRangeSet. When dual_column is true (single-pass causal), both paired columns stay resident in L1
// (slot 0 in kKey/kValue/kKeyT/kGradKeyAccum/kGradValueAccum, slot 1 in kKeySlot1..kGradValueAccum1), dK is written
// directly from its accumulators (no kGradKeySeed/kGradKeyOut), and kGradValueOut is not aliased to kGradValueSeed.
template <typename Fn>
void for_each_relay_cb(uint32_t Bt, uint32_t Wt, bool dual_column, Fn&& fn) {
    constexpr auto kBf16 = tt::DataFormat::Float16_b;
    constexpr auto kFp32 = tt::DataFormat::Float32;
    const uint32_t bf = tt::tile_size(kBf16);
    const uint32_t f32 = tt::tile_size(kFp32);
    const uint32_t token_page_bytes = static_cast<uint32_t>(tt::tt_metal::hal::get_dram_alignment());
    const uint32_t rowT = Bt * Wt;
    const std::array<RelayCbSpec, 20> common = {{
        {cb::kQuery, kNoAlias, kBf16, bf, 2U * rowT},
        {cb::kKey, kNoAlias, kBf16, bf, rowT},
        {cb::kValue, kNoAlias, kBf16, bf, rowT},
        {cb::kGradOutput, kNoAlias, kBf16, bf, 2U * rowT},
        {cb::kStatBlock, kNoAlias, kFp32, kStatBlockBytes, 2U * Bt},
        {cb::kStatsDram, kNoAlias, kFp32, f32, 4U * Bt},
        {cb::kAttnMask, kNoAlias, kBf16, bf, 1U},
        {cb::kSlotRelease, kNoAlias, kFp32, token_page_bytes, 2U},
        {cb::kFence, kNoAlias, kBf16, bf, 1U},
        {cb::kNegLseLo, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kAttnWeights, kNoAlias, kFp32, f32, Bt * Bt},
        {cb::kGradScores, kNoAlias, kFp32, f32, Bt * Bt},
        {cb::kNegLseHi, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kNegDHi, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kGradQuerySeed, cb::kGradQueryOut, kFp32, f32, 2U * rowT},
        {cb::kKeyT, kNoAlias, kBf16, bf, rowT},
        {cb::kGradKeyAccum, kNoAlias, kFp32, f32, rowT},
        {cb::kGradValueAccum, kNoAlias, kFp32, f32, rowT},
        {cb::kNegDLo, kNoAlias, kBf16, bf, 2U * Bt},
        {cb::kStatsReady, kNoAlias, kBf16, token_page_bytes, 2U},
    }};
    for (const auto& spec : common) {
        fn(spec);
    }
    if (dual_column) {
        fn(RelayCbSpec{cb::kGradValueOut, kNoAlias, kFp32, f32, rowT});
        fn(RelayCbSpec{cb::kKeySlot1, kNoAlias, kBf16, bf, rowT});
        fn(RelayCbSpec{cb::kValueSlot1, kNoAlias, kBf16, bf, rowT});
        fn(RelayCbSpec{cb::kKeyTSlot1, kNoAlias, kBf16, bf, rowT});
        fn(RelayCbSpec{cb::kGradKeyAccum1, kNoAlias, kFp32, f32, rowT});
        fn(RelayCbSpec{cb::kGradValueAccum1, kNoAlias, kFp32, f32, rowT});
    } else {
        fn(RelayCbSpec{cb::kGradValueSeed, cb::kGradValueOut, kFp32, f32, rowT});
        fn(RelayCbSpec{cb::kGradKeySeed, cb::kGradKeyOut, kFp32, f32, rowT});
    }
}

uint64_t relay_cb_bytes(uint32_t Bt, uint32_t Wt, bool dual_column = false);

// Groups sit end to end on one serpentine path over the active CoreRange (row-major, alternating direction each row),
// group g taking cells g * C to (g + 1) * C - 1. Single-pass causal lays the parity snake along the run (1-hop edges);
// single-pass full folds the ring onto the run (<= 2-hop edges); multi-pass addresses cells directly by path position
// pos in [0, C - 1] so every linear pipeline edge is 1 hop.
struct RelayPlan {
    uint32_t block_tiles{};     // Bt
    uint32_t cores{};           // C
    uint32_t head_dim_tiles{};  // Wt = d / 32
    uint32_t seq_blocks{};      // N = ceil((S / 32) / Bt)
    tt::tt_metal::CoreCoord grid_origin{0U, 0U};
    uint32_t grid_width{};
    uint32_t capacity{};  // groups that fit the grid in one launch
    AttentionMaskType mask_type{AttentionMaskType::Causal};

    [[nodiscard]] constexpr bool is_full() const {
        return mask_type == AttentionMaskType::None;
    }

    [[nodiscard]] constexpr bool multi_pass() const {
        return seq_blocks > (is_full() ? cores : 2U * cores);
    }
};

std::optional<tt::tt_metal::CoreRange> resolve_relay_core_grid(
    const ttnn::distributed::MeshDevice& device, std::optional<tt::tt_metal::CoreRange> sub_core_grid = std::nullopt);

bool relay_uses_dual_column(const ttnn::distributed::MeshDevice& device, const RelayPlan& plan);

// At most kGroupRects rectangles covering group g's cells, in path order: optional partial first row, optional block of
// full rows, optional partial last row.
std::vector<tt::tt_metal::CoreRange> relay_group_ranges(const RelayPlan& plan, uint32_t g);

tt::tt_metal::CoreCoord relay_path_cell(const RelayPlan& plan, uint32_t g, uint32_t pos);

tt::tt_metal::CoreCoord relay_core_of(const RelayPlan& plan, uint32_t g, uint32_t c);

tt::tt_metal::CoreRangeSet relay_plan_region(const RelayPlan& plan, uint32_t groups);

// Query head h of KV head u writes dK, dV copy r = (h mod G) mod R. The query heads of one (copy, KV head) unit run
// back to back on one core group and sum into that copy.
struct RelayHeadSlot {
    uint32_t query_head;  // b * H + h
    uint32_t key_head;    // b * Hk + kv
    uint32_t grad_head;   // copy * B * Hk + key_head
    bool seeded;          // not the unit's first query head
};

void check_relay_runtime_args(size_t count);

void check_relay_head_load(uint32_t max_heads_per_group, bool multi_pass = false);

}  // namespace ttml::metal::ops::relay_sdpa_bw::device
