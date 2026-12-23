// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace ttnn::operations::matmul_reduce_scatter::detail {

// Scheduling and pipeline choices (units noted on each constant).
inline constexpr uint32_t kHalves = 2;              // one half per ring direction
inline constexpr uint32_t kStreamDepth = 2;         // streamed operand windows in flight
inline constexpr uint32_t kDefaultFinDepth = 2;     // cb_finished piece slots
inline constexpr uint32_t kLineFinDepth = 4;        // Line cb_finished slots when kb still fits
inline constexpr uint32_t kStageDepth = 8;          // cb_port_stage packet pages
inline constexpr uint32_t kPortReadDepth = 4;       // packet pulls in flight on port reader
inline constexpr uint32_t kStageBatch = 4;          // packets per flush on port sender
inline constexpr uint32_t kArrivalFlushGroup = 8;   // served cores per flushed fabric arrival increment
inline constexpr uint32_t kSbLimitHalf = 4;         // fp32 DEST half-sync output subblock tile limit
inline constexpr uint32_t kSbLimitFull = 8;         // fp32 DEST full-sync output subblock tile limit
inline constexpr uint32_t kMaxRoundTiles = 255;     // reads per transaction id (NOC_MAX_TRANSACTION_ID_COUNT)
inline constexpr uint64_t kL1Headroom = 64 * 1024;  // bytes left free in L1
inline constexpr uint32_t kMinPieceTiles = 4;       // tie-break floor on per-core output tiles P
inline constexpr uint32_t kMailboxStride = 16;      // bytes between a port's mailbox words
inline constexpr bool kPackerL1Acc = true;
inline constexpr bool kAsyncMcast = true;

enum class ResidencyMode : uint8_t { Call, Step, Stream };
enum class Orientation : uint8_t { MOnY, MOnX };

struct Piece {
    uint32_t pr = 0;  // tile rows
    uint32_t pc = 0;  // tile cols
    uint32_t r0 = 0;  // row offset inside block
    uint32_t c0 = 0;  // col offset inside block
};

struct ChipItem {
    uint32_t owner = 0;
    uint32_t ch = 0;
    uint32_t flags = 0;
};

struct PlanInputs {
    uint32_t G = 0;
    uint32_t Mt = 0;
    uint32_t Kt = 0;
    uint32_t Nt = 0;
    bool scatter_rows = true;
    bool ring = false;
    uint32_t fidelity_cycles = 32;
    uint32_t gx = 0;
    uint32_t gy = 0;
    uint32_t a_tile_bytes = 0;
    uint32_t w_tile_bytes = 0;
    bool full_sync = false;
    uint64_t budget = 0;

    auto operator<=>(const PlanInputs&) const = default;
};

struct Plan {
    uint32_t G = 0;
    uint32_t Mt = 0;
    uint32_t Kt = 0;
    uint32_t Nt = 0;
    bool scatter_rows = true;
    bool ring = false;
    uint32_t blk_rows = 0;
    uint32_t blk_cols = 0;
    bool along_cols = true;
    uint32_t C = 1;
    std::array<std::vector<Piece>, kHalves> pieces;
    Orientation orientation = Orientation::MOnY;
    uint32_t lines_m = 1;
    uint32_t lines_n = 1;
    uint32_t nom_m = 1;
    uint32_t nom_n = 1;
    uint32_t P = 1;
    uint32_t kb = 1;
    ResidencyMode a_mode = ResidencyMode::Stream;
    ResidencyMode w_mode = ResidencyMode::Stream;
    uint32_t a_slabs = 1;
    uint32_t w_slabs = 1;
    uint32_t gx = 0;
    uint32_t gy = 0;
    uint32_t rect_w = 0;
    uint32_t half_h = 0;
    uint32_t a_tile_bytes = 0;
    uint32_t w_tile_bytes = 0;
    uint64_t footprint = 0;
    uint64_t budget = 0;
    uint32_t d_fin = kDefaultFinDepth;
    bool full_sync = false;
    uint32_t spill_pages = 1;
    // Line end-chip policy (overlap_first_send): resolved once alongside the main plan.
    uint32_t end_kb = 1;
    bool end_finish_hold = false;
    uint64_t end_footprint = 0;

    uint32_t nkb() const { return Kt / kb; }
    uint32_t sb_limit() const { return full_sync ? kSbLimitFull : kSbLimitHalf; }
    uint32_t a_round_tiles(uint32_t kb_val) const;
    uint32_t w_round_rows(uint32_t kb_val) const;
    uint32_t cap_pages(bool is_a, uint32_t kb_val) const;
};

// Memoized solver (bounded cache, pure function of PlanInputs). Throws std::invalid_argument if no C fits.
std::shared_ptr<const Plan> solve_plan(const PlanInputs& in);

// Solves `in` and canonicalizes `in.budget` down to the plan's effective footprint when that yields the exact same
// plan (including end-chip policy), so calls under varying live L1 share one program-cache entry.
PlanInputs canonicalize_plan_inputs(const PlanInputs& in);

std::pair<uint32_t, uint32_t> landing_pages_per_dir(uint32_t G, uint32_t C, bool ring);
bool loads_operand(const Plan& plan, bool is_a, uint32_t item_idx);
std::pair<uint32_t, uint32_t> piece_rot(const Plan& plan, uint32_t owner, uint32_t ch);
std::array<std::vector<ChipItem>, kHalves> chip_items(uint32_t G, uint32_t p, uint32_t C, bool ring);
bool a_halves_match(const Plan& plan, const std::array<std::vector<ChipItem>, kHalves>& items);

}  // namespace ttnn::operations::matmul_reduce_scatter::detail
