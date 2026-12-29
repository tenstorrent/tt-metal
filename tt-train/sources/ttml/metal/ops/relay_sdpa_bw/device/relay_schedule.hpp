// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttml::metal::ops::relay_sdpa_bw {

constexpr uint32_t kNoColumn = 0U;
constexpr uint32_t kNoCore = 0U;
constexpr uint32_t kNoTimestep = 0xFFFFFFFFU;

// Estimate both directed torus paths in translated worker coordinates. A diagonal transfer must use
// the same NoC for both axes. Harvesting can make the physical distances differ from this estimate.
constexpr uint8_t relay_neighbor_noc(int32_t dx, int32_t dy, int32_t width, int32_t height) {
    const int32_t noc0 = (dx < 0 ? width + dx : dx) + (dy < 0 ? height + dy : dy);
    const int32_t noc1 = (dx > 0 ? width - dx : -dx) + (dy > 0 ? height - dy : -dy);
    return noc0 <= noc1 ? 0U : 1U;
}

// Bytes per packed tile-row statistic block (32 bf16 hi + 32 bf16 lo for each of score_seed and -D = 256 B).
constexpr uint32_t kStatBlockBytes = 256U;

// Circular buffer indices shared by host program creation and all three kernels (c_11 and c_30 are unused).
namespace cb {
constexpr uint32_t kQuery = 0U;             // c_0:  2 * rowT bf16 ping-pong Q packet
constexpr uint32_t kKey = 1U;               // c_1:  rowT bf16 column 0 K
constexpr uint32_t kValue = 2U;             // c_2:  rowT bf16 column 0 V
constexpr uint32_t kGradOutput = 3U;        // c_3:  2 * rowT bf16 ping-pong dO packet
constexpr uint32_t kStatBlock = 4U;         // c_4:  2 * Bt packed 256 B statistic blocks
constexpr uint32_t kStatsDram = 5U;         // c_5:  4 * Bt fp32 DRAM score_seed / D staging
constexpr uint32_t kAttnMask = 6U;          // c_6:  1 bf16 transposed causal mask tile
constexpr uint32_t kSlotRelease = 7U;       // c_7:  2 token pages (compute -> reader)
constexpr uint32_t kFence = 8U;             // c_8:  1 bf16 zero tile + unpacker fence
constexpr uint32_t kNegLseLo = 9U;          // c_9:  2 * Bt bf16 score_seed lo
constexpr uint32_t kAttnWeights = 10U;      // c_10: Bt^2 fp32 P'^T
constexpr uint32_t kGradScores = 12U;       // c_12: Bt^2 fp32 dS'^T
constexpr uint32_t kNegLseHi = 13U;         // c_13: 2 * Bt bf16 score_seed hi
constexpr uint32_t kNegDHi = 14U;           // c_14: 2 * Bt bf16 -D hi
constexpr uint32_t kGradQuerySeed = 15U;    // c_15: 2 * rowT fp32 (aliased with c_17)
constexpr uint32_t kKeyT = 16U;             // c_16: rowT bf16 column 0 K^T
constexpr uint32_t kGradQueryOut = 17U;     // c_17: 2 * rowT fp32 (aliased with c_15)
constexpr uint32_t kGradKeySeed = 18U;      // c_18: rowT fp32 single-column (aliased with c_20)
constexpr uint32_t kGradKeyAccum = 19U;     // c_19: rowT fp32 column 0 dK accum
constexpr uint32_t kGradKeyOut = 20U;       // c_20: rowT fp32 single-column (aliased with c_18)
constexpr uint32_t kGradValueSeed = 21U;    // c_21: rowT fp32 single-column (aliased with c_23)
constexpr uint32_t kGradValueAccum = 22U;   // c_22: rowT fp32 column 0 dV accum
constexpr uint32_t kGradValueOut = 23U;     // c_23: rowT fp32 dV handover output
constexpr uint32_t kKeySlot1 = 24U;         // c_24: rowT bf16 dual-column slot 1 K
constexpr uint32_t kValueSlot1 = 25U;       // c_25: rowT bf16 dual-column slot 1 V
constexpr uint32_t kKeyTSlot1 = 26U;        // c_26: rowT bf16 dual-column slot 1 K^T
constexpr uint32_t kGradKeyAccum1 = 27U;    // c_27: rowT fp32 dual-column slot 1 dK accum
constexpr uint32_t kGradValueAccum1 = 28U;  // c_28: rowT fp32 dual-column slot 1 dV accum
constexpr uint32_t kNegDLo = 29U;           // c_29: 2 * Bt bf16 -D lo
constexpr uint32_t kStatsReady = 31U;       // c_31: 2 token pages (reader -> writer)
}  // namespace cb

// Flags of a head in a core group's list. Heads that share a dK, dV copy run back to back, and every core ends a head
// on the column it starts the next one with, so that column's K, V and running dK, dV stay in L1 across the boundary.
constexpr uint32_t kHeadSeeded = 1U;
constexpr uint32_t kHeadCarryIn = 2U;
constexpr uint32_t kHeadCarryOut = 4U;

enum class RelayScheduleMode : uint32_t {
    Causal = 0U,
    Full = 1U,
};

// A core group is a run of cells of the serpentine path over the grid, so the rectangles that cover it are at most a
// partial row, the full rows and a partial row. The writer gets each rectangle's NoC corners in one runtime arg.
constexpr uint32_t kGroupRects = 3U;

constexpr uint32_t pack_noc_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    return x0 | y0 << 8U | x1 << 16U | y1 << 24U;
}

constexpr uint32_t noc_rect_coord(uint32_t rect, uint32_t k) {
    return rect >> (8U * k) & 0xFFU;
}

struct BlockPair {
    uint32_t i;
    uint32_t j;
};

// The schedule of the two-endpoint row-packet relay over row and column blocks 1..T. Causal: T = 2C, cores 1..C
// on the parity snake, timesteps 0..T. Full: T = C, cores 1..C on a ring, timesteps 0..C - 1. Shared by the host and
// the kernels, so it is integer-only and allocation free.
class RelaySchedule {
public:
    explicit constexpr RelaySchedule(uint32_t cores, RelayScheduleMode mode = RelayScheduleMode::Causal) :
        C_(cores), full_(mode == RelayScheduleMode::Full) {
    }

    // Number of cores in one relay group (cores are 1-indexed: 1..C).
    constexpr uint32_t C() const {
        return C_;
    }
    constexpr bool full() const {
        return full_;
    }
    // Number of sequence blocks along both Q and K/V axes (blocks are 1-indexed: 1..T).
    constexpr uint32_t T() const {
        return full_ ? C_ : 2U * C_;
    }
    // Odd modulus M = 2C + 1 of the causal schedule, and the pair-sum of complementary columns {c, M - c}.
    constexpr uint32_t M() const {
        return 2U * C_ + 1U;
    }
    // Final timestep index of one head: T for causal, T - 1 for full attention.
    constexpr uint32_t last_step() const {
        return full_ ? C_ - 1U : T();
    }

    // In causal mode, core c holds complementary columns {c, M - c}, whose causal heights sum to M = T + 1
    // (balancing every core to 1 block per timestep across all T + 1 steps).
    constexpr uint32_t owner(uint32_t j) const {
        if (full_) {
            return j;
        }
        return j < M() - j ? j : M() - j;
    }

    // True on a causal diagonal block (i == j), where upper-triangle entries inside the block are masked out.
    constexpr bool is_masked_diagonal(BlockPair p) const {
        return !full_ && p.i == p.j;
    }

    // Causal (row i, col j) block pair executed by core c at timestep t.
    // As t sweeps 0..T, residue m = (t + (C + 1) * c) mod M visits 0..M-1 once: m >= c runs column c (M - c steps)
    // and m < c runs its complement M - c (c steps), covering 1 <= j <= i <= T with no two cores on the same row.
    // Full: core c holds column c; every row enters from DRAM at t = 0 and laps the ring once, row i on core
    // (t + i - 1) mod C + 1.
    constexpr BlockPair pair(uint32_t c, uint32_t t) const {
        if (full_) {
            return {(c - 1U + C_ - t % C_) % C_ + 1U, c};
        }
        const uint32_t m = (t + (C_ + 1U) * c) % M();
        if (m >= c) {
            return {m, c};
        }
        return {m + M() - c, M() - c};
    }

    // Inverse of pair() for row i: returns the column j hosting row i at timestep t, or kNoColumn if inactive.
    // Causal: since 2 * (C + 1) == 1 (mod M), solving i == t + (C + 1) * j (mod M) yields j = 2 * (i - t) mod M.
    constexpr uint32_t column_at(uint32_t i, uint32_t t) const {
        if (full_) {
            return t < C_ ? (t + i - 1U) % C_ + 1U : kNoColumn;
        }
        const uint32_t j = (2U * ((i + M() - t) % M())) % M();
        return j >= 1U && j <= i ? j : kNoColumn;
    }

    // True if some core processes row i at timestep t.
    constexpr bool is_active(uint32_t i, uint32_t t) const {
        return column_at(i, t) != kNoColumn;
    }

    // True when timestep t begins a contiguous active run ("streak") of row i, so its packet enters from DRAM.
    constexpr bool is_streak_start(uint32_t i, uint32_t t) const {
        return is_active(i, t) && (t == 0U || !is_active(i, t - 1U));
    }

    // Most recent active timestep of row i strictly before t: t_prev(i, t) = max{t' in A_i : t' < t}, or kNoTimestep.
    constexpr uint32_t prev_active(uint32_t i, uint32_t t) const {
        for (uint32_t s = t; s > 0U; --s) {
            if (is_active(i, s - 1U)) {
                return s - 1U;
            }
        }
        return kNoTimestep;
    }

    // True when t starts a second (or later) streak for row i, so partial dQ_i spilled earlier must be reloaded from
    // DRAM.
    constexpr bool is_later_streak_start(uint32_t i, uint32_t t) const {
        return is_streak_start(i, t) && prev_active(i, t) != kNoTimestep;
    }

    // True if row i is processed again after timestep t (either forwarded at t + 1 or reloaded in a later streak).
    // False only on row i's final visit, when dQ_i is transposed back to DRAM layout and written out permanently.
    constexpr bool has_later_active(uint32_t i, uint32_t t) const {
        for (uint32_t s = t + 1U; s <= last_step(); ++s) {
            if (is_active(i, s)) {
                return true;
            }
        }
        return false;
    }

    // e(i, t): snake endpoint (core 1 or 2) that spilled row i's partial dQ at prev_active(i, t).
    constexpr uint32_t spill_endpoint(uint32_t i, uint32_t t) const {
        return owner(column_at(i, prev_active(i, t)));
    }

    // Minimum value of endpoint counter E_e guaranteeing row i's prior spill is in DRAM before reload.
    // The reload waits for E_e >= t_prev(i, t) + 1, not t: the row is inactive at t - 1.
    constexpr uint32_t endpoint_threshold(uint32_t i, uint32_t t) const {
        return prev_active(i, t) + 1U;
    }

    // The consumer that forwards row i into timestep t, or kNoCore when t starts a streak and the packet is loaded
    // from DRAM.
    constexpr uint32_t prev_consumer(uint32_t i, uint32_t t) const {
        return t > 0U && is_active(i, t - 1U) ? owner(column_at(i, t - 1U)) : kNoCore;
    }

    // The consumer of row i at t + 1, or kNoCore when the streak ends at t and dQ is spilled.
    constexpr uint32_t next_consumer(uint32_t i, uint32_t t) const {
        return t < last_step() && is_active(i, t + 1U) ? owner(column_at(i, t + 1U)) : kNoCore;
    }

    // The core that populates receiver r's slot for destination timestep u: the previous consumer, or r itself.
    constexpr uint32_t producer(uint32_t r, uint32_t u) const {
        const uint32_t prev = prev_consumer(pair(r, u).i, u);
        return prev == kNoCore ? r : prev;
    }

    // True when core c switches between its two complementary columns {c, M - c} at timestep t.
    constexpr bool changes_column(uint32_t c, uint32_t t) const {
        return t > 0U && pair(c, t).j != pair(c, t - 1U).j;
    }

    // Each causal column run advances one row per step through row T, then switches columns.
    constexpr uint32_t first_column_switch(uint32_t c) const {
        return full_ ? last_step() + 1U : T() - pair(c, 0U).i + 1U;
    }

    // A column change back to a column this core held before reloads its accumulated dK, dV.
    constexpr bool revisits_column(uint32_t c, uint32_t t) const {
        if (!changes_column(c, t)) {
            return false;
        }
        for (uint32_t s = 0U; s < t; ++s) {
            if (pair(c, s).j == pair(c, t).j) {
                return true;
            }
        }
        return false;
    }

    // Causal parity snake: 2, 4, ..., 2 floor(C / 2), then 2 ceil(C / 2) - 1, ..., 3, 1.
    // Because column_at(i, t) steps j by -2 (mod M) each timestep, consecutive owners along any streak are always
    // adjacent indices k and k +/- 1 on this ordering (1-hop physical transfers), with cores 1 and 2 at the two ends.
    // Full: fold the ring as 1, C, 2, C - 1, ... so each hop spans at most two path positions.
    constexpr uint32_t snake_core_at(uint32_t k) const {
        if (full_) {
            return k % 2U == 0U ? k / 2U + 1U : C_ - k / 2U;
        }
        const uint32_t evens = C_ / 2U;
        return k < evens ? 2U * (k + 1U) : 2U * (C_ - evens) - 1U - 2U * (k - evens);
    }

    // Inverse of snake_core_at(): 0-based position k in [0, C - 1] of core c along the path.
    constexpr uint32_t snake_index_of(uint32_t c) const {
        if (full_) {
            return 2U * c <= C_ + 1U ? 2U * (c - 1U) : 2U * (C_ - c) + 1U;
        }
        const uint32_t evens = C_ / 2U;
        return c % 2U == 0U ? c / 2U - 1U : evens + (2U * (C_ - evens) - 1U - c) / 2U;
    }

    // The cores this core's packets come from and go to, or kNoCore at a snake end.
    constexpr uint32_t prev_neighbor(uint32_t c) const {
        if (full_) {
            return c == 1U ? C_ : c - 1U;
        }
        const uint32_t k = snake_index_of(c);
        return k > 0U ? snake_core_at(k - 1U) : kNoCore;
    }

    constexpr uint32_t next_neighbor(uint32_t c) const {
        if (full_) {
            return c == C_ ? 1U : c + 1U;
        }
        const uint32_t k = snake_index_of(c);
        return k + 1U < C_ ? snake_core_at(k + 1U) : kNoCore;
    }

private:
    uint32_t C_{};
    bool full_{};
};

// Split an fp32 value into two bf16 halves (hi + lo = x to 14 mantissa / 15 significand bits) using integer bit ops.
// Keeping both halves in bf16 eliminates all FP32<->BF16 SrcB format reconfigs inside compute_scores.
constexpr void split_statistic(uint32_t x, uint16_t& hi, uint16_t& lo) {
    constexpr uint32_t kFp32Sign = 0x80000000U;
    const uint32_t sign = x & kFp32Sign;
    const uint32_t mag = x & ~kFp32Sign;
    const uint32_t e = mag >> 23;
    if (e < 8U || e == 255U) {
        hi = (e == 255U && (mag & 0x7FFFFFU) != 0U) ? uint16_t{0x7FC0U} : static_cast<uint16_t>(x >> 16);
        lo = 0U;
        return;
    }
    const uint32_t hi32 =
        sign | ((mag & 0x7F0000U) != 0U ? (mag & 0xFFFF0000U) - 0x10000U : ((e - 1U) << 23) | 0x7E0000U);
    const uint32_t lo32 = sign | ((e - 7U) << 23) | ((mag & 0xFFFFU) << 7);
    hi = static_cast<uint16_t>(hi32 >> 16);
    lo = static_cast<uint16_t>((lo32 + 0x8000U) >> 16);
}

// Linear 1-hop pipeline over cores p = 1..C (strip positions 0..C-1) streaming R >= C rows (1..R) in R steps.
// Row i visits cores 1..C in order: core p sees row ((t + R - (p - 1)) mod R) + 1 at timestep t.
// Only core p = C spills inter-streak wrap-around rows (t <= C - 2), and only core p = 1 reloads them (t >= R - C + 1).
class LinearPipelineSchedule {
public:
    constexpr LinearPipelineSchedule(uint32_t cores, uint32_t rows) : C_(cores), R_(rows) {
    }

    constexpr uint32_t C() const {
        return C_;
    }
    constexpr uint32_t R() const {
        return R_;
    }
    constexpr uint32_t last_step() const {
        return R_ - 1U;
    }

    constexpr uint32_t row_at(uint32_t p, uint32_t t) const {
        return (t + R_ - (p - 1U)) % R_ + 1U;
    }

    constexpr uint32_t prev_consumer(uint32_t p, uint32_t t) const {
        return (t == 0U || p == 1U) ? kNoCore : p - 1U;
    }

    constexpr uint32_t next_consumer(uint32_t p, uint32_t t) const {
        return (t == last_step() || p == C_) ? kNoCore : p + 1U;
    }

    constexpr uint32_t producer(uint32_t p, uint32_t u) const {
        return (u == 0U || p == 1U) ? p : p - 1U;
    }

    constexpr bool is_inter_streak_spill(uint32_t p, uint32_t t) const {
        return p == C_ && t + 1U < C_;
    }

    constexpr bool is_later_streak_start(uint32_t p, uint32_t t) const {
        return p == 1U && t >= R_ - C_ + 1U;
    }

    // Reload at t waits for core C's inter-streak spill at t_spill = t - (R - C + 1), tagged t_spill + 1.
    constexpr uint32_t endpoint_threshold(uint32_t t) const {
        return t - (R_ - C_ + 1U) + 1U;
    }

    constexpr bool has_later_active(uint32_t p, uint32_t t) const {
        return is_inter_streak_spill(p, t);
    }

    constexpr bool was_active_before(uint32_t p, uint32_t t) const {
        return (p > 1U && t > 0U) || is_later_streak_start(p, t);
    }

private:
    uint32_t C_;
    uint32_t R_;
};

enum class RelayPassKind : uint8_t {
    CausalDiag,
    LinearFull,
    SingleBlockDiag,
};

struct RelayPass {
    RelayPassKind kind{};
    uint32_t active_cores{};
    uint32_t sub_cores{};
    uint32_t num_sub_strips{};
    uint32_t col_base{};
    uint32_t row_base{};
    uint32_t row_count{};
    uint32_t steps{};
    bool col_other_half{};
    bool row_seeded{};
    bool row_continues{};
    bool k_carry_in{};
    bool k_carry_out{};
    bool k_seeded_in_head{};
};

// Decomposes one head of N sequence blocks onto C cores along a 1-hop serpentine strip.
// When N <= 2C (causal) or N <= C (full), the head runs in one pass (multi_pass() == false).
// Otherwise, causal alternates 2C-block diagonals with K-stationary linear-stream off-diagonal sweeps plus an exact
// tail diagonal; full runs q = N / C full-strip linear sweeps plus an optional p_sub = C / r parallel sub-strip pass.
class RelayHeadPlan {
public:
    constexpr RelayHeadPlan(uint32_t cores, uint32_t total_blocks, RelayScheduleMode mode = RelayScheduleMode::Causal) :
        C_(cores), N_(total_blocks), full_(mode == RelayScheduleMode::Full) {
    }

    constexpr bool multi_pass() const {
        return full_ ? N_ > C_ : N_ > 2U * C_;
    }

    constexpr uint32_t num_passes() const {
        if (!multi_pass()) {
            return 1U;
        }
        if (full_) {
            return N_ / C_ + (N_ % C_ != 0U ? 1U : 0U);
        }
        const uint32_t pairs = N_ / (2U * C_);
        const uint32_t rem = N_ % (2U * C_);
        // Last pair has no off-diagonal sweeps when rem == 0.
        return rem == 0U ? 3U * pairs - 2U : 3U * pairs + 1U;
    }

    constexpr RelayPass pass(uint32_t idx) const {
        return full_ ? full_pass(idx) : causal_pass(idx);
    }

    constexpr uint32_t total_steps() const {
        if (!multi_pass()) {
            return RelaySchedule(C_, full_ ? RelayScheduleMode::Full : RelayScheduleMode::Causal).last_step() + 1U;
        }
        uint32_t total = 0U;
        const uint32_t count = num_passes();
        for (uint32_t i = 0U; i < count; ++i) {
            total += pass(i).steps;
        }
        return total;
    }

    // Each pass ends with num_sub_strips pass barriers (serializing dK/dV write-back when num_sub_strips > 1).
    constexpr uint32_t barrier_count() const {
        if (!multi_pass()) {
            return 0U;
        }
        uint32_t total = 0U;
        const uint32_t count = num_passes();
        for (uint32_t i = 0U; i < count; ++i) {
            total += pass(i).num_sub_strips;
        }
        return total;
    }

    // Remainder sub-strip width for multi-pass full when r = N % C > 0 (C when unused).
    constexpr uint32_t remainder_sub_cores() const {
        if (!full_ || !multi_pass()) {
            return C_;
        }
        const uint32_t r = N_ % C_;
        return r == 0U ? C_ : r;
    }

    constexpr uint32_t remainder_num_sub_strips() const {
        if (!full_ || !multi_pass()) {
            return 1U;
        }
        const uint32_t r = N_ % C_;
        return r == 0U ? 1U : C_ / r;
    }

    static constexpr uint32_t sub_strip_rows(const RelayPass& p, uint32_t sub_idx) {
        const uint32_t base = p.row_count / p.num_sub_strips;
        const uint32_t extra = p.row_count % p.num_sub_strips;
        return base + (sub_idx < extra ? 1U : 0U);
    }

    static constexpr uint32_t sub_strip_row_base(const RelayPass& p, uint32_t sub_idx) {
        const uint32_t base = p.row_count / p.num_sub_strips;
        const uint32_t extra = p.row_count % p.num_sub_strips;
        return p.row_base + sub_idx * base + (sub_idx < extra ? sub_idx : extra);
    }

    // 1-based global K-column for strip position pos during a LinearFull pass.
    constexpr uint32_t linear_column(const RelayPass& p, uint32_t pos) const {
        if (full_) {
            return p.col_base + (pos % p.sub_cores) + 1U;
        }
        const RelaySchedule sched(C_, RelayScheduleMode::Causal);
        const uint32_t c = sched.snake_core_at(pos);
        const uint32_t j_start = sched.pair(c, 0U).j;
        return p.col_base + (p.col_other_half ? (2U * C_ + 1U - j_start) : j_start);
    }

private:
    constexpr RelayPass full_pass(uint32_t idx) const {
        const uint32_t q = N_ / C_;
        const uint32_t r = N_ % C_;
        if (idx < q) {
            return RelayPass{
                .kind = RelayPassKind::LinearFull,
                .active_cores = C_,
                .sub_cores = C_,
                .num_sub_strips = 1U,
                .col_base = idx * C_,
                .row_base = 0U,
                .row_count = N_,
                .steps = N_,
                .col_other_half = false,
                .row_seeded = idx > 0U,
                .row_continues = (idx + 1U < q) || (r > 0U),
                .k_carry_in = false,
                .k_carry_out = false,
                .k_seeded_in_head = false,
            };
        }
        const uint32_t p_sub = C_ / r;
        return RelayPass{
            .kind = RelayPassKind::LinearFull,
            .active_cores = p_sub * r,
            .sub_cores = r,
            .num_sub_strips = p_sub,
            .col_base = q * C_,
            .row_base = 0U,
            .row_count = N_,
            .steps = (N_ + p_sub - 1U) / p_sub,
            .col_other_half = false,
            .row_seeded = true,
            .row_continues = false,
            .k_carry_in = false,
            .k_carry_out = false,
            .k_seeded_in_head = false,
        };
    }

    constexpr RelayPass causal_tail_pass(uint32_t tail_base, uint32_t rem) const {
        if (rem == 1U) {
            return RelayPass{
                .kind = RelayPassKind::SingleBlockDiag,
                .active_cores = 1U,
                .sub_cores = 1U,
                .num_sub_strips = 1U,
                .col_base = tail_base,
                .row_base = tail_base,
                .row_count = 1U,
                .steps = 1U,
                .col_other_half = false,
                .row_seeded = true,
                .row_continues = false,
                .k_carry_in = false,
                .k_carry_out = false,
                .k_seeded_in_head = false,
            };
        }
        const uint32_t c_tail = (rem + 1U) / 2U < 2U ? 2U : (rem + 1U) / 2U;
        return RelayPass{
            .kind = RelayPassKind::CausalDiag,
            .active_cores = c_tail,
            .sub_cores = c_tail,
            .num_sub_strips = 1U,
            .col_base = tail_base,
            .row_base = tail_base,
            .row_count = 2U * c_tail,
            .steps = 2U * c_tail + 1U,
            .col_other_half = false,
            .row_seeded = true,
            .row_continues = false,
            .k_carry_in = false,
            .k_carry_out = false,
            .k_seeded_in_head = false,
        };
    }

    constexpr RelayPass causal_pass(uint32_t idx) const {
        const uint32_t pairs = N_ / (2U * C_);
        const uint32_t rem = N_ % (2U * C_);
        const uint32_t k = idx / 3U;
        const uint32_t phase = idx % 3U;
        if (k >= pairs) {
            return causal_tail_pass(2U * pairs * C_, rem);
        }
        const uint32_t base = 2U * k * C_;
        const uint32_t tail_start = base + 2U * C_;
        const uint32_t tail = N_ - tail_start;
        if (phase == 0U) {
            return RelayPass{
                .kind = RelayPassKind::CausalDiag,
                .active_cores = C_,
                .sub_cores = C_,
                .num_sub_strips = 1U,
                .col_base = base,
                .row_base = base,
                .row_count = 2U * C_,
                .steps = 2U * C_ + 1U,
                .col_other_half = false,
                .row_seeded = k > 0U,
                .row_continues = false,
                .k_carry_in = false,
                .k_carry_out = tail > 0U,
                .k_seeded_in_head = false,
            };
        }
        const uint32_t rows = tail > C_ ? tail : C_;
        const bool second = phase == 2U;
        return RelayPass{
            .kind = RelayPassKind::LinearFull,
            .active_cores = C_,
            .sub_cores = C_,
            .num_sub_strips = 1U,
            .col_base = base,
            .row_base = tail_start,
            .row_count = rows,
            .steps = rows,
            .col_other_half = second,
            .row_seeded = (k > 0U) || second,
            .row_continues = true,
            .k_carry_in = !second,
            .k_carry_out = false,
            .k_seeded_in_head = second,
        };
    }

    uint32_t C_;
    uint32_t N_;
    bool full_;
};

// Valid sequence tiles inside 1-based global blocks [first_block, first_block + count - 1].
constexpr uint32_t relay_valid_tiles(
    uint32_t first_block, uint32_t count, uint32_t seq_blocks, uint32_t block_tiles, uint32_t seq_tiles) {
    if (count == 0U || first_block > seq_blocks) {
        return 0U;
    }
    const uint32_t last = first_block + count - 1U < seq_blocks ? first_block + count - 1U : seq_blocks;
    const uint32_t start_tile = (first_block - 1U) * block_tiles;
    const uint32_t end_tile = last * block_tiles < seq_tiles ? last * block_tiles : seq_tiles;
    return end_tile > start_tile ? end_tile - start_tile : 0U;
}

struct RelayRowTiles {
    uint64_t loads{};
    uint64_t dq_reads{};
    uint64_t dq_writes{};
};

// Exact O(C) row-tile DRAM counts for a CausalDiag pass over C cores (blocks row_base+1..row_base+2C).
constexpr RelayRowTiles relay_causal_diag_row_tiles(
    uint32_t cores,
    uint32_t row_base,
    uint32_t seq_blocks,
    bool row_seeded,
    uint32_t block_tiles,
    uint32_t seq_tiles) {
    const uint32_t M = 2U * cores + 1U;
    const uint64_t base_vt = relay_valid_tiles(row_base + 1U, 2U * cores, seq_blocks, block_tiles, seq_tiles);
    uint64_t extra_vt = 0U;
    for (uint32_t i = 1U; i <= 2U * cores; ++i) {
        const uint32_t vt = relay_valid_tiles(row_base + i, 1U, seq_blocks, block_tiles, seq_tiles);
        if (vt == 0U) {
            continue;
        }
        const uint32_t j0 = (2U * i) % M;
        const uint32_t cands[4] = {
            i, i > 1U ? i - 1U : 0U, (M - 2U <= i) ? (M - 2U) : 0U, (j0 >= 1U && j0 <= i) ? j0 : 0U};
        uint32_t streaks = 0U;
        for (uint32_t a = 0U; a < 4U; ++a) {
            const uint32_t j = cands[a];
            if (j == 0U) {
                continue;
            }
            bool dup = false;
            for (uint32_t b = 0U; b < a; ++b) {
                dup = dup || (cands[b] == j);
            }
            const uint32_t j_prev = (j + 2U) % M;
            if (!dup && (j == j0 || j_prev == 0U || j_prev > i)) {
                ++streaks;
            }
        }
        extra_vt += uint64_t{streaks - 1U} * vt;
    }
    return {
        .loads = base_vt + extra_vt,
        .dq_reads = (row_seeded ? base_vt : 0U) + extra_vt,
        .dq_writes = base_vt + extra_vt,
    };
}

// Exact O(C + num_passes) total DRAM traffic (bytes) for one launch across all query_heads and kv_units.
constexpr uint64_t relay_dram_bytes(
    uint32_t cores,
    uint32_t seq_tiles,
    uint32_t head_dim_tiles,
    uint32_t block_tiles,
    uint32_t query_heads,
    uint32_t kv_units,
    RelayScheduleMode mode,
    bool dual_column) {
    const bool full = mode == RelayScheduleMode::Full;
    const uint32_t seq_blocks = (seq_tiles + block_tiles - 1U) / block_tiles;
    const RelayHeadPlan hp(cores, seq_blocks, mode);
    const uint64_t bh = query_heads;
    const uint64_t units = kv_units < query_heads ? kv_units : query_heads;
    const uint64_t seeded = bh - units;
    const uint64_t row_base_b = uint64_t{head_dim_tiles} * 4096U + 8192U;  // Q + dO (bf16) + score_seed + D (fp32)
    const uint64_t dq_b = uint64_t{head_dim_tiles} * 4096U;                // dQ (fp32)
    const uint64_t kv_b = uint64_t{head_dim_tiles} * 4096U;                // K + V (bf16)
    const uint64_t dkv_b = uint64_t{head_dim_tiles} * 8192U;               // dK + dV (fp32)

    RelayRowTiles row{};
    uint64_t kv_bytes = 0U;
    if (!hp.multi_pass()) {
        row = full ? RelayRowTiles{seq_tiles, 0U, seq_tiles}
                   : relay_causal_diag_row_tiles(cores, 0U, seq_blocks, /*row_seeded=*/false, block_tiles, seq_tiles);
        // Resident columns load K/V and write dK/dV just once per independent gradient destination.
        kv_bytes = full || dual_column
                       ? units * seq_tiles * (kv_b + dkv_b)
                       : uint64_t{seq_tiles} * ((2U * bh + units) * (kv_b / 2U) + (4U * bh) * (dkv_b / 2U));
        return bh * (row.loads * row_base_b + (row.dq_reads + row.dq_writes) * dq_b) + kv_bytes;
    }

    const uint32_t passes = hp.num_passes();
    for (uint32_t idx = 0U; idx < passes; ++idx) {
        const RelayPass p = hp.pass(idx);
        if (p.kind == RelayPassKind::LinearFull) {
            for (uint32_t s = 0U; s < p.num_sub_strips; ++s) {
                const uint32_t r_cnt = RelayHeadPlan::sub_strip_rows(p, s);
                const uint32_t r_base = RelayHeadPlan::sub_strip_row_base(p, s);
                const uint64_t all_vt = relay_valid_tiles(r_base + 1U, r_cnt, seq_blocks, block_tiles, seq_tiles);
                const uint32_t wrap_cnt = p.sub_cores - 1U < r_cnt ? p.sub_cores - 1U : r_cnt;
                const uint64_t wrap_vt =
                    relay_valid_tiles(r_base + r_cnt - wrap_cnt + 1U, wrap_cnt, seq_blocks, block_tiles, seq_tiles);
                row.loads += all_vt + wrap_vt;
                row.dq_reads += (p.row_seeded ? all_vt : 0U) + wrap_vt;
                row.dq_writes += all_vt + wrap_vt;
            }
            if (full) {
                const uint64_t col_vt =
                    relay_valid_tiles(p.col_base + 1U, p.sub_cores, seq_blocks, block_tiles, seq_tiles);
                kv_bytes += col_vt * (bh * p.num_sub_strips * (kv_b + dkv_b) +
                                      (units * (p.num_sub_strips - 1U) + seeded * p.num_sub_strips) * dkv_b);
            } else {
                const uint64_t half_vt = uint64_t{p.sub_cores} * block_tiles;
                kv_bytes += p.k_carry_in ? bh * half_vt * dkv_b : bh * half_vt * (kv_b + 2U * dkv_b);
            }
        } else if (p.kind == RelayPassKind::SingleBlockDiag) {
            const uint64_t vt = relay_valid_tiles(p.row_base + 1U, 1U, seq_blocks, block_tiles, seq_tiles);
            row.loads += vt;
            row.dq_reads += vt;
            row.dq_writes += vt;
            kv_bytes += vt * (bh * (kv_b + dkv_b) + seeded * dkv_b);
        } else {
            const RelayRowTiles d =
                relay_causal_diag_row_tiles(p.active_cores, p.row_base, seq_blocks, p.row_seeded, block_tiles, seq_tiles);
            row.loads += d.loads;
            row.dq_reads += d.dq_reads;
            row.dq_writes += d.dq_writes;
            const uint64_t col_vt =
                relay_valid_tiles(p.col_base + 1U, 2U * p.active_cores, seq_blocks, block_tiles, seq_tiles);
            const uint64_t writes_half = p.k_carry_out ? 2U : 3U;
            kv_bytes += col_vt * (bh * (3U * (kv_b / 2U) + (1U + writes_half) * (dkv_b / 2U)) + seeded * dkv_b);
        }
    }
    return bh * (row.loads * row_base_b + (row.dq_reads + row.dq_writes) * dq_b) + kv_bytes;
}

}  // namespace ttml::metal::ops::relay_sdpa_bw
