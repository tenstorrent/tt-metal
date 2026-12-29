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

// Circular buffer indices shared by host program creation and all three kernels.
namespace cb {
constexpr uint32_t kQuery = 0U;           // c_0:  2 * rowT bf16 ping-pong Q packet
constexpr uint32_t kKey = 1U;             // c_1:  rowT bf16 K column
constexpr uint32_t kValue = 2U;           // c_2:  rowT bf16 V column
constexpr uint32_t kGradOutput = 3U;      // c_3:  2 * rowT bf16 ping-pong dO packet
constexpr uint32_t kStatBlock = 4U;       // c_4:  2 * Bt packed 256 B statistic blocks
constexpr uint32_t kStatsDram = 5U;       // c_5:  4 * Bt fp32 DRAM score_seed / D staging
constexpr uint32_t kAttnMask = 6U;        // c_6:  1 bf16 transposed causal mask tile
constexpr uint32_t kSlotRelease = 7U;     // c_7:  2 token pages (compute -> reader)
constexpr uint32_t kFence = 8U;           // c_8:  1 bf16 zero tile + unpacker fence
constexpr uint32_t kNegLseLo = 9U;        // c_9:  2 * Bt bf16 score_seed lo
constexpr uint32_t kAttnWeights = 10U;    // c_10: Bt^2 fp32 P'^T
constexpr uint32_t kGradScores = 12U;     // c_12: Bt^2 fp32 dS'^T
constexpr uint32_t kNegLseHi = 13U;       // c_13: 2 * Bt bf16 score_seed hi
constexpr uint32_t kNegDHi = 14U;         // c_14: 2 * Bt bf16 -D hi
constexpr uint32_t kGradQuerySeed = 15U;  // c_15: 2 * rowT fp32 (aliased with c_17)
constexpr uint32_t kKeyT = 16U;           // c_16: rowT bf16 K^T column
constexpr uint32_t kGradQueryOut = 17U;   // c_17: 2 * rowT fp32 (aliased with c_15)
constexpr uint32_t kGradKeySeed = 18U;    // c_18: rowT fp32 (aliased with c_20)
constexpr uint32_t kGradKeyAccum = 19U;   // c_19: rowT fp32 dK accum
constexpr uint32_t kGradKeyOut = 20U;     // c_20: rowT fp32 (aliased with c_18)
constexpr uint32_t kGradValueSeed = 21U;  // c_21: rowT fp32 (aliased with c_23)
constexpr uint32_t kGradValueAccum = 22U; // c_22: rowT fp32 dV accum
constexpr uint32_t kGradValueOut = 23U;   // c_23: rowT fp32 (aliased with c_21)
constexpr uint32_t kNegDLo = 29U;         // c_29: 2 * Bt bf16 -D lo
constexpr uint32_t kStatsReady = 31U;     // c_31: 2 token pages (reader -> writer)
}  // namespace cb

enum class RelayScheduleMode : uint32_t {
    Causal = 0U,
    Full = 1U,
};

struct BlockPair {
    uint32_t i;
    uint32_t j;
};

// The schedule of the two-endpoint row-packet relay over row and column blocks 1..T. Causal: T = 2C, cores 1..C on the
// parity snake, timesteps 0..T. Full: T = C, cores 1..C on a ring, timesteps 0..C - 1. Shared by the host and the
// kernels, so it is integer-only and allocation free.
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
    // Full, on rectangles without a closed 1-hop loop: fold the ring as 1, C, 2, C - 1, ... so each hop spans at most
    // two path positions.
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

}  // namespace ttml::metal::ops::relay_sdpa_bw
