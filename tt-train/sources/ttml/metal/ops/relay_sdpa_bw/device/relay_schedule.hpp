// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttml::metal::ops::relay_sdpa_bw {

constexpr uint32_t kNoColumn = 0U;
constexpr uint32_t kNoCore = 0U;
constexpr uint32_t kNoTimestep = 0xFFFFFFFFU;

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

// Flags of a head in a core group's list. Heads that share a dK, dV slice run back to back, and every core ends a head
// on the column it starts the next one with, so that column's K, V and running dK, dV stay in L1 across the boundary.
constexpr uint32_t kHeadSeeded = 1U;
constexpr uint32_t kHeadCarryIn = 2U;
constexpr uint32_t kHeadCarryOut = 4U;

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

    constexpr uint32_t C() const {
        return C_;
    }
    constexpr bool full() const {
        return full_;
    }
    constexpr uint32_t T() const {
        return full_ ? C_ : 2U * C_;
    }
    constexpr uint32_t M() const {
        return 2U * C_ + 1U;
    }
    constexpr uint32_t last_step() const {
        return full_ ? C_ - 1U : T();
    }

    constexpr uint32_t owner(uint32_t j) const {
        if (full_) {
            return j;
        }
        return j < M() - j ? j : M() - j;
    }

    constexpr bool is_masked_diagonal(BlockPair p) const {
        return !full_ && p.i == p.j;
    }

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

    // j(i, t) = 2 (i - t) mod M when that residue is a causal column of row i.
    constexpr uint32_t column_at(uint32_t i, uint32_t t) const {
        if (full_) {
            return t < C_ ? (t + i - 1U) % C_ + 1U : kNoColumn;
        }
        const uint32_t j = (2U * ((i + M() - t) % M())) % M();
        return j >= 1U && j <= i ? j : kNoColumn;
    }

    constexpr bool is_active(uint32_t i, uint32_t t) const {
        return column_at(i, t) != kNoColumn;
    }

    constexpr bool is_streak_start(uint32_t i, uint32_t t) const {
        return is_active(i, t) && (t == 0U || !is_active(i, t - 1U));
    }

    // t_prev(i, t) = max{t' in A_i : t' < t}.
    constexpr uint32_t prev_active(uint32_t i, uint32_t t) const {
        for (uint32_t s = t; s > 0U; --s) {
            if (is_active(i, s - 1U)) {
                return s - 1U;
            }
        }
        return kNoTimestep;
    }

    constexpr bool is_later_streak_start(uint32_t i, uint32_t t) const {
        return is_streak_start(i, t) && prev_active(i, t) != kNoTimestep;
    }

    constexpr bool has_later_active(uint32_t i, uint32_t t) const {
        for (uint32_t s = t + 1U; s <= last_step(); ++s) {
            if (is_active(i, s)) {
                return true;
            }
        }
        return false;
    }

    // e(i, t): the endpoint whose inter-streak spill a later streak start waits for.
    constexpr uint32_t spill_endpoint(uint32_t i, uint32_t t) const {
        return owner(column_at(i, prev_active(i, t)));
    }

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

    // Parity snake: 2, 4, ..., 2 floor(C / 2), then 2 ceil(C / 2) - 1, ..., 3, 1. Full: the ring folded onto the path,
    // 1, C, 2, C - 1, ..., so every ring hop spans at most two path positions.
    constexpr uint32_t snake_core_at(uint32_t k) const {
        if (full_) {
            return k % 2U == 0U ? k / 2U + 1U : C_ - k / 2U;
        }
        const uint32_t evens = C_ / 2U;
        return k < evens ? 2U * (k + 1U) : 2U * (C_ - evens) - 1U - 2U * (k - evens);
    }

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
    uint32_t C_;
    bool full_;
};

}  // namespace ttml::metal::ops::relay_sdpa_bw
