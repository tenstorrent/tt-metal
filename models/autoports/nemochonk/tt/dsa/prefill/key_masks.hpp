// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

namespace pf::key_filter {

constexpr uint32_t FIRST = 41, SECOND = 42;
constexpr bool enabled(uint32_t total, uint32_t rows) { return total >= 262144 && rows == QUERIES; }
static_assert(SECOND_CUTOFF == 8192 && THIRD_CUTOFF == 32768 && SHARDS == 6 && QUERIES == 8);
constexpr bool publish(uint32_t total, uint32_t rows, uint32_t k) {
    return enabled(total, rows) && total > SHARDS * (k + 1024) &&
           (k == 0 || k == SECOND_CUTOFF || k == THIRD_CUTOFF || k == FINAL_CUTOFF);
}
// BRISC and NCRISC may defer a checkpoint by at most 448 keys, and
// NCRISC publishes an input 64 keys ahead of consuming its scores.
constexpr uint32_t DELAY = 512;
constexpr bool update(uint32_t total, uint32_t k, [[maybe_unused]] bool stripe = false) {
#ifdef DEFER_TAIL
    if (stripe) {
        // A delayed threshold tile still describes the original
        // checkpoint. Consume the same tiles in the same order.
        if (k > DEFER_TAIL && publish(total, QUERIES, k - DEFER_TAIL) && defer_bound(total, k - DEFER_TAIL)) {
            return true;
        }
        if (k > DELAY && defer_bound(total, k - DELAY)) {
            return false;
        }
    }
#endif
    return k > DELAY && publish(total, QUERIES, k - DELAY);
}

// Use the next lower BF16 value for inexact negative thresholds.
// Never narrow a negative subnormal towards zero.
constexpr uint32_t lower(uint32_t ordered) {
    if (ordered >> 31) {
        const auto top = (ordered ^ 0x80000000u) >> 16;
        return top < 128 ? 0 : (top >= 0x7f80u ? 0x7f80u : top);
    }
    const auto top = ((~ordered) >> 16) + ((~ordered & 0xffffu) != 0);
    return top < 0x8080u ? 0x8080u : (top >= 0xff80u ? 0xff80u : top);
}

// A row contains two chronological groups of eight per SFPU subvector.
// The second face contributes four additional positions to each group.
constexpr uint32_t power(uint32_t lane, uint32_t face) {
    const auto bit = lane / 2 + 8 * (lane % 2) + 4 * face;
    return (127 + bit) << 7;
}
constexpr uint32_t duplicate(uint32_t x) { return x | (x << 16); }
constexpr uint32_t combine(uint32_t a, uint32_t b) {
    return (a & 255) | ((b & 255) << 8) | ((a & 65280) << 8) | ((b & 65280) << 16);
}

}  // namespace pf::key_filter
