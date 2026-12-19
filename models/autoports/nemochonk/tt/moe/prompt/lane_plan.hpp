// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prompt_rows.hpp"
#include <cstdint>

namespace lane_plan {
#ifdef NEMO_WIDE_PLAN
constexpr uint32_t rows = 8192;
#elif defined(NEMO_SHORT_LIST)
static_assert(NEMO_SHORT_LIST == 1 || NEMO_SHORT_LIST == 2);
constexpr uint32_t rows = 128;
#else
constexpr uint32_t rows = prompt_rows::local;
#endif
constexpr uint32_t capacity = (rows * 10 + 31 * 512) / 32, lanes = 3, stride = 34;
#ifdef NEMO_SHORT_LIST
constexpr uint32_t marks = 1 + rows / 16, header = 1;
#else
constexpr uint32_t marks = 1 + rows / 128, header = (marks + stride - 1) / stride;
#endif
#ifdef NEMO_LANE_BIAS
static_assert(rows == 4096 && NEMO_LANE_BIAS >= 7 && NEMO_LANE_BIAS <= 16);
constexpr uint32_t period = 3 * NEMO_LANE_BIAS + 1;
constexpr uint32_t longest = capacity / period * (NEMO_LANE_BIAS + 1) + (capacity % period + 2) / 3;
constexpr uint32_t words = ((longest + header) * stride + 31) / 32 * 32;
static_assert(words * 2 <= 44032);
#else
constexpr uint32_t words = (((capacity + lanes - 1) / lanes + header) * stride + 31) / 32 * 32;
#ifdef NEMO_SHORT_LIST
static_assert(rows == 128 && marks == 9 && header == 1 && capacity == 536 && words * 2 == 12288);
constexpr uint32_t bytes_for(uint32_t groups) { return ((header + groups) * stride * 2 + 63) / 64 * 64; }
static_assert(bytes_for(0) >= 2 * marks && bytes_for(179) == 2 * words);
#ifdef NEMO_DOT_ROWS
// One bit per group. Both compute threads get the same 16 decisions,
// while PACK keeps reading its own independent activation packets.
static_assert(NEMO_DOT_ROWS == 1 || NEMO_DOT_ROWS == 2);
template <typename Records>
inline uint32_t dot_mask(Records records, uint32_t first, uint32_t groups) {
    uint32_t bits = 0;
    for (uint32_t j = 0; j < 16 && first + j < groups; ++j) {
        const uint32_t n = records[(header + first + j) * stride + 1];
        bits |= uint32_t(n <= 16) << j;
    }
    return bits;
}
#endif
#ifdef NEMO_ACTIVE_ROWS
// Two bits per W1 activation. A zero always requests all four faces.
// The first packet shares the PACK group count's high halfword.
static_assert(NEMO_ACTIVE_ROWS == 1 || NEMO_ACTIVE_ROWS == 2);
template <typename Records>
inline uint32_t pack_mask(Records records, uint32_t first, uint32_t groups) {
    uint32_t bits = 0;
    for (uint32_t j = 0; j < 8 && first + j < groups; ++j) {
        const uint32_t n = records[(header + first + j) * stride + 1];
        const uint32_t code = n > 16 ? 0 : (NEMO_ACTIVE_ROWS == 1 || n > 8 ? 1 : (n > 4 ? 2 : 3));
        bits |= code << (2 * j);
    }
    return bits;
}
#endif
#if NEMO_SHORT_ROUTE >= 3
// A private, aligned 32-byte region in each 68-byte header. The final
// count and replicated watermarks touch only the first nine halfwords.
constexpr uint32_t preview = 16;
static_assert(NEMO_SHORT_ROUTE <= 5 && preview >= marks && preview + 16 <= stride);
template <typename Records>
inline void save_prefix(Records records, uint32_t groups) {
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const auto n = (groups + lanes - 1 - lane) / lanes;
        const uint32_t used = n < NEMO_SHORT_ROUTE ? n : NEMO_SHORT_ROUTE;
        auto local = records + lane * words;
        local[preview] = used;
        for (uint32_t j = 0; j < used; ++j) {
            local[preview + 1 + j] = local[(j + header) * stride];
        }
    }
}
#endif
#else
static_assert(words * 2 == (rows == 1024 ? 18624 : rows == 2048 ? 25856 : rows == 4096 ? 40384 : 69440));
#endif
#endif
static_assert(lanes * words < (1u << 17));
constexpr uint32_t offset(uint32_t group) {
#ifdef NEMO_LANE_BIAS
    const auto phase = group % period;
    const auto lane = phase % lanes;
    const auto local = group / period * (NEMO_LANE_BIAS + (lane == 0)) + phase / lanes;
    return lane * words + (header + local) * stride;
#else
    return group % lanes * words + (header + group / lanes) * stride;
#endif
}

// Each expert receives assignments in increasing (row, route) order.
// Above 65535 their low halfwords wrap once. Save how many are high in
// the six bits above the length. The high suffix may be the whole group.
struct Destinations {
    const uint32_t count, first_high;
    explicit Destinations(uint32_t length) : count(length & 63), first_high(count - (length >> 6)) {}
    inline uint32_t get(uint32_t i, uint32_t low) const { return low + (uint32_t(i >= first_high) << 16); }
};

// The biased lists give lane 0 one extra group per period. The
// planner visits groups in creation order, each consumer in local
// order. For equal lengths, advance by one record on each wrap.
// The final record on a lane starts strictly below the next header.
struct Cursor {
    static_assert(lanes == 3 && capacity / lanes * stride < words);
#ifdef NEMO_LANE_BIAS
    uint32_t group = 0;
    inline uint32_t take() { return offset(group++); }
#else
    uint32_t next = header * stride;
    inline uint32_t take() {
        const uint32_t prev = next;
        next += words;
        if (next >= lanes * words) {
            next -= lanes * words - stride;
        }
        return prev;
    }
#endif
};

#ifdef NEMO_PREFER_LANE
// After a full group, the expert's table entry keeps its record offset.
// Reusing the previous lane improves the odds that the weight still
// occupies one of its two DMA slots. Bound the length difference at
// every step so no prefix puts all the work on a single lane.
struct Affinity {
    static constexpr uint32_t slots = words / stride - header;
    static_assert(rows == prompt_rows::local && slots == prompt_rows::slots && NEMO_PREFER_LANE > 0);
    static_assert(slots * lanes >= capacity && (slots - 1) * lanes < capacity);
    uint32_t used[lanes] = {};

    inline uint32_t take(uint32_t previous) {
        uint32_t lane = used[0] <= used[1] ? 0 : 1;
        lane = used[2] < used[lane] ? 2 : lane;
        if (previous) {
            const uint32_t prior = uint32_t(previous >= words) + uint32_t(previous >= 2 * words);
            if (used[prior] < slots && used[prior] < used[lane] + NEMO_PREFER_LANE) {
                lane = prior;
            }
        }
        return lane * words + (header + used[lane]++) * stride;
    }

    template <typename Records>
    inline void mark(Records records, uint32_t p) const {
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            records[lane * words + p] = used[lane];
        }
    }
};
#endif

// The same global group count and per-panel watermarks precede each
// local list. Release begins only once all copies are visible.
template <typename Records>
inline void replicate_header(Records records) {
    for (uint32_t j = 0; j < marks; ++j) {
        const auto v = records[j];
        records[words + j] = v;
        records[2 * words + j] = v;
    }
}
}  // namespace lane_plan
