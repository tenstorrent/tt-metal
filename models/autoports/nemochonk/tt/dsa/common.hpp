// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace dsa {
constexpr uint32_t Q_RM = 20, KV_RM = 21, Q = 22, KV = 23, SCORES = 24;
constexpr uint32_t LOGITS = 25, ONES = 26, MAXIMUM = 27, EXP = 28, INV_SUM = 29;
constexpr uint32_t PROBS = 30, P = 31, PV = 32, PARTIALS = 33, COMBINE = 34, OUT = 35;
constexpr uint32_t INFO = 36, SCRATCH = 37;
constexpr uint32_t IQ_RM = 38, IK_RM = 39, IQ = 40, IK = 41, RANK_SCORE = 42, RADIX = 43, SELECTED = 44;
// A group owns one user at a time. Each physical worker executes
// GROUPS adjacent logical stripes of the same 64-way B1 decomposition.
#ifdef PARALLEL_USERS
constexpr uint32_t GROUPS = 4;
#else
constexpr uint32_t GROUPS = 1;
#endif
constexpr uint32_t N = 64 / GROUPS, TOPK = 2048;
constexpr uint32_t ROWS = 32 * GROUPS;
constexpr uint32_t TP_BUFFER = 49, TP_RANK = 12, TP_READY = 13, TP_ARRIVED = 14;
#ifdef DSA_OWNER_HEADS
constexpr uint32_t HEADS = 16, COMBINATIONS = 2;
constexpr uint32_t rounds(uint32_t batch) { return batch / (4 * GROUPS); }
constexpr bool combines(uint32_t id) { return id < 16; }
#else
constexpr uint32_t HEADS = 4, COMBINATIONS = 1;
constexpr uint32_t rounds(uint32_t batch) { return batch / GROUPS; }
constexpr bool combines(uint32_t id) { return 4 <= id && id < 12; }
#endif
constexpr uint32_t TP_MINIMUM = 65536;

constexpr uint32_t boundary(uint32_t count, uint32_t rank) {
    return rank == 4 ? count : ((count + 31) / 32 * rank / 4) * 32;
}

#ifdef NEMO_TP_BALANCE
// Relative page counts at 8192 pages per rank. The 1M warm8 profile
// separates NoC0 VC1 (114), NoC1 VC1 (142), and NoC0 VC0/2 (149).
// The late query groups get shorter stripes (123 and 133).
static_assert(N == 64 && (NEMO_TP_BALANCE == 3 || NEMO_TP_BALANCE == 4));
struct HistoryCuts {
    uint16_t pages[N + 1] = {};
    constexpr HistoryCuts() {
        constexpr uint8_t weights[N] = {142, 114, 142, 114, 142, 114, 142, 114, 142, 114, 142, 149, 114, 142, 114, 149,
                                        142, 114, 142, 114, 142, 149, 142, 114, 142, 114, 114, 149, 142, 114, 142, 114,
                                        142, 114, 142, 114, 149, 114, 142, 114, 114, 123, 114, 123, 114, 123, 133, 123,
                                        114, 123, 114, 123, 114, 123, 114, 114, 142, 114, 149, 142, 114, 123, 149, 142};
        uint32_t sum = 0;
        for (uint32_t i = 0; i < N; ++i) {
            sum += weights[i] * NEMO_TP_BALANCE + 128 * (4 - NEMO_TP_BALANCE);
            pages[i + 1] = (sum + 2) / 4;
        }
    }
};
constexpr HistoryCuts history_cuts;
static_assert(history_cuts.pages[N] == 8192);
constexpr uint32_t history_capacity() {
    uint32_t largest = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t delta = history_cuts.pages[i + 1] - history_cuts.pages[i];
        if (delta > largest) {
            largest = delta;
        }
    }
    // A padded rank can have 8200 pages. Rounding the endpoints of a
    // contiguous interval down increases its length by less than one page.
    return ((largest * 8200 + 8191) / 8192) * 32;
}
#endif

// Split only on 32-token boundaries. Ties are ordered by worker, then by position.
constexpr uint32_t stripe_start(uint32_t count, uint32_t id) {
#ifdef NEMO_TP_BALANCE
    // Each TP rank sees its own count. Leave short replicated and
    // sharded scans and the final 8192-entry merge unchanged.
    if (count >= 131072) {
        return ((count + 31) / 32 * history_cuts.pages[id] / 8192) * 32;
    }
#endif
    return ((count + 31) / 32 * id / N) * 32;
}
constexpr uint32_t stripe_tiles(uint32_t count, uint32_t id) {
    return (stripe_start(count, id + 1) - stripe_start(count, id)) / 32;
}
struct HistoryStripe {
    uint32_t first, tiles;
};

constexpr HistoryStripe history_stripe(uint32_t count, uint32_t rank, uint32_t id) {
    const uint32_t start = boundary(count, rank);
    const uint32_t span = boundary(count, rank + 1) - start;
    return {start + stripe_start(span, id), stripe_tiles(span, id)};
}
}  // namespace dsa
