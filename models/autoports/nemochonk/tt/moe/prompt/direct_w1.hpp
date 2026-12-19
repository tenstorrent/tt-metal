// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace direct_w1 {
constexpr uint32_t ahead = NEMO_PUSH_W1;
constexpr uint32_t slots = 3, stripe = 8192;
static_assert(ahead == 1 || ahead == 2);
static_assert(noc_mode == DM_DEDICATED_NOC && MOE_LANES == 3 && MOE_GROUP == 32 && lead == 8);
static_assert((k == 24 || k == 32) && rows == 4096 && ring == 24 && latent_ring == 32 && NEMO_TILIZE_LATENT);
static_assert(MOE_PAYLOAD && NEMO_LANE_REUSE == 96 && NEMO_LANE_PLAN == 3 && NEMO_PREFER_LANE == 4);
static_assert(!MOE_ASSEMBLE_UP && !MOE_PAIRS && !MOE_LATENT_PUSH && !MOE_DEFER_SCATTER && !NEMO_TIMING_MASK);
static_assert(!MOE_ASYNC_NOTIFY);
#if defined(NEMO_PEER_READS) || defined(NEMO_GROUP_BATCH) || defined(NEMO_OVERLAP_SCATTER) || defined(NEMO_FEED)
#error "W1 push owns the activation queues and peer counters"
#endif

// CB31 is common across the 56 workers. Preserve the lane plan scratch.
// Each W2 sends its initial CB0 address once to each W1 in its lane.
// W1 clears these words before acknowledging the planner barrier.
constexpr uint32_t offset = 8192 - 128;
static_assert(lane_reuse::slots == 592 && (2 * lane_reuse::slots + 512) * sizeof(uint32_t) <= offset);
inline uint32_t word(uint32_t bank) { return get_write_ptr(31) + offset + bank * 16; }
inline auto base(uint32_t bank) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(word(bank)); }
inline void reset() {
    for (uint32_t c = 0; c < 8; ++c) {
        noc_semaphore_set(base(c), 0);
    }
}
inline void advertise(uint32_t bank) {
    for (uint32_t c = 0; c < 8; ++c) {
        noc_semaphore_inc(remote(get_arg_val<uint32_t>(4 + c), word(bank)), get_write_ptr(0));
    }
}

// W2 has pushed input j. Before it signals latent j+8, ensure UNPACK
// has retired j+ahead-3. All reserve, push and pop operations
// use a 32-page group. The 64-page free-space probe never
// changes a pointer. It only waits on j-1, whose latent is ready.
inline void reserve_next(uint32_t j, uint32_t groups) {
    if (j + 1 < groups) {
        cb_reserve_back(0, 32);
        if (ahead == 2 && j && j + 2 < groups) {
            while (!cb_pages_reservable_at_back(0, 64)) {
                invalidate_l1_cache();
            }
        }
    }
}

// The eight seeds and iteration zero publish min(groups,9) latents.
// From j=1 onward the counter also credits W1 group j+ahead. Continue
// that count after the final real latent. No extra tile is pushed.
constexpr bool tail_credit(uint32_t j, uint32_t groups) {
    return groups > slots && j > 0 && j + lead >= groups && j + ahead < groups;
}
constexpr uint32_t credit(uint32_t g, uint32_t groups) { return (groups < lead + 1 ? groups : lead + 1) + g - ahead; }

// W1 owns one disjoint four-tile stripe on each W2. The three initial
// slots are free after the planner. A wrapped slot requires a separate
// credit from each receiver, even if another receiver is far ahead.
inline void send(uint32_t bank, uint32_t g, uint32_t groups) {
    const auto src = get_read_ptr(16);
    const auto dst = (g % slots * 8 + bank) * stripe;
    for (uint32_t j = 0; j < 8; ++j) {
        const auto c = (j + bank) % 8;
        if (!g) {
            noc_semaphore_wait_min(base(c), 1);
        }
        if (g >= slots) {
            noc_semaphore_wait_min(count(c), credit(g, groups));
        }
        noc_async_write_one_packet(src, remote(get_arg_val<uint32_t>(4 + c), *base(c) + dst), stripe);
    }
}
}  // namespace direct_w1
