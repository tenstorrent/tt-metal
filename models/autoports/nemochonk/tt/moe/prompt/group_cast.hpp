// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "lane_tiler.hpp"

// A lane has one tiler, eight W1 producers and eight W2 consumers.
// Each multicast reaches one four-worker column at a common CB0 base.
// Only the local writer advances CB0. Data arrive in virgin slots or
// slots released by an earlier output from every destination.
namespace group_cast {
constexpr uint32_t latent = 24 * 2048, hidden = 32 * 2048, stripe = hidden / 8;
constexpr uint32_t inputs = 4, outputs = 3;
static_assert(inputs * latent == outputs * hidden && outputs * hidden == 196608);
static_assert(noc_mode == DM_DEDICATED_NOC && (NEMO_GROUP_CAST == 1 || NEMO_GROUP_CAST == 2));

template <uint32_t first>
inline void send(uint32_t src, uint32_t dst, uint32_t bytes, uint32_t phase) {
    // The host validates both translated coordinate ranges independently.
    // Alternate first destinations to avoid eight simultaneous arrivals.
    for (uint32_t h = 0; h < 2; ++h) {
        const auto offset = first + 4 * ((phase + h) & 1);
        const auto lo = get_arg_val<uint32_t>(offset);
        const auto hi = get_arg_val<uint32_t>(offset + 3);
        const auto a = noc_index == 0 ? lo : hi;
        const auto b = noc_index == 0 ? hi : lo;
        const auto target = get_noc_multicast_addr(a >> 16, a & 65535, b >> 16, b & 65535, dst);
        noc_async_write_multicast(src, target, bytes, 4);
    }
}

#ifdef MOE_PAYLOAD
static_assert(NEMO_LANE_PLAN == 3 && NEMO_LANE_REUSE == 96 && NEMO_PREFER_LANE == 4);
static_assert((k == 24 || k == 32) && rows == 4096 && MOE_GROUP == 32 && MOE_LANES == 3);
static_assert(NEMO_PAIR_COLUMNS && NEMO_TILIZE_LATENT && MOE_PACK_ROWS && !MOE_ASYNC_NOTIFY);
static_assert(!MOE_ASSEMBLE_UP && !MOE_PAIRS && !MOE_LATENT_PUSH && !MOE_DEFER_SCATTER && !NEMO_TIMING_MASK);
static_assert(!MOE_W1_LAG && !MOE_STAGES && !MOE_READ_MODE && projection::tilers + 56 == 131);
#if defined(NEMO_PEER_READS) || defined(NEMO_LANE_TILER) || defined(NEMO_PUSH_W1) || defined(NEMO_READER_STORE)
#error "Group multicasts own the activation queues, data and credit counters"
#endif

// W1 uses all eight CB24 counters for W2 credits. Put the one tiler
// readiness word after all offsets, links and expert heads in CB31.
static_assert((2 * lane_reuse::slots + 512) * sizeof(uint32_t) <= 8192 - 16);
inline uint32_t ingress() { return get_write_ptr(31) + 8192 - 16; }
inline auto ready() { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ingress()); }
inline uint64_t tiler(uint32_t sem) {
    return remote(get_arg_val<uint32_t>(projection::tilers + 56), get_semaphore(sem));
}
inline void advertise(uint32_t list) {
    noc_semaphore_inc(tiler(lane_tiler::records), list);
    noc_semaphore_inc(tiler(lane_tiler::tiles), get_write_ptr(0));
    noc_semaphore_inc(tiler(lane_tiler::counter), ingress());
    noc_async_atomic_barrier();
}

template <typename List, typename Out, typename Publish, typename Retire>
inline void stream(uint32_t bank, uint32_t groups, List record, const Out& out, Publish publish, Retire retire) {
    // Lag is the number of submitted inputs after the one being sent.
    // W2 cannot ask W1 for the next wrapped slot before crediting it.
    constexpr uint32_t lag = k == 24 ? NEMO_GROUP_CAST : 1;
    static_assert(lag < (k == 24 ? inputs : outputs));
    const auto base = get_write_ptr(0);
    events::Stalls stalls;
    stalls.start();
    for (uint32_t t = 0; t < groups + lag; ++t) {
        if (t < groups) {
            if (t == groups / 4) {
                events::stamp(5);
            }
            if (t == groups / 2) {
                events::stamp(6);
            }
            cb_reserve_back(0, k);
            stalls.charge(0);
            if constexpr (k == 24) {
                noc_semaphore_wait_min(ready(), t + 1);
            } else {
                for (uint32_t c = 0; c < 8; ++c) {
                    noc_semaphore_wait_min(count(c), t + 1);
                }
            }
            stalls.charge(1);
            cb_push_back(0, k);
            stalls.charge(2);
        }
        if (t < lag) {
            continue;
        }
        // PACK completion implies that UNPACK has retired this input.
        // Return exactly the credits the sender will actually consume.
        const uint32_t g = t - lag;
        if constexpr (k == 24) {
            cb_wait_front(16, 4);
            stalls.charge(4);
            if (g + inputs < groups) {
                noc_semaphore_inc(tiler(lane_tiler::credits + bank), 1);
            }
            if (g >= outputs) {
                for (uint32_t c = 0; c < 8; ++c) {
                    noc_semaphore_wait_min(count(c), g + 1 - outputs);
                }
            }
            stalls.charge(3);
            send<4>(get_read_ptr(16), base + (g % outputs) * hidden + bank * stripe, stripe, bank);
            noc_async_write_barrier();
            cb_pop_front(16, 4);
            publish(4, 0, bank);  // drains both the credit and the arrivals
        } else {
            cb_wait_front(17, 3);
            stalls.charge(4);
            if (g + outputs < groups) {
                publish(4, 0, bank);
            }
            stalls.charge(3);
            const auto entry = record(g);
            const auto n = entry[1];
            const auto src = get_read_ptr(17);
            for (uint32_t i = 0; i < n; ++i) {
                const auto dst = out.get_noc_addr(entry[2 + i]) + 192 * bank;
                noc_async_write_one_packet(src + i * 192, dst, 192);
            }
            retire(g);  // drains scatter writes before releasing any sum
        }
        stalls.charge(5);
    }
    stalls.finish(groups);
}
#endif
}  // namespace group_cast
