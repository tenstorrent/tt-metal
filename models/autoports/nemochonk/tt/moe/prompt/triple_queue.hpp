// SPDX-License-Identifier: Apache-2.0
#pragma once

// The third physical slot allows an independent request for group g+1
// while g still owns each CB's write pointer. Group g-1 is published
// before this reservation and can complete without any more requests.
namespace triple_queue {
static_assert(NEMO_TRIPLE_QUEUE >= 1 && NEMO_TRIPLE_QUEUE <= 3);
static_assert(NEMO_PEER_READS == 2 && NEMO_LANE_REUSE == 96 && NEMO_LANE_PLAN == 3);
static_assert(get_compile_time_arg_val(2) == 4096 && MOE_GROUP == 32 && NEMO_DUAL_EXPERT);
constexpr bool ahead = NEMO_TRIPLE_QUEUE >= 2;
constexpr bool high_first = NEMO_TRIPLE_QUEUE == 3;
constexpr uint32_t tiles = 96;
constexpr uint32_t packet = 2 * MOE_PACKET_TILES;
static_assert(tiles % packet == 0 && packet * 576 <= 16384);

constexpr uint32_t tag(uint32_t i) { return 2 + (i & 1); }  // Peer transfers use tag 1.

template <uint32_t cb, uint32_t bytes>
inline uint32_t reserve(uint32_t i) {
    const bool pending = ahead && i;
    cb_reserve_back(cb, pending ? 2 * tiles : tiles);
    const auto base = get_write_ptr(cb);
    constexpr uint32_t span = tiles * bytes;
    return !pending ? base : (i % 3 ? base + span : base - 2 * span);
}

template <uint32_t bytes>
inline void issue(uint64_t src, uint32_t dst) {
    for (uint32_t t = 0; t < tiles; t += packet) {
        noc_async_read_one_packet(src + t * bytes, dst + t * bytes, packet * bytes);
    }
}

template <typename Stalls>
inline void release(uint32_t g, Stalls& waits) {
    // On a hit neither plane was overwritten. The preceding holder of
    // this tag was retired two groups ago, so the same wait is valid.
    if constexpr (ahead) {
        noc_async_read_barrier_with_trid(tag(g));
    } else {
        noc_async_read_barrier();
    }
    cb_push_back(1, tiles);
    cb_push_back(2, tiles);
    waits.charge(2);
}

template <typename Stalls>
inline void submit(uint32_t i, uint64_t src, bool fetch, uint32_t peers, Stalls& waits) {
    const auto high = reserve<1, 576>(i);
    const auto low = reserve<2, 320>(i);
    waits.charge(0);
    if constexpr (ahead) {
        noc_async_read_set_trid(tag(i));
    }
    if (fetch) {
        issue<576>(src, high);
    }
    if constexpr (high_first) {
        if (i && peers > 1) {
            waits.charge(1);
            peer_reads::assist(peers, i - 1, waits);
            noc_async_read_set_trid(tag(i));
        }
    }
    if (fetch) {
        issue<320>(src + tiles * 576, low);
    }
    waits.charge(1);
    if (!ahead || i) {
        const uint32_t g = ahead ? i - 1 : i;
        if (!high_first && peers > 1) {
            peer_reads::assist(peers, g, waits);
        }
        release(g, waits);
    }
}

template <typename Stalls>
inline void finish(uint32_t groups, uint32_t peers, Stalls& waits) {
    if constexpr (ahead) {
        if (groups) {
            if (peers > 1) {
                peer_reads::assist(peers, groups - 1, waits);
            }
            release(groups - 1, waits);
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
    }
}
}  // namespace triple_queue
