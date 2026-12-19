// SPDX-License-Identifier: Apache-2.0
#pragma once

// The same NCRISC owns two independent weight rings and lends its
// port to the local activation writer. Tag 1 still belongs to the
// activation handshake. Tags 2 and 3 never share a plane or a slot.
namespace peer_planes {
static_assert(get_compile_time_arg_val(2) == 4096 && MOE_GROUP == 32 && MOE_PACKET_TILES == 4);
static_assert(NEMO_DUAL_EXPERT && NEMO_PEER_READS == 2 && NEMO_LANE_REUSE == 96);
static_assert(NEMO_PEER_PLANES >= 1 && NEMO_PEER_PLANES <= 4);
#if defined(NEMO_PEER_LOW) || defined(NEMO_WEIGHT_LEAD) || defined(NEMO_TRIPLE_QUEUE)
#error "Split credits require two weight slots and one producer for both planes"
#endif
constexpr bool delayed = NEMO_PEER_PLANES >= 2;
constexpr bool lead = NEMO_PEER_PLANES >= 3;
constexpr bool burst = NEMO_PEER_PLANES == 4;

template <uint32_t cb>
inline void issue(uint64_t src) {
    static_assert(cb == 1 || cb == 2);
    constexpr uint32_t bytes = cb == 1 ? 576 : 320;
    constexpr uint32_t tiles = burst ? (cb == 1 ? 24 : 48) : 2 * MOE_PACKET_TILES;
    static_assert(96 % tiles == 0 && bytes * tiles <= 16384);
    noc_async_read_set_trid(cb + 1);
    const auto dst = get_write_ptr(cb);
    for (uint32_t t = 0; t < 96; t += tiles) {
        noc_async_read_one_packet(src + t * bytes, dst + t * bytes, tiles * bytes);
    }
}

template <uint32_t cb, typename Stalls>
inline void release(Stalls& waits) {
    // Also retire hits. Their previous occupant has the same ID two
    // groups back and no intervening write to the same physical slot.
    noc_async_read_barrier_with_trid(cb + 1);
    cb_push_back(cb, cb == 1 ? 128 : 96);
    waits.charge(2);
}

template <typename Stalls>
inline void submit(uint32_t g, uint64_t src, bool fetch, uint32_t peers, Stalls& waits) {
    // UNPACK pops high[g-2] before waiting on low[g-2]. Do not gate
    // this DMA on the second credit or on a pending low[g-1] transfer.
    cb_reserve_back(1, 128);
    waits.charge(0);
    if (fetch) {
        issue<1>(src);
    }
    waits.charge(1);
    if (delayed && g) {
        release<2>(waits);
    }

    // Both credits depend at most on g-2, whose activation and high
    // were published by the previous iteration even in the lead mode.
    // The pending low always retires before we wait for the next credit.
    cb_reserve_back(2, 96);
    waits.charge(0);
    if (fetch) {
        issue<2>(src + 96 * 576);
    }
    waits.charge(1);
    if (peers > 1 && (!lead || g)) {
        peer_reads::assist(peers, g - uint32_t(lead), waits);
    }
    release<1>(waits);
    if constexpr (!delayed) {
        release<2>(waits);
    }
}

template <typename Stalls>
inline void finish(uint32_t groups, uint32_t peers, Stalls& waits) {
    if (delayed && groups) {
        release<2>(waits);
    }
    if (lead && peers > 1 && groups) {
        peer_reads::assist(peers, groups - 1, waits);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
}  // namespace peer_planes
