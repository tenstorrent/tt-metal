// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "noc.hpp"

namespace dsa {
static_assert(N == 16 && GROUPS == 4 && HEADS == 16 && rounds(16) == 1);

// Sem 4 on the DSA workers last reached 2 (0 for the leader) before QK. From
// then until return it is a local BRISC -> NCRISC -> BRISC handshake.
// BRISC owns all CB credits. The only round starts every CB at its base.
// Keep PROBS and PV pinned until the partner's last packet has drained.
inline void advance_duplex(uint32_t stage) { noc_semaphore_set(words(get_semaphore(4)), stage); }

template <bool weighted, uint32_t first>
inline void scatter_heads(uint32_t id) {
    static_assert(first == 0 || first == 8);
    const auto base = get_read_ptr(weighted ? PV : PROBS);
    const auto dst = get_write_ptr(weighted ? PARTIALS : P);
    for (uint32_t i = 0; i < 8; ++i) {
        const auto peer_id = first + ((i + id) & 7);
        if constexpr (!weighted) {
            // Two 32 B faces from each of the destination's four stripes.
            const auto src = base + peer_id * 256;
            const auto out = dst + id * 32;
            noc_async_write_one_packet_set_state(at(peer(peer_id), out), 32);
#pragma GCC unroll 4
            for (uint32_t lane = 0; lane < GROUPS; ++lane) {
                noc_async_write_one_packet_with_state(src + 64 * lane, out + 2048 * lane);
                noc_async_write_one_packet_with_state(src + 64 * lane + 32, out + 2048 * lane + 512);
            }
        } else {
            // One destination handles two adjacent quartets at one
            // column. Retain the exact grouping of eight stripes per tile.
            const auto src = base + (peer_id % 8) * 2048 + (peer_id / 8) * 256;
            const auto out = dst + id * 1024;
            noc_async_write_one_packet_set_state(at(peer(peer_id), out), 128);
            for (uint32_t lane = 0; lane < GROUPS; ++lane) {
#pragma GCC unroll 2
                for (uint32_t q = 0; q < 2; ++q) {
                    const auto a = src + lane * 16384 + q * 128;
                    const auto b = out + lane * 128 + q * 16384;
                    noc_async_write_one_packet_with_state(a, b);
                    noc_async_write_one_packet_with_state(a + 512, b + 512);
                }
            }
        }
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 8; ++i) {
        signal(peer(first + i), weighted ? 7 : 6);
    }
    noc_async_atomic_barrier();
}
}  // namespace dsa
