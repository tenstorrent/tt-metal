// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_prompt_plan.hpp"

namespace prompt_moe {
// Tokens range from 0 to 1023. Their row offsets in a stack of
// face-major tiles fit in the original 16-bit slot alongside each gate.
inline uint32_t token_field(uint32_t token) {
#ifdef ROW_OFFSETS
    static_assert(blocks * 1024 * 2 <= 65536);
    return offset(token) * 2;
#else
    return token;
#endif
}
template <uint32_t bytes>
inline uint32_t row_bytes(uint32_t entry) {
#ifdef ROW_OFFSETS
    return (entry >> 16) * (bytes / 2);
#else
    return offset(entry >> 16) * bytes;
#endif
}
#if DENSE_TILES & 1
// The per-expert token list is strictly increasing. Equal aligned
// endpoints 31 rows apart imply one complete tile in the source order.
inline bool contiguous_tile(Words entries, uint32_t n) {
    if (n != 32) {
        return false;
    }
    const uint32_t first = entries[0] >> 16;
#ifdef ROW_OFFSETS
    return !(first & 2047) && ((entries[31] >> 16) == first + 2 * offset(31));
#else
    return !(first & 31) && ((entries[31] >> 16) == first + 31);
#endif
}
#endif
template <uint32_t bytes, bool scatter, bool defer = false>
inline void move_rows(Words plan, uint32_t record, uint32_t src, uint32_t dst) {
#ifdef ABLATE_EXPERT
    if (get_arg_val<uint32_t>(19) & (8 | (bytes == 2 ? 64 : 128))) {
        return;
    }
#endif
    const uint32_t n = (record >> 16) & 255;
    auto entries = plan + (record & 65535);
#if DENSE_TILES & 1
    if (contiguous_tile(entries, n)) {
        const uint32_t delta = row_bytes<bytes>(entries[0]);
        noc_async_read(get_noc_addr(src + (scatter ? 0 : delta)), dst + (scatter ? delta : 0), bytes * 1024);
        if constexpr (!defer) {
            noc_async_read_barrier();
        }
        return;
    }
#endif
#if LOCAL_MOVES & 1
    noc_async_read_one_packet_set_state(get_noc_addr(0), 16 * bytes);
#endif
#if ROW_OFFSETS == 3
#pragma GCC unroll 4
#endif
    for (uint32_t r = 0; r < n; r++) {
        const auto address = row_bytes<bytes>(entries[r]);
        const auto packed = (r + (r & 16)) * (16 * bytes);
        const auto from = src + (scatter ? packed : address);
        const auto to = dst + (scatter ? address : packed);
#if LOCAL_MOVES & 1
#if ROW_OFFSETS >= 2
        noc_async_read_one_packet_with_state<false>(from, to);
        noc_async_read_one_packet_with_state<false>(from + 256 * bytes, to + 256 * bytes);
#else
        noc_async_read_one_packet_with_state(from, to);
        noc_async_read_one_packet_with_state(from + 256 * bytes, to + 256 * bytes);
#endif
#else
        noc_async_read(get_noc_addr(from), to, 16 * bytes);
        noc_async_read(get_noc_addr(from + 256 * bytes), to + 256 * bytes, 16 * bytes);
#endif
    }
#if ROW_OFFSETS >= 2
    noc_async_read_inc_num_issued(n * 2);
#endif
    if constexpr (!defer) {
        noc_async_read_barrier();
    }
}

#ifdef READER_GATHER
// CB50 stays live from router normalization until the last projection.
// The writer publishes the plan after the final normalization barrier.
// Publish a fixed six-tile slot even on a short final wave. Contiguous
// source tiles bypass staging on both processors.
inline void prepare_inputs(Words plan, uint32_t begin) {
    const uint32_t n = plan[0] - begin > 6 ? 6 : plan[0] - begin;
    cb_reserve_back(22, 6);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t record = plan[begin + j + 1];
        if (!contiguous_tile(plan + (record & 65535), (record >> 16) & 255)) {
            move_rows<2, false, true>(plan, record, get_read_ptr(50), get_write_ptr(22) + j * 2048);
#ifdef READER_LOW
            // The high plane's six-tile CB publishes and retires
            // both gathers. Neither producer can lap the consumer.
            move_rows<2, false, true>(plan, record, get_read_ptr(61), get_write_ptr(58) + j * 2048);
#endif
        }
    }
    noc_async_read_barrier();
    cb_push_back(22, 6);
}
#endif
}  // namespace prompt_moe
