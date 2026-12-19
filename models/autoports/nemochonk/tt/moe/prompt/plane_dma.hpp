// SPDX-License-Identifier: Apache-2.0
#pragma once

// The two projection operands use separate CBs with independent credits.
// A worker may start high[g] as soon as high[g-2] has been consumed.
// Publishing low[g-1] only after this issue is safe. Neither that low
// operand nor high[g-1] is needed to release the older high[g-2] slot.
namespace plane_dma {
static_assert(NEMO_PLANE_ISSUE >= 1 && NEMO_PLANE_ISSUE <= 3 && noc_mode == DM_DEDICATED_NOC);
constexpr bool coalesce = NEMO_PLANE_ISSUE & 1;
constexpr bool overlap = NEMO_PLANE_ISSUE & 2;
constexpr uint32_t high_tiles = coalesce ? 24 : 2 * MOE_PACKET_TILES;
constexpr uint32_t low_tiles = coalesce ? 48 : 2 * MOE_PACKET_TILES;
static_assert(96 % high_tiles == 0 && high_tiles * 576 <= 16384);
static_assert(96 % low_tiles == 0 && low_tiles * 320 <= 16384);

inline void start() {
    if constexpr (overlap) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    }
}

template <typename Stalls>
inline void submit(uint32_t group, uint64_t src, bool fetch, Stalls& waits) {
    cb_reserve_back(1, 128);
    if constexpr (!overlap) {
        cb_reserve_back(2, 96);
    }
    waits.charge(0);
    if (fetch) {
        if constexpr (overlap) {
            noc_async_read_set_trid(1);
        }
        for (uint32_t t = 0; t < 96; t += high_tiles) {
            noc_async_read_one_packet(src + t * 576, get_write_ptr(1) + t * 576, high_tiles * 576);
        }
    }
    if constexpr (overlap) {
        waits.charge(1);
        if (group) {
            noc_async_read_barrier_with_trid(2);
            cb_push_back(2, 96);
        }
        waits.charge(2);
        cb_reserve_back(2, 96);
        waits.charge(0);
    }
    if (fetch) {
        if constexpr (overlap) {
            noc_async_read_set_trid(2);
        }
        for (uint32_t t = 0; t < 96; t += low_tiles) {
            noc_async_read_one_packet(src + 96 * 576 + t * 320, get_write_ptr(2) + t * 320, low_tiles * 320);
        }
    }
    waits.charge(1);
    if constexpr (overlap) {
        noc_async_read_barrier_with_trid(1);
        cb_push_back(1, 128);
    } else {
        noc_async_read_barrier();
        cb_push_back(1, 128);
        cb_push_back(2, 96);
    }
    waits.charge(2);
}

template <typename Stalls>
inline void finish(uint32_t groups, Stalls& waits) {
    if constexpr (overlap) {
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
        if (groups) {
            cb_push_back(2, 96);
        }
        waits.charge(2);
    }
}
}  // namespace plane_dma
