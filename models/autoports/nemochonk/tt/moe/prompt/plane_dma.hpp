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
#ifdef NEMO_COMPACT_DMA
static_assert(NEMO_PLANE_ISSUE == 2 && (NEMO_COMPACT_DMA == 1 || NEMO_COMPACT_DMA == 2));
constexpr uint32_t high_pages = 96;
#else
constexpr uint32_t high_pages = 128;
#endif

inline void start() {
    if constexpr (overlap) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    }
}

#if NEMO_COMPACT_DMA == 2
// The previous group is in flight and unpublished. Reserve both it
// and this group before issuing one slot beyond the current write
// pointer. Three slots suffice because g-2 has already been published.
template <uint32_t cb, uint32_t tile, typename Stalls>
inline void queue(uint32_t group, uint64_t src, Stalls& waits) {
    static_assert(cb == 1 || cb == 2);
    constexpr uint32_t span = 96 * tile;
    const auto tag = cb + 2 * (group & 1);
    cb_reserve_back(cb, group ? 192 : 96);
    const auto head = get_write_ptr(cb);
    const auto dst = group == 0 ? head : (group % 3 ? head + span : head - 2 * span);
    waits.charge(0);
    noc_async_read_set_trid(tag);
    for (uint32_t t = 0; t < 96; t += high_tiles) {
        noc_async_read_one_packet(src + t * tile, dst + t * tile, high_tiles * tile);
    }
    waits.charge(1);
    if (group) {
        noc_async_read_barrier_with_trid(cb + 2 * ((group - 1) & 1));
        cb_push_back(cb, 96);
    }
    waits.charge(2);
}
#endif

#ifdef NEMO_SHORT_BURST
// Each expert spans 21 contiguous 4096 B blocks per bank. Use the
// same dual-plane pages, splitting only the block at the plane seam.
static_assert(NEMO_SHORT_ROUTE == 5 && NEMO_COMPACT_DMA == 1 && NEMO_PLANE_ISSUE == 2);
template <uint32_t tile>
inline void burst(uint64_t src, uint32_t dst) {
    constexpr uint32_t block = NEMO_SHORT_BURST * 1024;
    constexpr uint32_t lead = tile == 320 ? 2048 : 0;
    constexpr uint32_t bytes = tile * 96;
    constexpr uint32_t tail = (bytes - lead) % block;
    static_assert(block <= 16384 && block % 2048 == 0 && (tile == 320 || tile == 576));
    if constexpr (lead) {
        noc_async_read_one_packet(src, dst, lead);
    }
    for (uint32_t t = lead; t < bytes - tail; t += block) {
        noc_async_read_one_packet(src + t, dst + t, block);
    }
    if constexpr (tail) {
        noc_async_read_one_packet(src + bytes - tail, dst + bytes - tail, tail);
    }
}
#endif

template <typename Stalls>
inline void submit(uint32_t group, uint64_t src, bool fetch, Stalls& waits) {
#if NEMO_COMPACT_DMA == 2
    // T128 has no plane reuse. Both queues advance in group order.
    (void)fetch;
    queue<1, 576>(group, src, waits);
    queue<2, 320>(group, src + 96 * 576, waits);
#else
    cb_reserve_back(1, high_pages);
    if constexpr (!overlap) {
        cb_reserve_back(2, 96);
    }
    waits.charge(0);
    if (fetch) {
        if constexpr (overlap) {
            noc_async_read_set_trid(1);
        }
#ifdef NEMO_SHORT_BURST
        burst<576>(src, get_write_ptr(1));
#else
        for (uint32_t t = 0; t < 96; t += high_tiles) {
            noc_async_read_one_packet(src + t * 576, get_write_ptr(1) + t * 576, high_tiles * 576);
        }
#endif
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
#ifdef NEMO_SHORT_BURST
        burst<320>(src + 96 * 576, get_write_ptr(2));
#else
        for (uint32_t t = 0; t < 96; t += low_tiles) {
            noc_async_read_one_packet(src + 96 * 576 + t * 320, get_write_ptr(2) + t * 320, low_tiles * 320);
        }
#endif
    }
    waits.charge(1);
    if constexpr (overlap) {
        noc_async_read_barrier_with_trid(1);
        cb_push_back(1, high_pages);
    } else {
        noc_async_read_barrier();
        cb_push_back(1, high_pages);
        cb_push_back(2, 96);
    }
    waits.charge(2);
#endif
}

template <typename Stalls>
inline void finish(uint32_t groups, Stalls& waits) {
    if constexpr (overlap) {
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
        if (groups) {
#if NEMO_COMPACT_DMA == 2
            cb_push_back(1, high_pages);
#endif
            cb_push_back(2, 96);
        }
        waits.charge(2);
    }
}
}  // namespace plane_dma
