// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace plane_dma {
#ifdef NEMO_SHORT_BURST
// Each expert spans 21 contiguous 4096 B blocks per bank. Use the
// same dual-plane pages, splitting only the block at the plane seam.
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

#ifdef NEMO_HANDOFF_CB
static_assert(NEMO_HANDOFF_CB == 1 || NEMO_HANDOFF_CB == 2);
#endif
#if defined(NEMO_HANDOFF_CB) || defined(NEMO_PEER_LOW)
template <uint32_t cb>
inline void issue(uint64_t expert) {
    static_assert(cb == 1 || cb == 2);
    constexpr uint32_t tile = cb == 1 ? 576 : 320;
    const uint64_t src = expert + (cb == 1 ? 0 : 96 * 576);
#ifdef NEMO_SHORT_BURST
    burst<tile>(src, get_write_ptr(cb));
#else
    for (uint32_t t = 0; t < 96; t += 8) {
        noc_async_read_one_packet(src + t * tile, get_write_ptr(cb) + t * tile, 8 * tile);
    }
#endif
}
#endif
}  // namespace plane_dma
