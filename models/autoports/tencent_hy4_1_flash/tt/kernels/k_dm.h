// K cores, data movement helpers.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_common.h"

inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint64_t at(uint32_t xy, uint32_t a) { return get_noc_addr(xy & 0xffff, xy >> 16, a); }
inline uint32_t kxy(uint32_t c) { return get_common_arg_val<uint32_t>(A_KXY + c); }
inline uint32_t wxy(uint32_t h, uint32_t part) { return get_common_arg_val<uint32_t>(A_WXY + 2 * h + part); }
inline void wait_count(uint32_t a, uint32_t v) {
    do {
        invalidate_l1_cache();
    } while ((int32_t)(*W(a) - v) < 0);
}
// `len` bytes at `a` to the same address on other K cores: steps j0..j1-1, step j goes to core me - j, so that at every step
// each core receives from a different sender
inline void to_others(const uint32_t* xy, uint32_t me, uint32_t a, uint32_t len, uint32_t j0, uint32_t j1) {
    for (uint32_t j = j0; j < j1; ++j) noc_async_write_one_packet(a, at(xy[(me - j) & (K - 1)], a), len);
}
// the two W cores of a head are neighbours: one multicast serves both
inline uint64_t pair_addr(uint32_t h, uint32_t a) {
    const uint32_t p = wxy(h, 0), q = wxy(h, 1), px = p & 0xffff, py = p >> 16, qx = q & 0xffff, qy = q >> 16;
    const uint32_t x0 = px < qx ? px : qx, x1 = px < qx ? qx : px, y0 = py < qy ? py : qy, y1 = py < qy ? qy : py;
    // the box must run in the NoC's direction, or the multicast wraps round the whole chip
    return noc_index ? get_noc_multicast_addr(x1, y1, x0, y0, a) : get_noc_multicast_addr(x0, y0, x1, y1, a);
}
// o of heads h0..h0+7 from output tiles in L1 (first tile l1d0) to tile columns d0..d0+n-1 at the W cores, tile format
// [B x 32] there: 2 rows of 16 values per tile; after the last tiles of the user the W cores' count goes up by one
inline void send_out(uint32_t h0, uint32_t base, uint32_t dst, uint32_t cnt, uint32_t d0, uint32_t n, uint32_t user, uint32_t l1d0, bool last) {
    for (uint32_t h = h0; h < h0 + H / 2; ++h) {
        const uint64_t w = pair_addr(h, 0);
        uint32_t s = base + OFF_O + l1d0 * 1024 + h * 32, d = dst + d0 * B * 64 + user * 32;
        noc_async_write_multicast_one_packet(s, w | d, 32, 2);
        noc_async_write_one_packet_with_state(s + 512, d + B * 32);  // same command registers: a multicast too
        for (uint32_t t = 1; t < n; ++t) {
            s += 1024;
            d += B * 64;
            noc_async_write_one_packet_with_state(s, d);
            noc_async_write_one_packet_with_state(s + 512, d + B * 32);
        }
        noc_nonposted_writes_acked[noc_index] += 2 * n - 1;  // the second receiver's acknowledgements
        if (last) noc_semaphore_inc_multicast(w | cnt, 1, 2);
    }
}
inline void skip_out(uint32_t h0, uint32_t cnt) {  // inactive row: only the count
    for (uint32_t h = h0; h < h0 + H / 2; ++h) noc_semaphore_inc_multicast(pair_addr(h, cnt), 1, 2);
}
