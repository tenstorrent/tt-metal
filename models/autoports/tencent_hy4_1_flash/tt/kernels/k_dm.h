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
// a tile slot of this core to the same address on the other K cores, nearest consumer first: core c takes its tiles in the
// order c, c + 1, ..., so step j of every sender lands on a different core
inline void to_all(uint32_t me, uint32_t a, uint32_t len) {
    for (uint32_t j = 1; j < K; ++j) noc_async_write_one_packet(a, at(kxy((me - j) & (K - 1)), a), len);
}
// output tiles to the W cores that hold part `part` of each head: rows of 16 values, tile format [B x 32] at the receiver
inline void send_out(uint32_t part, uint32_t base, uint32_t dst, uint32_t cnt, uint32_t d0, uint32_t n, uint32_t user, uint32_t l1d0, bool last) {
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t xy = wxy(h, part);
        noc_async_write_one_packet_set_state(at(xy, 0), 32);
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t s = base + OFF_O + (l1d0 + t) * 1024 + h * 32, d = dst + (d0 + t) * B * 64 + user * 32;
            noc_async_write_one_packet_with_state(s, d);
            noc_async_write_one_packet_with_state(s + 512, d + B * 32);
        }
        if (last) noc_semaphore_inc(at(xy, cnt), 1);
    }
}
