// data-movement helpers of the DSA kernels
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_map.h"
namespace dsa {
inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(DSA_ARG0 + i); }
inline uint64_t at(uint32_t xy, uint32_t a) { return get_noc_addr(xy & 0xFF, xy >> 8 & 0xFF, a); }
inline uint64_t kat(uint32_t c, uint32_t a) { return at(arg(A_KXY + c), a); }
inline bool reached(uint32_t a, uint32_t v) { return (int32_t)(*W(a) - v) >= 0; }
inline bool gave_up([[maybe_unused]] uint32_t t0, [[maybe_unused]] uint32_t a, [[maybe_unused]] uint32_t v) {
#ifdef DEC_BAIL
#ifdef COMPILE_FOR_BRISC
    volatile tt_l1_ptr uint32_t* k = W(arg(A_B) - DBLK + D_STUCK);
#else
    volatile tt_l1_ptr uint32_t* k = W(arg(A_B) - DBLK + D_STUCK + 16);
#endif
    if (get_timestamp_32b() - t0 > DEC_BAIL || k[0]) {
        if (k[0] == 0) { k[1] = v; k[2] = *W(a); k[0] = a; }
        return true;
    }
#endif
    return false;
}
__attribute__((noinline)) inline void wait_for(uint32_t a, uint32_t v) {
    const uint32_t t0 = get_timestamp_32b();
    do { invalidate_l1_cache(); } while (!reached(a, v) && !gave_up(t0, a, v));
}
inline void take(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
// A count may overtake the data written just before it (they leave from different command buffers): first let the data leave
inline void count_behind(uint64_t a) {
    noc_async_writes_flushed();
    noc_semaphore_inc(a, 1);
}
inline uint32_t groups_of(uint32_t own, uint32_t chip) { return (own + 3 - chip) >> 2; }  // groups < own with g % 4 == chip
// before a linked train: every other command of this RISC has gone out, so that none is asked for while the train is open
inline void quiet() {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_reg_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
}
// to the same address on all K cores: data, then `flag` = v (from `fsrc`, a word of this RISC). self: this core is in box 1. hdr: 16 B that
// go to their own address in front of the data, in the same linked train: a multicast must not start on routers where another one that it is
// not linked to is still under way (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE; table: multicasts.md)
// one copy of the longer helpers: sliding-window and sparse kernels together must fit the kernel buffer
#define D_ONCE __attribute__((noinline, noclone))
D_ONCE inline void to_k(uint32_t src, uint32_t dst, uint32_t len, uint32_t flag, uint32_t v, uint32_t fsrc, bool self, uint32_t hdr = 0) {
    noc_async_writes_flushed();
    *W(fsrc) = v;
    (void)*W(fsrc);
    quiet();
    for (uint32_t b = 0; b < 2; ++b) {
        const uint32_t x = arg(A_BOX + b), x0 = x & 0xFF, y0 = x >> 8 & 0xFF, x1 = x >> 16 & 0xFF, y1 = x >> 24, n = b ? 8 : 16;
        const uint64_t box = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0) : get_noc_multicast_addr(x1, y1, x0, y0, 0);
        if (b && self) {
            if (hdr) noc_async_write_multicast_loopback_src(hdr, box | hdr, 16, n, true);
            if (len) noc_async_write_multicast_loopback_src(src, box | dst, len, n, true);
            noc_async_write_multicast_loopback_src(fsrc, box | flag, 4, n, false);
        } else {
            if (hdr) noc_async_write_multicast(hdr, box | hdr, 16, n, true);
            for (uint32_t o = 0; o < len; o += 16384) noc_async_write_multicast(src + o, box | (dst + o), len - o < 16384 ? len - o : 16384, n, true);
            noc_async_write_multicast(fsrc, box | flag, 4, n, false);
        }
    }
    noc_async_writes_flushed();
}
// ---- the units: read the selected groups of 4 tokens into tiles, pass the tiles to the column cores
struct Units {
    uint32_t B, me, half, done, lat, seq;  // half 0: slots 0-3 of a unit (DM a), 1: slots 4-7 (DM b)
    // group G (block * 16 + slot in block): 36 pieces of 128 B = [4 tokens x 16 values]
    D_ONCE void read(uint32_t G, uint32_t s) const {
        const uint32_t u = B + UNITS + (s >> 3) / K * UNIT + (s >> 2 & 1) * 1024 + (s & 3) * 128;
        const uint64_t a = get_noc_addr_from_bank_id<true>(G & 7, lat + (G >> 3) * GROUP);
        noc_async_read_one_packet_set_state(a, 128);
        uint32_t src = (uint32_t)a, d = u;
        for (uint32_t t = 0; t < 18; ++t) {
            noc_async_read_one_packet_with_state(src, d);
            noc_async_read_one_packet_with_state(src + 128, d + 512);
            src += 256;
            d += TS;
        }
    }
    inline void own_row(uint32_t s, uint32_t r) const {  // the new token's row into its group
        const uint32_t u = B + UNITS + (s >> 3) / K * UNIT + (s >> 2 & 1) * 1024 + ((s & 3) * 4 + r) * 32;
        wait_for(B + C_ROW, seq);
        for (uint32_t i = 0; i < PIECES; ++i) {
            volatile tt_l1_ptr uint32_t *d = W(u + (i >> 1) * TS + (i & 1) * 512), *x = W(B + ROW + i * 32);
            for (uint32_t w = 0; w < 8; ++w) d[w] = x[w];
        }
    }
    void run(uint32_t pos, bool mine, uint32_t other) {
        wait_for(B + C_L1, seq);
        const uint32_t n1 = *W(B + HDR1);
        uint32_t k;
        auto part = [&](uint32_t u, uint32_t a, uint32_t b) {  // slots a..b-1 that are in my half of unit u
            for (uint32_t s = u * 8 + half * 4; s < u * 8 + half * 4 + 4; ++s) {
                if (s >= a && s < b) read(*W(B + LST + 4 * s), s);
            }
        };
        for (k = 0; k < 3; ++k) part(me + k * K, 0, n1);
        wait_for(B + C_L2, seq);
        const uint32_t m = *W(B + HDR2), U = (m + 7) >> 3;
        for (k = 0; k < 3; ++k) part(me + k * K, n1, m);
        noc_async_read_barrier();
        if (mine && ((m - 1) >> 3) % K == me && ((m - 1) >> 2 & 1) == half) own_row(m - 1, pos & 3);
        *W(B + done) = seq;
        wait_for(B + other, seq);
        wait_for(B + C_QI, seq);  // every core is done with the item before: the tiles there may be overwritten
        for (uint32_t u = me; u < U; u += K) {
            const uint32_t a = B + UNITS + u / K * UNIT;
            for (uint32_t t = half * 8; t < half * 8 + 8; ++t) {
                *W(a + t * TS + 2048) = seq;
                noc_async_write_one_packet(a + t * TS, kat(t, B + LIN + u * TS), 2064);
            }
        }
        noc_async_writes_flushed();
        // P of the same units, to the 17 column cores
        const uint32_t cb = half ? SB : SA;
        for (uint32_t u = me; u < U; u += K) {
            cb_wait_front(cb, 1);
            const uint32_t a = B + PIN + u * TS;
            *W(a + 2048) = seq;
            for (uint32_t t = half * 9; t < (half ? COLS : 9); ++t) {
                if (t != me) noc_async_write_one_packet(a, kat(t, a), 2064);
            }
            cb_pop_front(cb, 1);
        }
    }
};
// column core d: 16 heads (half) of its [32 heads x 32] tile to the lanes, by owner chip
inline void send_columns(uint32_t B, uint32_t me, uint32_t half) {
    take(half ? SB : SA);
    const uint32_t LB = arg(A_L);
    for (uint32_t h = half * 16; h < half * 16 + 16; ++h) {
        const uint32_t dst = LB + LX4O + (h >> 3) * X4;
        const uint32_t lane = arg(A_LXY + (h >> 2 & 1)), row = (h >> 4) * 2;  // faces of the head's row
        if (me < 16) {
            for (uint32_t f = 0; f < 2; ++f) noc_async_write_one_packet(B + OOUT + (row + f) * 512 + (h & 15) * 32, at(lane, dst + (h & 3) * 1024 + me * 64 + f * 32), 32);
        } else {
            noc_async_write_one_packet(B + OOUT + row * 1024 + (h & 15) * 64, at(lane, dst + 4096 + (h & 3) * 64), 64);
        }
    }
    noc_async_writes_flushed();  // a count may overtake its data
    for (uint32_t l = 0; l < 2; ++l) noc_semaphore_inc(at(arg(A_LXY + l), LB + L_OWN + 64), 1);
}
}  // namespace dsa
