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
// Writes of one size from this RISC's NoC, one packet each: only the registers that change are written per packet, and the
// issue counters once at the end (end() before any barrier).
struct Tx {
    uint32_t n = 0;
    FORCE_INLINE void begin(uint32_t len) { noc_async_write_one_packet_set_state(get_noc_addr(0, 0, 0), len); }
    static FORCE_INLINE uint32_t core(uint32_t xy) { return (uint32_t)(at(xy, 0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK; }
    FORCE_INLINE void to(uint32_t core) {
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, core);
    }
    FORCE_INLINE void send(uint32_t src, uint32_t dst) {
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, src);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, dst);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        ++n;
    }
    FORCE_INLINE void end() {
        noc_nonposted_writes_num_issued[noc_index] += n;
        noc_nonposted_writes_acked[noc_index] += n;
        n = 0;
    }
};
// A count may overtake the data written just before it (they leave from different command buffers on Blackhole): flush first.
inline void count_up(uint64_t a) {
    noc_async_writes_flushed();
    noc_semaphore_inc(a, 1);
}
// Bucket 1: my q tile, 16 heads x 2 rows of 16 values. A head's rows come from one command buffer over one path, so they
// arrive in order and the last word of the second one tells that both are there.
inline void wait_q_tile(uint32_t a) {
    for (uint32_t h = 0; h < H;) {
        invalidate_l1_cache();
        while (h < H && *W(a + 512 + h * 32 + 28) != EMPTY) ++h;
    }
}
inline void clear_q_tile(uint32_t a) {
    for (uint32_t h = 0; h < H; ++h) *W(a + 512 + h * 32 + 28) = EMPTY;
}
// `len` bytes at `a` to the same address on other K cores: steps j0..j1-1, step j goes to core me - j, so that at every step
// each core receives from a different sender
inline void to_others(const uint32_t* core, uint32_t me, uint32_t a, uint32_t len, uint32_t j0, uint32_t j1) {
    Tx tx;
    tx.begin(len);
    for (uint32_t j = j0; j < j1; ++j) {
        tx.to(core[(me - j) & (K - 1)]);
        tx.send(a, a);
    }
    tx.end();
}
// o of heads h0..h0+7 to the W cores.
// Bucket 1: o is packed as rows of 32 values per head: one packet of 64 B to each of the head's two W cores. No count: the
// W core fills its o with EMPTY beforehand and polls the last word of each of the 16 pieces.
// Bucket 16: tiles d0..d0+n-1 in tile format [16 users x 32] at the head's FIRST W core only, 2 rows of 16 values each, then
// its count goes up by one per user; that core passes the finished 16 KB on to its neighbour.
inline void send_out(const uint32_t* wcore, uint32_t h0, uint32_t src, uint32_t dst, uint32_t cnt, uint32_t d0, uint32_t n, uint32_t user, bool last) {
    Tx tx;
    if constexpr (SPREAD) {
        tx.begin(64);
        for (uint32_t h = h0; h < h0 + H / 2; ++h) {
            for (uint32_t p = 0; p < 2; ++p) {
                tx.to(wcore[2 * h + p]);
                tx.send(src + h * 64, dst + d0 * 64);
            }
        }
        tx.end();
    } else {
        tx.begin(32);
        for (uint32_t h = h0; h < h0 + H / 2; ++h) {
            uint32_t s = src + d0 * 1024 + h * 32, d = dst + d0 * 1024 + user * 32;
            tx.to(wcore[2 * h]);
            for (uint32_t t = 0; t < n; ++t) {
                tx.send(s, d);
                tx.send(s + 512, d + 512);
                s += 1024;
                d += 1024;
            }
            if (last) {
                tx.end();
                count_up(at(wxy(h, 0), cnt));
            }
        }
        tx.end();
    }
}
// Inactive row of bucket 16: only the count, and only after this layer's q (which comes for every row) has arrived. Counting
// before that could complete the count of the PREVIOUS layer at the W cores while another user's o is still on its way.
inline void skip_out(uint32_t h0, uint32_t cnt, uint32_t q_count) {
    if constexpr (!SPREAD) {
        wait_count(get_common_arg_val<uint32_t>(A_BASE) + CNT_Q, q_count);
        for (uint32_t h = h0; h < h0 + H / 2; ++h) noc_semaphore_inc(at(wxy(h, 0), cnt), 1);
    }
}
