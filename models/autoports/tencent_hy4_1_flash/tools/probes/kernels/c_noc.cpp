// NoC latency probes. Every round starts at an agreed wall-clock time T (the root multicasts T to the grid first).
// L1 words (at `base`, the same on every core): 0 T word, 4 flag, 8 counter (atomic), 16.. results; data at `data`.
#include "api/dataflow/dataflow_api.h"
constexpr uint32_t MODE = get_compile_time_arg_val(0), ROUNDS = get_compile_time_arg_val(1);
enum { MCAST = 0, UNICAST = 1, GATHER = 2, BARRIER = 3, PINGPONG = 4, TREE = 5 };
#ifndef RESERVE  // 0: multicasts without the path reservation (safe only with one multicast sender on that NoC at a time)
#define RESERVE 1
#endif
inline void mcast(uint32_t src, uint64_t dst, uint32_t len, uint32_t n, bool linked) {
    ncrisc_noc_fast_write_any_len<noc_mode>(
        noc_index, write_cmd_buf, src, dst, len, NOC_MULTICAST_WRITE_VC, true, linked, n, RESERVE);
}
inline uint32_t now() { return (uint32_t)get_timestamp(); }
inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline void wait_eq(uint32_t a, uint32_t v) { do { invalidate_l1_cache(); } while (*W(a) != v); }
inline void until(uint32_t t) { while ((int32_t)(now() - t) < 0) {} }
void kernel_main() {
    uint32_t k = 0;
    const uint32_t base = get_arg_val<uint32_t>(k++), data = get_arg_val<uint32_t>(k++), root = get_arg_val<uint32_t>(k++);
    const uint32_t idx = get_arg_val<uint32_t>(k++), n = get_arg_val<uint32_t>(k++), len = get_arg_val<uint32_t>(k++);
    const uint32_t rx = get_arg_val<uint32_t>(k++), ry = get_arg_val<uint32_t>(k++);
    const uint32_t gx0 = get_arg_val<uint32_t>(k++), gy0 = get_arg_val<uint32_t>(k++);  // all probe cores' box, minus root
    const uint32_t gx1 = get_arg_val<uint32_t>(k++), gy1 = get_arg_val<uint32_t>(k++), gn = get_arg_val<uint32_t>(k++);
    const uint32_t ng = get_arg_val<uint32_t>(k++);  // root: groups (x0 y0 x1 y1 count) or unicast targets (x y)
    const uint32_t g0 = k;
    const uint32_t FLAG = base + 16, CNT = base + 32, ACK = base + 48, SRC = base + 64, RES = base + 96;
    auto mc = [](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t a) {
        return noc_index ? get_noc_multicast_addr(x1, y1, x0, y0, a) : get_noc_multicast_addr(x0, y0, x1, y1, a);
    };
    const uint64_t grid_T = mc(gx0, gy0, gx1, gy1, base), root_cnt = get_noc_addr(rx, ry, CNT), root_ack = get_noc_addr(rx, ry, ACK);
    const uint64_t dst = get_noc_addr(rx, ry, data + idx * len);
    for (uint32_t r = 1; r <= ROUNDS; r++) {
        uint32_t T;
        if (root) {
            if (r > 1) {
                wait_eq(ACK, (r - 1) * (n - 1));
            }
            T = (now() + 4000) | 1;
            *W(base) = T;
            noc_async_write_multicast(base, grid_T, 4, gn);
            noc_async_write_barrier();
        } else {
            uint32_t old = r == 1 ? 0 : *W(RES + 252 * 4);
            do { invalidate_l1_cache(); T = *W(base); } while (T == old);
            *W(RES + 252 * 4) = T;
        }
        uint32_t t1 = 0;
        until(T);
        if constexpr (MODE == MCAST || MODE == UNICAST) {
            if (root) {
                *W(SRC) = r;
                if constexpr (MODE == MCAST) {
                    for (uint32_t g = 0; g < ng; g++) {
                        const uint32_t a = g0 + 5 * g;
                        const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1), x1 = get_arg_val<uint32_t>(a + 2);
                        const uint32_t y1 = get_arg_val<uint32_t>(a + 3), c = get_arg_val<uint32_t>(a + 4);
                        mcast(data, mc(x0, y0, x1, y1, data), len, c, true);
                        mcast(SRC, mc(x0, y0, x1, y1, FLAG), 4, c, false);
                    }
                } else {
                    for (uint32_t g = 0; g < ng; g++) {
                        const uint32_t x = get_arg_val<uint32_t>(g0 + 2 * g), y = get_arg_val<uint32_t>(g0 + 2 * g + 1);
                        noc_async_write(data, get_noc_addr(x, y, data), len);
                        noc_async_write(SRC, get_noc_addr(x, y, FLAG), 4);
                    }
                }
                t1 = now();
                noc_async_write_barrier();
            } else if (len) {
                wait_eq(FLAG, r);
                t1 = now();
            }
        } else if constexpr (MODE == GATHER || MODE == BARRIER) {
            if (!root) {
                if constexpr (MODE == GATHER) {
                    noc_async_write(data, dst, len);
                }
                noc_semaphore_inc(root_cnt, 1);
                if constexpr (MODE == BARRIER) {
                    wait_eq(FLAG, r);
                }
                t1 = now();
            } else {
                wait_eq(CNT, r * (n - 1));
                t1 = now();
                if constexpr (MODE == BARRIER) {
                    *W(SRC) = r;
                    mcast(SRC, mc(gx0, gy0, gx1, gy1, FLAG), 4, gn, false);
                    noc_async_write_barrier();
                }
            }
        } else if constexpr (MODE == TREE) {  // row members -> the row's core in the root's column -> root -> multicast
            const uint32_t CNT2 = base + 80, nx = get_arg_val<uint32_t>(g0), ny = get_arg_val<uint32_t>(g0 + 1);
            if (my_x[noc_index] == rx) {
                wait_eq(CNT, r * (nx - 1));
                if (!root) {
                    noc_semaphore_inc(get_noc_addr(rx, ry, CNT2), 1);
                } else {
                    wait_eq(CNT2, r * (ny - 1));
                    t1 = now();
                    *W(SRC) = r;
                    mcast(SRC, mc(gx0, gy0, gx1, gy1, FLAG), 4, gn, false);
                    noc_async_write_barrier();
                }
            } else {
                noc_semaphore_inc(get_noc_addr(rx, my_y[noc_index], CNT), 1);
            }
            if (!root) {
                wait_eq(FLAG, r);
                t1 = now();
            }
        } else {  // PINGPONG, 16 round trips
            const uint64_t peer = root ? get_noc_addr(get_arg_val<uint32_t>(g0), get_arg_val<uint32_t>(g0 + 1), CNT) : root_cnt;
            for (uint32_t i = 1; i <= 16; i++) {
                const uint32_t v = (r - 1) * 16 + i;
                if (root) {
                    noc_semaphore_inc(peer, 1);
                    wait_eq(CNT, v);
                } else {
                    wait_eq(CNT, v);
                    noc_semaphore_inc(peer, 1);
                }
            }
            t1 = now();
        }
        *W(RES + (r - 1) * 4) = t1 - T;
        if (!root) {
            noc_async_writes_flushed();
            noc_semaphore_inc(root_ack, 1);
        }
    }
    if (root) {
        wait_eq(ACK, ROUNDS * (n - 1));
    }
    noc_async_full_barrier();
}
