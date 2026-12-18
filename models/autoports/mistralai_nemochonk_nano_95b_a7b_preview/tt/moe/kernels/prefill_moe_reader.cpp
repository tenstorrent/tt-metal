// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts v2, reader (NCRISC). This core owns expert group g = experts [e_lo, e_hi) on this chip's
// hidden slice, and reads the router's buckets (prefill_router_writer.cpp) instead of a host plan.
// Per owned expert: the expert's list (t*16+s, weight bits) is gathered over the router ranges into private scratch;
// then per chunk of <= MT_MAX row tiles:
//   list page -> cb_list: word 0 = rows of the chunk, entries from word 16 (the writer's scatter addresses);
//   ctl page {mt}; per row tile m: x rows (row-major [32 x 768] bf16, gathered by token) -> cb_xrm, routing-weight
//   tile (fp32 32x32, every element of row r = weight of row r) -> cb_wt (MT_MAX pages pushed per chunk);
//   W1 units h = 0..31 (24 tiles each) -> cb_w1 (2 slots); W2 n-blocks nb = 0..5: per h the 4 contiguous tiles
//   24+4nb.. of unit h -> cb_w2 (128 tiles per block, [h][n] order; 2 slots so reads overlap the compute).
// Ends with a list page {0} (writer) and ctl {0} (compute).
// CT: cb_list, cb_ctl, cb_xrm, cb_wt, cb_w1, cb_w2, tile_bytes, MT_MAX, LIST_CAP, G, cb_cnt,
//     CAPR, TensorAccessorArgs(counts, lists, x)
// RT: counts, lists, x, w addr, expert_stride, n_rc, g, e_lo, e_hi, dbg_addr (0: off; else 16 words of
//     wall-clock phase totals to page g of a [G, 16] uint32 row-major DRAM tensor)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t cb_list = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wt = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w1 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(5);
    constexpr uint32_t tb = get_compile_time_arg_val(6);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(7);
    constexpr uint32_t LIST_CAP = get_compile_time_arg_val(8);
    constexpr uint32_t G = get_compile_time_arg_val(9);
    constexpr uint32_t cb_cnt = get_compile_time_arg_val(10);
    constexpr uint32_t CAPR = get_compile_time_arg_val(11);  // max entries of one router bucket page
    constexpr auto ca = TensorAccessorArgs<12>();
    constexpr auto la = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr uint32_t unit_bytes = 48 * tb;
    constexpr uint32_t XROW = 768 * 2;
    constexpr uint32_t E = 512;
    const auto bcnt = TensorAccessor(ca, get_arg_val<uint32_t>(0));
    const auto blist = TensorAccessor(la, get_arg_val<uint32_t>(1));
    const auto xs = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    const uint32_t w_addr = get_arg_val<uint32_t>(3);
    const uint32_t expert_stride = get_arg_val<uint32_t>(4);
    const uint32_t n_rc = get_arg_val<uint32_t>(5);
    const uint32_t g = get_arg_val<uint32_t>(6);
    const uint32_t e_lo = get_arg_val<uint32_t>(7);
    const uint32_t ne = get_arg_val<uint32_t>(8) - e_lo;
    const uint32_t dbg_addr = get_arg_val<uint32_t>(9);
    // phase totals (ticks): 0 counts, 1 list, 2 x+wt, 3 w1 wait for room, 4 w1 read, 5 w2 wait for room, 6 w2 read,
    // 7 total, 8 chunks, 9 rows, 10 experts touched
    uint32_t tk[16];
    for (uint32_t i = 0; i < 16; ++i) {
        tk[i] = 0;
    }
    const uint32_t t_start = wall();
    uint32_t t0 = t_start;

    // counts of this group from every router range: cnt[rc][16] (cb_cnt: private scratch, never pushed)
    cb_reserve_back(cb_cnt, 1);
    const uint32_t cnt_l1 = get_write_ptr(cb_cnt);
    for (uint32_t rc = 0; rc < n_rc; ++rc) {
        noc_async_read(bcnt.get_noc_addr(rc, g * 64), cnt_l1 + rc * 64, 64);
    }
    noc_async_read_barrier();
    tk[0] = wall() - t0;
    auto* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
    uint32_t tot[16];
    for (uint32_t k = 0; k < ne; ++k) {
        tot[k] = 0;
        for (uint32_t rc = 0; rc < n_rc; ++rc) {
            tot[k] += cnt[rc * 16 + k];
        }
    }

    // private scratch after the counts: aligned bucket landing area (CAPR entries), then the expert's full list
    auto* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1 + n_rc * 64);
    auto* full = scr + 2 * CAPR;
    for (uint32_t k = 0; k < ne; ++k) {
        const uint32_t e = e_lo + k;
        const uint32_t n = tot[k] < LIST_CAP ? tot[k] : LIST_CAP;  // host sizes LIST_CAP >= T
        if (n == 0) {
            continue;
        }
        t0 = wall();
        uint32_t at = 0;
        for (uint32_t rc = 0; rc < n_rc && at < n; ++rc) {
            const uint32_t c = cnt[rc * 16 + k];
            if (c) {
                noc_async_read(blist.get_noc_addr(rc * E + e), cnt_l1 + n_rc * 64, c * 8);
                noc_async_read_barrier();
                for (uint32_t i = 0; i < 2 * c; ++i) {
                    full[2 * at + i] = scr[i];
                }
                at += c;
            }
        }
        tk[1] += wall() - t0;
        tk[10] += 1;
        tk[9] += n;
        const uint32_t ebase = w_addr + e * expert_stride;
        for (uint32_t r0 = 0; r0 < n; r0 += MT_MAX * 32) {
            t0 = wall();
            const uint32_t rows = (n - r0) < MT_MAX * 32 ? (n - r0) : MT_MAX * 32;
            const uint32_t mt = (rows + 31) / 32;
            tk[8] += 1;
            auto* ent = full + 2 * r0;
            cb_reserve_back(cb_list, 1);
            auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_list));
            list[0] = rows;
            for (uint32_t i = 0; i < 2 * rows; ++i) {
                list[16 + i] = ent[i];
            }
            cb_push_back(cb_list, 1);
            cb_reserve_back(cb_ctl, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) = mt;
            cb_push_back(cb_ctl, 1);
            cb_reserve_back(cb_wt, MT_MAX);
            auto* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wt));
            for (uint32_t m = 0; m < mt; ++m) {
                cb_reserve_back(cb_xrm, 1);
                const uint32_t xp = get_write_ptr(cb_xrm);
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t j = m * 32 + r;
                    if (j < rows) {
                        noc_async_read(xs.get_noc_addr(ent[2 * j] >> 4), xp + r * XROW, XROW);
                    }
                }
                volatile tt_l1_ptr uint32_t* w = wt + m * 1024;
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t j = m * 32 + r;
                    const uint32_t wb = j < rows ? ent[2 * j + 1] : 0;
                    const uint32_t off = (r >> 4) * 512 + (r & 15) * 16;
                    for (uint32_t c = 0; c < 16; ++c) {
                        w[off + c] = wb;
                        w[off + 256 + c] = wb;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_xrm, 1);
            }
            cb_push_back(cb_wt, MT_MAX);
            uint32_t t1 = wall();
            tk[2] += t1 - t0;
            for (uint32_t h = 0; h < 32; ++h) {
                cb_reserve_back(cb_w1, 24);
                const uint32_t t2 = wall();
                tk[3] += t2 - t1;
                noc_async_read(get_noc_addr_from_bank_id<true>(h >> 2, ebase + (h & 3) * unit_bytes),
                               get_write_ptr(cb_w1), 24 * tb);
                noc_async_read_barrier();
                cb_push_back(cb_w1, 24);
                t1 = wall();
                tk[4] += t1 - t2;
            }
            for (uint32_t nb = 0; nb < 6; ++nb) {
                cb_reserve_back(cb_w2, 128);
                const uint32_t t2 = wall();
                tk[5] += t2 - t1;
                uint32_t d = get_write_ptr(cb_w2);
                for (uint32_t h = 0; h < 32; ++h, d += 4 * tb) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(
                                       h >> 2, ebase + (h & 3) * unit_bytes + (24 + 4 * nb) * tb), d, 4 * tb);
                }
                noc_async_read_barrier();
                cb_push_back(cb_w2, 128);
                t1 = wall();
                tk[6] += t1 - t2;
            }
        }
    }
    cb_reserve_back(cb_list, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_list))[0] = 0;
    cb_push_back(cb_list, 1);
    cb_reserve_back(cb_ctl, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) = 0;
    cb_push_back(cb_ctl, 1);
    tk[7] = wall() - t_start;
    if (dbg_addr) {
        // cb_cnt is private scratch: its first 64 B (counts) are no longer needed
        auto* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_l1);
        for (uint32_t i = 0; i < 16; ++i) {
            o[i] = tk[i];
        }
        noc_async_write(cnt_l1, get_noc_addr_from_bank_id<true>(g % 8, dbg_addr + (g / 8) * 64), 64);
        noc_async_write_barrier();
    }
}
