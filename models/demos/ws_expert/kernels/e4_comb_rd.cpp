// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// EP-4 pre-sum (ep4_layer.build_combine), adder reader (BRISC, NOC0: the DRAM reads). This core's range of the group's
// run records (runs pages [a, a + nt), 128 B each: 0 base O row, 1 count, 4 + j gate weight fp32, ...) into the run
// table in L1, then TAB_FLAG = 1 (the compute and the writer wait for it; the writer clears it at its end). Then per
// run, per pair j < count: O row base + j into a CB 0 slot of 4 tiles (the row's H bf16 contiguous; the slot's last
// bytes zero, written once) and the gate weight as bf16 at element 0 of a CB 1 scalar tile (its other elements zero).
// Up to NBUF rows in flight (transaction id 1 + slot), retired in order.
// CT: 0 NBUF, 1 tab (L1), 2 tab flag (L1 word), 3 row bytes, 4 CB 1 bytes, then TensorAccessorArgs(runs), (O).
// E4_OEAST (EP4Cfg.oeast): O row d at page (d >> 2) 8 + 4 + (d & 3) (ws_lane5.oeast_row). E4_OSIDE (EP4Cfg.oside): at
// (d >> 2) 8 + 4 side + (d & 3), side the bit of the pair's local expert (run record word 16 + j) in RT 5-9; E4_OSIDE 2
// at (d / 3) 8 + 4 side + 1 + d % 3.
// RT: 0 runs addr, 1 O addr, 2 a, 3 nt, 4 stamps (5 reads wait cycles, 6 CB space wait cycles, 61 run table in, 60
//     last O row landed, 55 barrier passed). E4_TBAR (L1 address of the barrier words, E4_TBAR_XY its core,
//     E4_TBAR_N the adders): no O read before every adder's run table is in.
// E4_RELAY (ring reduce; E4_R_ADDR the relay rows R, E4_RCNT 4 counters 16 B apart, E4_TX; RT 10 CS, 11 the adder
// index (E4_LSEL's link); CT TensorAccessorArgs(R) after O's): a run with word 28 set has its last row (gate weight 1.0
// from the lists) from R page side TX + t, side 0 if home == CS + 1, once counter (side, link) passes the relay rows
// read so far from it (the source's port raises it per batch, after the writes are acknowledged). At the end each
// counter goes back by what this launch read (stamps 9: cycles blocked on a counter). The router writes R on NOC1; read
// on NOC0 a page can come back old, so R pages are row + 64 B and each relayed row comes with its tag, checked once
// landed (a stale page is read again, stamps 10 counts them) and then poisoned in R (knob rnoc 1 instead runs this
// kernel on NOC1).
#include "api/dataflow/dataflow_api.h"

#ifndef E4_RELAY
#define E4_RELAY 0
#endif
#ifndef E4_LSEL
#define E4_LSEL 0
#endif

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
FORCE_INLINE uint16_t bf16_rne(uint32_t f) { return static_cast<uint16_t>((f + 0x7FFF + ((f >> 16) & 1)) >> 16); }
FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

void kernel_main() {
    constexpr uint32_t NBUF = get_compile_time_arg_val(0);
    constexpr uint32_t tab = get_compile_time_arg_val(1);
    constexpr uint32_t tab_flag = get_compile_time_arg_val(2);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t w_cb_bytes = get_compile_time_arg_val(4);
    constexpr auto rargs = TensorAccessorArgs<5>();
    constexpr auto oargs = TensorAccessorArgs<rargs.next_compile_time_args_offset()>();
#if E4_RELAY
    constexpr auto qargs = TensorAccessorArgs<oargs.next_compile_time_args_offset()>();
    const auto qs = TensorAccessor(qargs, E4_R_ADDR, get_compile_time_arg_val(3) + 64);
    uint32_t n_stale = 0;
    const uint32_t CS = get_arg_val<uint32_t>(10), me = get_arg_val<uint32_t>(11);
    volatile tt_l1_ptr uint32_t* rcnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(E4_RCNT);
    uint32_t used[4] = {0, 0, 0, 0};
    // (a relay row's counter (side, link) and R page; the source's link choice, e4_comb_wr.cpp rel_lk)
    auto rq = [&](uint32_t g) {
        const uint32_t lk = E4_LSEL ? ((me >> 2) ^ me) & 1 : (g >> 1) & 1;
        return (g / E4_TX == (CS + 1) % 4 ? 0 : 2) + lk;
    };
#endif
    constexpr uint32_t rows_cb = tt::CBIndex::c_0, w_cb = tt::CBIndex::c_1;
    constexpr uint32_t TPR = 4, tile_bytes = 2048, unit_bytes = TPR * tile_bytes;
    static_assert(row_bytes <= unit_bytes && NBUF >= 1 && NBUF < 16);

    const auto rs = TensorAccessor(rargs, get_arg_val<uint32_t>(0), 128);
    const auto os = TensorAccessor(oargs, get_arg_val<uint32_t>(1), row_bytes);
    const uint32_t a = get_arg_val<uint32_t>(2), nt = get_arg_val<uint32_t>(3);
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(4));
#if defined(E4_OSIDE)
    uint32_t smask[5];
    for (uint32_t i = 0; i < 5; ++i) {
        smask[i] = get_arg_val<uint32_t>(5 + i);
    }
#endif
    const uint32_t rows_base = get_write_ptr(rows_cb), w_base = get_write_ptr(w_cb);
    for (uint32_t u = 0; u < NBUF; ++u) {
        zero_l1(rows_base + u * unit_bytes + row_bytes, unit_bytes - row_bytes);
    }
    zero_l1(w_base, w_cb_bytes);

    for (uint32_t i = 0; i < nt; ++i) {
        noc_async_read(rs.get_noc_addr(a + i), tab + i * 128, 128);
    }
    noc_async_read_barrier();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab_flag) = 1;
    const uint32_t t_tab = wall();
#if defined(E4_TBAR)
    {
        // (every adder of the chip has its run table before any O read: one increment of the counter word on the
        // barrier core, then poll it to E4_TBAR_N times this core's run count, kept in its own word 4)
        volatile tt_l1_ptr uint32_t* bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(E4_TBAR);
        const uint32_t target = (bw[4] + 1) * E4_TBAR_N;
        bw[4] = bw[4] + 1;
        const uint64_t cnt = get_noc_addr(E4_TBAR_XY & 0xFF, E4_TBAR_XY >> 8, E4_TBAR);
        noc_semaphore_inc(cnt, 1);
        do {
            noc_async_read(cnt, E4_TBAR + 32, 4);
            noc_async_read_barrier();
        } while (bw[8] < target);
    }
    stamps[55] = wall();
#endif

    volatile tt_l1_ptr uint32_t* tb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    uint32_t t_bar = 0, t_res = 0, t_rel = 0;
    // (i, j) of the next row to issue / to land; issued - landed rows in flight in ring slots
    uint32_t ii = 0, ij = 0, issued = 0, landed = 0;
    uint32_t li = 0, lj = 0;
    auto adv = [&](uint32_t& i, uint32_t& j) {
        ++j;
        while (i < nt && j >= tb[i * 32 + 1]) {
            ++i;
            j = 0;
        }
    };
    auto first = [&](uint32_t& i, uint32_t& j) {
        i = 0;
        j = 0;
        while (i < nt && tb[i * 32 + 1] == 0) {
            ++i;
        }
    };
    first(ii, ij);
    first(li, lj);
    while (li < nt) {
        while (ii < nt && issued - landed < NBUF) {
#if E4_RELAY
            const bool relay_row = tb[ii * 32 + 28] && ij + 1 == tb[ii * 32 + 1];
            if (relay_row) {  // (the relayed partial: once its batch's counter is in; never block with rows in flight)
                const uint32_t q = rq(a + ii);
                invalidate_l1_cache();
                if (rcnt[q * 4] <= used[q]) {
                    if (issued != landed) {
                        break;
                    }
                    const uint32_t s1 = wall();
                    do {
                        invalidate_l1_cache();
                    } while (rcnt[q * 4] <= used[q]);
                    t_rel += wall() - s1;
                }
                ++used[q];
            }
#else
            constexpr bool relay_row = false;
#endif
            const uint32_t s0 = wall();
            cb_reserve_back(rows_cb, (issued - landed + 1) * TPR);
            t_res += wall() - s0;
            const uint32_t slot = issued % NBUF;
            noc_async_read_set_trid(1 + slot);
#if defined(E4_OEAST)
            const uint32_t d = tb[ii * 32] + ij, pg = (d >> 2) * 8 + 4 + (d & 3);
#elif defined(E4_OSIDE)
            const uint32_t d = tb[ii * 32] + ij, le = relay_row ? 0 : tb[ii * 32 + 16 + ij];
#if E4_OSIDE == 2
            const uint32_t pg = (d / 3) * 8 + ((smask[le >> 5] >> (le & 31)) & 1) * 4 + 1 + d % 3;
#else
            const uint32_t pg = (d >> 2) * 8 + ((smask[le >> 5] >> (le & 31)) & 1) * 4 + (d & 3);
#endif
#else
            const uint32_t pg = tb[ii * 32] + ij;
#endif
#if E4_RELAY
            if (relay_row) {
                const uint32_t g = a + ii;
                const uint64_t src = qs.get_noc_addr((rq(g) >> 1) * E4_TX + g % E4_TX);
                noc_async_read(src, rows_base + slot * unit_bytes, row_bytes + 16);
            } else
#endif
            noc_async_read(os.get_noc_addr(pg), rows_base + slot * unit_bytes, row_bytes);
            noc_async_read_set_trid(0);
            ++issued;
            adv(ii, ij);
        }
        const uint32_t slot = landed % NBUF;
        const uint32_t s0 = wall();
        noc_async_read_barrier_with_trid(1 + slot);
        t_bar += wall() - s0;
#if E4_RELAY
        if (tb[li * 32 + 28] && lj + 1 == tb[li * 32 + 1]) {
            // (R is written by the router on NOC1: a read on the other NoC can return the page's old contents, so the
            // row carries its tag (descriptor t | relay << 16 | 1 << 18, then E4C_RTAG); not ours: read again. Then
            // the tag poisoned for the next layer, and this slot's bytes past the row zero again for the compute)
            const uint32_t g = a + li, l1 = rows_base + slot * unit_bytes;
            const uint64_t src = qs.get_noc_addr((rq(g) >> 1) * E4_TX + g % E4_TX);
            const uint32_t want = g % E4_TX | CS << 16 | 1u << 18;
            volatile tt_l1_ptr uint32_t* tag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + row_bytes);
            while ((tag[0] & 0x7FFFF) != want || tag[1] != 0x5E1A7A6Du) {
                ++n_stale;
                noc_async_read(src, l1, row_bytes + 16);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            tag[0] = 0;
            tag[1] = 0;
            noc_async_write(rows_base + unit_bytes - 16, src + row_bytes, 16);  // (always zero: past every read)
        }
#endif
        cb_reserve_back(w_cb, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(w_cb)) = bf16_rne(tb[li * 32 + 4 + lj]);
        cb_push_back(w_cb, 1);
        cb_push_back(rows_cb, TPR);
        ++landed;
        adv(li, lj);
    }
#if E4_RELAY
    for (uint32_t q = 0; q < 4; ++q) {  // (the counters back by what this launch used: arrivals of the next stay)
        if (used[q]) {
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], E4_RCNT + q * 16), 0u - used[q]);
        }
    }
    noc_async_atomic_barrier();
    noc_async_write_barrier();
    stamps[9] = t_rel;
    stamps[10] = n_stale;
#endif
    stamps[5] = t_bar;
    stamps[6] = t_res;
    stamps[61] = t_tab;
    stamps[60] = wall();
}
