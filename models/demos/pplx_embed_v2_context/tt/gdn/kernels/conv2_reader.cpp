// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN conv2, reader. Work unit u = hb * R + r: head block hb (Dt = 4 column tiles = one 128-wide q, k or v head),
// row tile r. A core owns three unit ranges (its slices of the q, k and v units, each head-block-major), so it walks down a head block
// and carries the 3 history rows from unit to unit in L1.
//
// Per unit it pushes Dt * 4 tiles to cb_act: act[i * 4 + d] = x[t - d] for column tile i (rows t of tile r), d = 0..3.
//   d = 0: the input tile itself (one whole-tile DRAM read into the xin ring, prefetched one unit ahead on the other
//          NoC, then one local copy).
//   d > 0: built from STRIPS. Per column tile and side (left / right 16 columns) a strip is 35 rows x 16 bf16 (32 B per
//          row): rows 0..2 = history (rows 29..31 of tile r - 1, or zeros at a sequence start), rows 3..34 = tile r. A
//          tile's face 0 / 2 = left rows 0-15 / 16-31, face 1 / 3 = right rows. So shifted tile d has face f at strip
//          (f & 1) rows (3 - d) + (f >> 1) * 16 .. +15: one 512 B local NoC copy per face.
// History at a unit whose predecessor is not the previous unit of this core (range start): faces 2-3 of x(r - 1) are
// read from DRAM (1024 B, aligned) into a staging slot and rows 13..15 are copied from there.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

#ifndef CONV2_CREP
#define CONV2_CREP 1  // copies of the 3 constant tiles to spread over (conv2.py CONV2_STAGGER)
#endif

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);   // row tiles in total
    constexpr uint32_t Wt = get_compile_time_arg_val(1);  // input width in tiles (page pitch)
    constexpr uint32_t c0 = get_compile_time_arg_val(2);  // first conv column tile of the input
    constexpr uint32_t mt = get_compile_time_arg_val(3);  // row tiles per sequence (history resets at r % mt == 0)
    constexpr uint32_t MODE = get_compile_time_arg_val(4);  // debug: bit0 skip the d>0 tap copies, bit1 skip strips
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t Dt = 4, T = 4, TB = 2048, FB = 512, RB = 32;  // col tiles / unit, taps, tile/face/row bytes
    constexpr uint32_t STRIP = 1152;                                  // 35 rows * 32 B = 1120, padded
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t c_addr = get_arg_val<uint32_t>(2);
    // three unit ranges (the core's slices of the q, k and v head blocks), walked as one sequence j = 0 .. u_count
    const uint32_t s0 = get_arg_val<uint32_t>(3), n0 = get_arg_val<uint32_t>(4);
    const uint32_t s1 = get_arg_val<uint32_t>(5), n1 = get_arg_val<uint32_t>(6);
    const uint32_t s2 = get_arg_val<uint32_t>(7), n2 = get_arg_val<uint32_t>(8);
    const uint32_t u_count = n0 + n1 + n2;
    auto unit_of = [&](uint32_t j) { return j < n0 ? s0 + j : (j < n0 + n1 ? s1 + (j - n0) : s2 + (j - n0 - n1)); };
    auto range_start = [&](uint32_t j) { return j == 0 || j == n0 || j == n0 + n1; };
    constexpr uint32_t cb_act = 0, cb_w = 1, cb_c = 2, cb_scr = 3;
    const auto x_acc = TensorAccessor(x_args, x_addr, TB);
    const auto w_acc = TensorAccessor(w_args, w_addr, TB);
    const auto c_acc = TensorAccessor(c_args, c_addr, TB);
    DataflowBuffer act(cb_act), wbuf(cb_w), cbuf(cb_c), scr(cb_scr);
    // One NoC, two transaction ids: the DRAM prefetch of the next unit (TRID_D) stays in flight while the local strip
    // copies of this unit (TRID_L) are waited for.
    const uint8_t noc_l = noc_index, noc_d = noc_index;
    constexpr uint32_t TRID_D = 1, TRID_L = 2;

    // scratch layout (cb_scr is never pushed): xin ring 2 x Dt tiles | strips 2 parities x Dt x 2 sides | staging
    // 2 x Dt x 1024 | zeros 128
    const uint32_t base = (scr.get_write_ptr() + 63) & ~63u;
    const uint32_t xin0 = base;
    const uint32_t strips0 = xin0 + 2 * Dt * TB;
    const uint32_t stage0 = strips0 + 2 * Dt * 2 * STRIP;
    const uint32_t zeros = stage0 + 2 * Dt * 1024;
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros);
        for (uint32_t i = 0; i < 32; i++) {
            z[i] = 0;
        }
    }
    auto strip = [&](uint32_t p, uint32_t i, uint32_t side) { return strips0 + ((p * Dt + i) * 2 + side) * STRIP; };

    // constants: c tiles (q: 128 = 1/scale^2, k: 1)
    cbuf.reserve_back(3);
    noc_async_read_set_trid(TRID_D);
    {
        const uint32_t dst = cbuf.get_write_ptr();
        const uint32_t c0 = 3 * (((uint32_t)my_x[noc_d] * 5u + (uint32_t)my_y[noc_d]) % CONV2_CREP);  // own copy
        noc_async_read(c_acc.get_noc_addr(c0 + 0, 0, noc_d), dst, TB, noc_d);
        noc_async_read(c_acc.get_noc_addr(c0 + 1, 0, noc_d), dst + TB, TB, noc_d);
        noc_async_read(c_acc.get_noc_addr(c0 + 2, 0, noc_d), dst + 2 * TB, TB, noc_d);  // I (GRAM)
        noc_async_read_barrier_with_trid(TRID_D);
    }
    cbuf.push_back(3);

    // DRAM prefetch of unit u into ring slot s: the Dt input tiles, and (when its history must come from DRAM) faces
    // 2-3 of the previous row tile into staging slot s.
    auto needs_dram_hist = [&](uint32_t u, bool first) { return first && (u % R) % mt != 0; };
    auto prefetch = [&](uint32_t u, uint32_t s, bool first) {
        const uint32_t hb = u / R, r = u % R;
        const uint32_t col = c0 + hb * Dt;
        noc_async_read_set_trid(TRID_D);
        for (uint32_t i = 0; i < Dt; i++) {
            noc_async_read(x_acc.get_noc_addr(r * Wt + col + i, 0, noc_d), xin0 + (s * Dt + i) * TB, TB, noc_d);
        }
        if (needs_dram_hist(u, first)) {
            for (uint32_t i = 0; i < Dt; i++) {
                noc_async_read(
                    x_acc.get_noc_addr((r - 1) * Wt + col + i, 2 * FB, noc_d), stage0 + (s * Dt + i) * 1024, 1024, noc_d);
            }
        }
    };

    uint32_t loaded_hb = 0xFFFFFFFF;
    uint32_t parity = 0;
    if (u_count > 0) {
        prefetch(unit_of(0), 0, true);
    }
    for (uint32_t j = 0; j < u_count; j++) {
        const uint32_t u = unit_of(j);
        const uint32_t hb = u / R, r = u % R;
        const uint32_t s = j & 1;
        if (hb != loaded_hb) {
            // diagonal tap tiles of this head block: w page (col tile) * 4 + d -> cb_w[d * Dt + i]
            wbuf.reserve_back(T * Dt);
            noc_async_read_set_trid(TRID_L);
            const uint32_t dst = wbuf.get_write_ptr();
            for (uint32_t i = 0; i < Dt; i++) {
                for (uint32_t d = 0; d < T; d++) {
                    noc_async_read(w_acc.get_noc_addr((hb * Dt + i) * T + d), dst + (d * Dt + i) * TB, TB, noc_l);
                }
            }
            noc_async_read_barrier_with_trid(TRID_L);
            wbuf.push_back(T * Dt);
            loaded_hb = hb;
        }
        noc_async_read_barrier_with_trid(TRID_D);  // unit u's tiles (and staging) have landed
        if (j + 1 < u_count) {
            const uint32_t un = unit_of(j + 1);
            // the next unit continues this one's strip iff same range, same head block (then it is the next row tile)
            prefetch(un, s ^ 1, range_start(j + 1) || (un / R) != hb);
        }
        const bool seq_start = (r % mt) == 0;
        const bool from_dram = range_start(j) || (u / R) != ((u - 1) / R);
        act.reserve_back(Dt * T);
        noc_async_read_set_trid(TRID_L);
        const uint32_t abase = act.get_write_ptr();
        for (uint32_t i = 0; i < Dt; i++) {
            const uint32_t xin = xin0 + (s * Dt + i) * TB;
            const uint32_t sl = strip(parity, i, 0), sr = strip(parity, i, 1);
            // d = 0 tile
            noc_async_read(get_noc_addr(xin, noc_l), abase + (i * T) * TB, TB, noc_l);
            if constexpr (MODE & 2) {
                continue;
            }
            // strip rows 3..34
            noc_async_read(get_noc_addr(xin, noc_l), sl + 3 * RB, FB, noc_l);
            noc_async_read(get_noc_addr(xin + 2 * FB, noc_l), sl + 19 * RB, FB, noc_l);
            noc_async_read(get_noc_addr(xin + FB, noc_l), sr + 3 * RB, FB, noc_l);
            noc_async_read(get_noc_addr(xin + 3 * FB, noc_l), sr + 19 * RB, FB, noc_l);
            // strip rows 0..2 (history)
            uint32_t hl, hr;
            if (seq_start) {
                hl = hr = zeros;
            } else if (from_dram) {
                const uint32_t st = stage0 + (s * Dt + i) * 1024;
                hl = st + 13 * RB;       // face 2 rows 13..15
                hr = st + FB + 13 * RB;  // face 3 rows 13..15
            } else {
                hl = strip(parity ^ 1, i, 0) + 32 * RB;
                hr = strip(parity ^ 1, i, 1) + 32 * RB;
            }
            noc_async_read(get_noc_addr(hl, noc_l), sl, 3 * RB, noc_l);
            noc_async_read(get_noc_addr(hr, noc_l), sr, 3 * RB, noc_l);
        }
        noc_async_read_barrier_with_trid(TRID_L);
        for (uint32_t i = 0; i < ((MODE & 1) ? 0 : Dt); i++) {
            const uint32_t sl = strip(parity, i, 0), sr = strip(parity, i, 1);
            for (uint32_t d = 1; d < T; d++) {
                const uint32_t dst = abase + (i * T + d) * TB;
                const uint32_t o = (3 - d) * RB;
                noc_async_read(get_noc_addr(sl + o, noc_l), dst, FB, noc_l);
                noc_async_read(get_noc_addr(sr + o, noc_l), dst + FB, FB, noc_l);
                noc_async_read(get_noc_addr(sl + o + 16 * RB, noc_l), dst + 2 * FB, FB, noc_l);
                noc_async_read(get_noc_addr(sr + o + 16 * RB, noc_l), dst + 3 * FB, FB, noc_l);
            }
        }
        noc_async_read_barrier_with_trid(TRID_L);
        act.push_back(Dt * T);
        parity ^= 1;
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
