// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN conv2, reader for a bfp8_b input (cb_act tiles are bfp8_b; units are (head block, row tile), three ranges). A bfp8_b tile is 64 B of shared exponents (face f row rr at byte f*16 + rr: one per 16-element face row)
// followed by 4 faces x 256 B of mantissas (row rr at 64 + f*256 + rr*16). A row shift keeps every row's exponent, so
// the shifted tile x[t - d] is exact:
//   mantissas: per column tile and side (left faces 0/2, right 1/3) a strip M of 48 rows x 16 B: rows 13..15 = history
//              (rows 29..31 of tile r - 1 or zeros), rows 16..47 = tile r. Shifted tile d, face f = side + 2h is strip
//              rows (16 - d + 16h) .. +15: one 256 B, 16 B aligned local NoC copy.
//   exponents: the same layout as 12 words E (bytes 12..15 = history word, 16..47 = tile r) built in software; the
//              shifted face's 16 exponent bytes start at byte 16 - d + 16h (not 16 B aligned: NoC can't): 4 words each
//              by funnel shifts.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t Wt = get_compile_time_arg_val(1);
    constexpr uint32_t mt = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t Dt = 4, T = 4, TB = 2048, XB = 1088, EB = 64, FB = 256, RB = 16;
    constexpr uint32_t MSTRIP = 48 * RB;  // 768
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t c_addr = get_arg_val<uint32_t>(2);
    const uint32_t s0 = get_arg_val<uint32_t>(3), n0 = get_arg_val<uint32_t>(4);
    const uint32_t s1 = get_arg_val<uint32_t>(5), n1 = get_arg_val<uint32_t>(6);
    const uint32_t s2 = get_arg_val<uint32_t>(7), n2 = get_arg_val<uint32_t>(8);
    const uint32_t u_count = n0 + n1 + n2;
    auto unit_of = [&](uint32_t j) { return j < n0 ? s0 + j : (j < n0 + n1 ? s1 + (j - n0) : s2 + (j - n0 - n1)); };
    auto range_start = [&](uint32_t j) { return j == 0 || j == n0 || j == n0 + n1; };
    constexpr uint32_t cb_act = 0, cb_w = 1, cb_c = 2, cb_scr = 3;
    const auto x_acc = TensorAccessor(x_args, x_addr, XB);
    const auto w_acc = TensorAccessor(w_args, w_addr, TB);
    const auto c_acc = TensorAccessor(c_args, c_addr, TB);
    DataflowBuffer act(cb_act), wbuf(cb_w), cbuf(cb_c), scr(cb_scr);
    const uint8_t noc = noc_index;
    constexpr uint32_t TRID_D = 1, TRID_L = 2;

    // scratch: xin ring 2 x Dt tiles | mantissa strips 2 parities x Dt x 2 sides | exponent words (same) | staging
    // 2 x Dt tiles (whole previous tile, range starts only) | zeros 64
    const uint32_t base = (scr.get_write_ptr() + 63) & ~63u;
    const uint32_t xin0 = base;
    const uint32_t mstr0 = xin0 + 2 * Dt * XB;
    const uint32_t estr0 = mstr0 + 2 * Dt * 2 * MSTRIP;
    const uint32_t stage0 = estr0 + 2 * Dt * 2 * 48;
    const uint32_t zeros = stage0 + 2 * Dt * XB;
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zeros);
        for (uint32_t i = 0; i < 16; i++) {
            z[i] = 0;
        }
    }
    // The 256 B local face copies (strip fill: 16 per unit, shifted taps: 48 per unit) dominate the reader: they go
    // through the stateful one-packet read (coordinates + size set once, then only src / dst per copy).
    auto copy256 = [&](uint32_t src, uint32_t dst) { noc_async_read_one_packet_with_state(src, dst, 0, noc); };
    auto set256 = [&]() { noc_async_read_one_packet_set_state(get_noc_addr(xin0, noc), FB, 0, noc); };
    auto mstrip = [&](uint32_t p, uint32_t i, uint32_t side) { return mstr0 + ((p * Dt + i) * 2 + side) * MSTRIP; };
    auto estrip = [&](uint32_t p, uint32_t i, uint32_t side) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(estr0 + ((p * Dt + i) * 2 + side) * 48);
    };

    cbuf.reserve_back(3);
    noc_async_read_set_trid(TRID_D);
    {
        const uint32_t dst = cbuf.get_write_ptr();
        noc_async_read(c_acc.get_noc_addr(0, 0, noc), dst, TB, noc);
        noc_async_read(c_acc.get_noc_addr(1, 0, noc), dst + TB, TB, noc);
        noc_async_read(c_acc.get_noc_addr(2, 0, noc), dst + 2 * TB, TB, noc);  // identity
        noc_async_read_barrier_with_trid(TRID_D);
    }
    cbuf.push_back(3);

    auto needs_dram_hist = [&](uint32_t u, bool first) { return first && (u % R) % mt != 0; };
    auto prefetch = [&](uint32_t u, uint32_t s, bool first) {
        const uint32_t hb = u / R, r = u % R;
        const uint32_t col = hb * Dt;
        noc_async_read_set_trid(TRID_D);
        for (uint32_t i = 0; i < Dt; i++) {
            noc_async_read(x_acc.get_noc_addr(r * Wt + col + i, 0, noc), xin0 + (s * Dt + i) * XB, XB, noc);
        }
        if (needs_dram_hist(u, first)) {
            for (uint32_t i = 0; i < Dt; i++) {
                noc_async_read(x_acc.get_noc_addr((r - 1) * Wt + col + i, 0, noc), stage0 + (s * Dt + i) * XB, XB, noc);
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
            wbuf.reserve_back(T * Dt);
            noc_async_read_set_trid(TRID_L);
            const uint32_t dst = wbuf.get_write_ptr();
            for (uint32_t i = 0; i < Dt; i++) {
                for (uint32_t d = 0; d < T; d++) {
                    noc_async_read(w_acc.get_noc_addr((hb * Dt + i) * T + d), dst + (d * Dt + i) * TB, TB, noc);
                }
            }
            noc_async_read_barrier_with_trid(TRID_L);
            wbuf.push_back(T * Dt);
            loaded_hb = hb;
        }
        noc_async_read_barrier_with_trid(TRID_D);
        if (j + 1 < u_count) {
            const uint32_t un = unit_of(j + 1);
            prefetch(un, s ^ 1, range_start(j + 1) || (un / R) != hb);
        }
        const bool seq_start = (r % mt) == 0;
        const bool from_dram = range_start(j) || (u / R) != ((u - 1) / R);
        act.reserve_back(Dt * T);
        noc_async_read_set_trid(TRID_L);
        const uint32_t abase = act.get_write_ptr();
        set256();
        for (uint32_t i = 0; i < Dt; i++) {
            const uint32_t xin = xin0 + (s * Dt + i) * XB;
            for (uint32_t side = 0; side < 2; side++) {
                const uint32_t m = mstrip(parity, i, side);
                copy256(xin + EB + side * FB, m + 16 * RB);        // rows 16..31
                copy256(xin + EB + (2 + side) * FB, m + 32 * RB);  // rows 32..47
            }
        }
        for (uint32_t i = 0; i < Dt; i++) {
            const uint32_t xin = xin0 + (s * Dt + i) * XB;
            noc_async_read(get_noc_addr(xin, noc), abase + (i * T) * XB, XB, noc);  // d = 0
            const uint32_t st = stage0 + (s * Dt + i) * XB;
            for (uint32_t side = 0; side < 2; side++) {
                const uint32_t m = mstrip(parity, i, side);
                const uint32_t hsrc = seq_start ? zeros
                                      : from_dram ? st + EB + (2 + side) * FB + 13 * RB
                                                  : mstrip(parity ^ 1, i, side) + 45 * RB;
                noc_async_read(get_noc_addr(hsrc, noc), m + 13 * RB, 3 * RB, noc);  // history rows 13..15
            }
        }
        // exponents in software while the copies fly (xin / staging landed at the TRID_D barrier). Only word 11 (rows
        // 28..31 of the right half) is kept in L1: the next unit's history word.
        for (uint32_t i = 0; i < Dt; i++) {
            volatile tt_l1_ptr uint32_t* xe = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xin0 + (s * Dt + i) * XB);
            volatile tt_l1_ptr uint32_t* se = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage0 + (s * Dt + i) * XB);
            volatile tt_l1_ptr uint32_t* out0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(abase + (i * T) * XB);
#pragma GCC unroll 2
            for (uint32_t side = 0; side < 2; side++) {
                volatile tt_l1_ptr uint32_t* E = estrip(parity, i, side);
                const uint32_t e3 = seq_start ? 0u : (from_dram ? se[(2 + side) * 4 + 3] : estrip(parity ^ 1, i, side)[11]);
                const uint32_t e4 = xe[side * 4], e5 = xe[side * 4 + 1], e6 = xe[side * 4 + 2], e7 = xe[side * 4 + 3];
                const uint32_t e8 = xe[(2 + side) * 4], e9 = xe[(2 + side) * 4 + 1], e10 = xe[(2 + side) * 4 + 2],
                               e11 = xe[(2 + side) * 4 + 3];
                E[11] = e11;
#pragma GCC unroll 3
                for (uint32_t d = 1; d < T; d++) {
                    volatile tt_l1_ptr uint32_t* out = out0 + d * (XB / 4);
                    const uint32_t sh = (4 - d) * 8, sl = 32 - sh;  // byte offset 16 - d + 16h -> word 3 + 4h, shift 4 - d
                    out[side * 4 + 0] = (e3 >> sh) | (e4 << sl);
                    out[side * 4 + 1] = (e4 >> sh) | (e5 << sl);
                    out[side * 4 + 2] = (e5 >> sh) | (e6 << sl);
                    out[side * 4 + 3] = (e6 >> sh) | (e7 << sl);
                    out[(2 + side) * 4 + 0] = (e7 >> sh) | (e8 << sl);
                    out[(2 + side) * 4 + 1] = (e8 >> sh) | (e9 << sl);
                    out[(2 + side) * 4 + 2] = (e9 >> sh) | (e10 << sl);
                    out[(2 + side) * 4 + 3] = (e10 >> sh) | (e11 << sl);
                }
            }
        }
        noc_async_read_barrier_with_trid(TRID_L);
        set256();
        for (uint32_t i = 0; i < Dt; i++) {
            for (uint32_t side = 0; side < 2; side++) {
                const uint32_t m = mstrip(parity, i, side);
                for (uint32_t d = 1; d < T; d++) {
                    const uint32_t dst = abase + (i * T + d) * XB + EB;
                    for (uint32_t h = 0; h < 2; h++) {
                        copy256(m + (16 - d + 16 * h) * RB, dst + (side + 2 * h) * FB);
                    }
                }
            }
        }
        noc_async_read_barrier_with_trid(TRID_L);
        act.push_back(Dt * T);
        parity ^= 1;
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
